package composer_test

import (
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPURowSlicedPrologue forms an MLP -- a row's norm, gate and
// up, the activation and down -- at a joint step's capacity of 512 rows in a
// band of few rows (Device.SplitRows, Device.RowTile, as the composer forms
// one), on every GPU device present: each projection's workgroups make the
// rows of the norm and of the activation's int8 form they read in their own
// memory (Prologue, rowSlice), so the call launches the projections alone.
// Every call of 1 to the band's rows matches the form with the producers
// launched apart, and writes nothing past its rows. The violation: each
// workgroup making the next tile's rows (Prologue.Skew) fails.
func TestComposedGPURowSlicedPrologue(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const capacity, guard, embd, ffn = 512, 64, 512, 1536
	b := graph.New()
	x := b.In("x", embd)
	m := b.Norm(x, jlm.RoleFFNNorm, 1e-5)
	gate := b.MatVec(m, jlm.RoleFFNGate, ffn)
	up := b.MatVec(m, jlm.RoleFFNUp, ffn)
	out := b.MatVec(siluMul(b, gate, up, ffn), jlm.RoleFFNDown, embd)
	b.Out(out)
	formats := map[jlm.Role]jlm.Type{jlm.RoleFFNGate: jlm.TypeQ4S, jlm.RoleFFNUp: jlm.TypeQ4S, jlm.RoleFFNDown: jlm.TypeQ4S, jlm.RoleFFNNorm: jlm.TypeF32}
	rng := rand.New(rand.NewSource(11))
	weights := map[jlm.Role][3][]uint32{
		jlm.RoleFFNGate: packed(t, quant.Q4_K, layout.Q4_K, ffn, embd, rng),
		jlm.RoleFFNUp:   packed(t, quant.Q4_K, layout.Q4_K, ffn, embd, rng),
		jlm.RoleFFNDown: packed(t, quant.Q4_K, layout.Q4_K, embd, ffn, rng),
	}
	norm := make([]float32, embd)
	for i := range norm {
		norm[i] = float32(1 + 0.2*rng.NormFloat64())
	}
	vecs := map[jlm.Role][]float32{jlm.RoleFFNNorm: norm}
	xs := make([]float32, capacity*embd)
	for i := range xs {
		xs[i] = float32(rng.NormFloat64())
	}
	skewed := composer.Default()
	p := skewed.Profile(composer.DeviceGPU)
	p.Passes = slices.Clone(p.Passes)
	for i, ps := range p.Passes {
		if pr, ok := ps.(composer.Prologue); ok {
			pr.Skew = true
			p.Passes[i] = pr
		}
	}
	skewed.SetProfile(composer.DeviceGPU, p)
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			sliced := 0
			for _, band := range []struct{ tile, upto int }{{2, 2}, {2, 5}, {4, 4}} {
				dev := gpuDevice(d)
				dev.SplitRows, dev.RowTile, dev.OutTile = band.upto, band.tile, 1
				name := fmt.Sprintf("tile %d to %d rows", band.tile, band.upto)
				form := func(r *composer.Registry) *loneOp {
					_, codes, err := r.Form(composer.Request{Graph: b.G, Formats: formats,
						Step: composer.Step{Rows: capacity, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
					if err != nil {
						t.Fatalf("%s: forming: %v", name, err)
					}
					op, err := compileLone(d, codes)
					if err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					return op
				}
				fused, apart, skew := form(composer.Default()), form(without("prologue")), form(skewed)
				run := func(op *loneOp, L int) ([]float32, bool) {
					in := slices.Clone(xs)
					for i := L * embd; i < len(in); i++ {
						in[i] = math.Float32frombits(guardWord)
					}
					words, err := runRolesAt(d, op, map[graph.ValueID][]float32{x: in}, weights, vecs, map[graph.ValueID]int{out: capacity * embd}, L, guard)
					if err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					w := words[out]
					res := make([]float32, L*embd)
					for i := range res {
						res[i] = math.Float32frombits(w[i])
					}
					return res, slices.ContainsFunc(w[L*embd:], func(v uint32) bool { return v != guardWord })
				}
				launches := func(op *loneOp, L int) (n, prologues int) {
					for _, c := range op.codes {
						if c.Runs(L, 0) {
							n++
							if slices.Contains(c.Passes, "prologue") {
								prologues++
							}
						}
					}
					return n, prologues
				}
				for L := 1; L <= band.upto; L++ {
					got, past := run(fused, L)
					want, _ := run(apart, L)
					if past {
						t.Fatalf("%s: a call of %d rows wrote past them", name, L)
					}
					if e := gpuNMSE(got, want); math.IsNaN(e) || !(e < 1e-12) {
						t.Fatalf("%s: a call of %d rows reads NMSE %.3e against the producers launched apart", name, L, e)
					}
					n, pro := launches(fused, L)
					na, _ := launches(apart, L)
					if pro > 0 {
						sliced++
					}
					t.Logf("%s: %s: a call of %d rows: %d launches (%d with a producer in them), %d apart", d.API(), name, L, n, pro, na)
					if bad, _ := run(skew, L); pro > 0 && !(gpuNMSE(bad, want) > 1e-4) {
						t.Fatalf("%s: a call of %d rows with each workgroup making the next tile's rows reads NMSE %.3e: the gate cannot see the slice", name, L, gpuNMSE(bad, want))
					}
				}
				fused.close()
				apart.close()
				skew.close()
			}
			if sliced == 0 {
				t.Fatalf("no call ran a producer in its projections' workgroups")
			}
		})
	}
}
