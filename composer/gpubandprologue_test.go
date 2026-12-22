package composer_test

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testlock"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestComposedGPUBandQuantizesInItsTiles forms, on every GPU device present
// with no matrix unit, an attention output's projection and an MLP's down
// projection over its gate and up, at a joint step's capacity of 512 rows
// (a Llama-3.1-8B shape, calls of 1 to 9 rows) and of 64 (Qwen2-1.5B's,
// every call from 1 to 64): each projection's workgroups quantize the rows
// of their own tile inside the launch (Prologue over a form of a capacity)
// where the tile's rows fit the workgroup's memory -- both at a call of one
// or two rows of the capacity of 512, the attention output's at every call
// of the capacity of 64 -- the input's rows past the call's poisoned; every
// output row the oracle's, nothing past the call's rows written. The
// violation: every workgroup quantizing the first tile's rows, which a
// call of several tiles reads wrong.
func TestComposedGPUBandQuantizesInItsTiles(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testmodels.Missing(t, "no GPU backend on this host: the gate runs on one")
	}
	const guard = 64
	every := make([]int, 64)
	for i := range every {
		every[i] = i + 1
	}
	sweeps := []struct {
		capacity, embd, ffn int
		calls               []int
		// outAt and downAt are the most rows of a call whose attention
		// output's and down projection's quantize run in their launch;
		// tiles, whether a call of the most rows runs several tiles of rows.
		outAt, downAt int
		tiles         bool
	}{{512, 4096, 14336, []int{1, 2, 3, 4, 5, 8, 9}, 2, 2, false}, {64, 1536, 8960, every, 64, 0, true}}
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			for _, sw := range sweeps {
				name := fmt.Sprintf("capacity %d, %d/%d", sw.capacity, sw.embd, sw.ffn)
				rng := rand.New(rand.NewSource(int64(sw.embd + sw.ffn)))
				b := graph.New()
				b.G.Block = 0
				a, g, u := b.In("a", sw.embd), b.In("g", sw.ffn), b.In("u", sw.ffn)
				o := b.MatVec(a, jlm.RoleAttnOut, sw.embd)
				dn := b.MatVec(siluMul(b, g, u, sw.ffn), jlm.RoleFFNDown, sw.embd)
				b.Out(o, dn)
				outs, roles, ks := []graph.ValueID{o, dn}, []jlm.Role{jlm.RoleAttnOut, jlm.RoleFFNDown}, []int{sw.embd, sw.ffn}
				formats := map[jlm.Role]jlm.Type{}
				raw, weights := map[jlm.Role][]byte{}, map[jlm.Role][3][]uint32{}
				for i, r := range roles {
					formats[r] = jlm.TypeQ4S
					raw[r] = tiledWeights(quant.Q4_K, layout.Q4_K, sw.embd, ks[i], rng)
					qs, dw, sc, err := layout.PackWeights(layout.Q4_K, raw[r], sw.embd, ks[i])
					if err != nil {
						t.Fatal(err)
					}
					weights[r] = [3][]uint32{qs, dw, sc}
				}
				vec := func(n int, sd float64) []float32 {
					v := make([]float32, n)
					for i := range v {
						v[i] = float32(sd * rng.NormFloat64())
					}
					return v
				}
				xs := map[graph.ValueID][]float32{a: vec(sw.capacity*sw.embd, 1), g: vec(sw.capacity*sw.ffn, 2), u: vec(sw.capacity*sw.ffn, 1)}
				most := slices.Max(sw.calls)
				act := make([]float32, most*sw.ffn)
				for i := range act {
					x := xs[g][i]
					act[i] = x / (1 + float32(math.Exp(float64(-x)))) * xs[u][i]
				}
				want, want8 := map[graph.ValueID][]float32{}, map[graph.ValueID][]float32{}
				for i, out := range outs {
					in := xs[a][:most*sw.embd]
					if i == 1 {
						in = act
					}
					w := make([]float32, most*sw.embd)
					if err := oracle.MatMul(w, quant.Q4_K, raw[roles[i]], in, most, sw.embd, ks[i]); err != nil {
						t.Fatal(err)
					}
					want[out], want8[out] = w, int8Projection(t, quant.Q4_K, raw[roles[i]], in, sw.embd, ks[i], 32, false)
				}
				form := func(firstRows bool) *loneOp {
					r := composer.Default()
					p := r.Profile(composer.DeviceGPU)
					p.Passes = slices.Clone(p.Passes)
					for i, ps := range p.Passes {
						if pr, ok := ps.(composer.Prologue); ok {
							pr.FirstRows = firstRows
							p.Passes[i] = pr
						}
					}
					r.SetProfile(composer.DeviceGPU, p)
					_, codes, err := r.Form(composer.Request{Graph: b.G, Formats: formats,
						Step: composer.Step{Rows: sw.capacity, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
					if err != nil {
						t.Fatalf("%s: forming: %v", name, err)
					}
					op, err := compileLone(d, codes)
					if err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					return op
				}
				run := func(op *loneOp, L int) (map[graph.ValueID][]float32, bool) {
					ins := map[graph.ValueID][]float32{}
					for x, v := range xs {
						in := slices.Clone(v)
						for i := L * len(v) / sw.capacity; i < len(in); i++ {
							in[i] = math.Float32frombits(guardWord)
						}
						ins[x] = in
					}
					sizes := map[graph.ValueID]int{o: sw.capacity * sw.embd, dn: sw.capacity * sw.embd}
					words, err := runRolesAt(d, op, ins, weights, nil, sizes, L, guard)
					if err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					res, past := map[graph.ValueID][]float32{}, false
					for _, out := range outs {
						w, n := words[out], L*sw.embd
						past = past || slices.ContainsFunc(w[n:], func(v uint32) bool { return v != guardWord })
						res[out] = make([]float32, n)
						for j := range n {
							res[out][j] = math.Float32frombits(w[j])
						}
					}
					return res, past
				}
				nmse := func(got map[graph.ValueID][]float32, i, L int) float64 {
					out, n := outs[i], L*sw.embd
					return min(gpuNMSE(got[out], want[out][:n]), gpuNMSE(got[out], want8[out][:n]))
				}
				op := form(false)
				for _, L := range sw.calls {
					got, past := run(op, L)
					if past {
						t.Fatalf("%s: a call of %d rows wrote past them", name, L)
					}
					launches := 0
					for _, c := range op.codes {
						if !c.Runs(L, 0) {
							continue
						}
						launches++
						for i, r := range roles {
							if bindsRole(c, r) && L <= []int{sw.outAt, sw.downAt}[i] && !slices.Contains(c.Passes, "prologue") {
								t.Errorf("%s: a call of %d rows quantizes %v's input in a launch of its own", name, L, r)
							}
						}
					}
					for i, r := range roles {
						if e := nmse(got, i, L); math.IsNaN(e) || !(e < 2e-6) {
							t.Fatalf("%s: a call of %d rows: %v reads NMSE %.3e against the oracle", name, L, r, e)
						}
					}
					t.Logf("%s: %s: a call of %d rows: %d launches", d.API(), name, L, launches)
				}
				op.close()
				if !sw.tiles {
					continue
				}
				bad := form(true)
				got, _ := run(bad, most)
				if e := nmse(got, 0, most); !(e > 1e-4) {
					t.Fatalf("%s: every workgroup quantizing the first tile's rows reads NMSE %.3e at %d rows: the gate cannot see a tile's rows", name, e, most)
				}
				bad.close()
			}
		})
	}
}
