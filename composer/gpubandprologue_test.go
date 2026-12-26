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
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUBandQuantizesInItsTiles forms, on every GPU device present
// with no matrix unit, an attention output's projection and an MLP's down
// projection over its gate and up, at a joint step's capacity of 512 rows
// (a Llama-3.1-8B shape, calls of 1 to 9 rows) and of 64 (Qwen2-1.5B's,
// every call from 1 to 64): each projection's workgroups quantize the rows
// of their own tile inside the launch (Prologue over a form of a capacity)
// where the tile's rows fit the workgroup's memory, the input's rows past
// the call's poisoned; every output row the oracle's, nothing past the
// call's rows written. The violation: every workgroup quantizing the first
// tile's rows, which a call of several tiles reads wrong.
//
// WHICH calls fuse is a form of its device (RULE 8). The rows a workgroup
// holds follow the device's units and workgroup memory, and the producer
// runs in the consumer's workgroups only where that tile's rows fit, so a
// row count measured on one card states nothing another owes: a card of 80
// units and 96 KiB fuses every call of the capacity of 64, one of 46 units
// and 100 KiB the first two. So the gate measures the split on the device
// in front of it and holds it to what the pass claims -- the tile decides
// it, so every tile that fused is smaller than every tile that ran apart --
// and to the pass having run here at all (RULE 10).
func TestComposedGPUBandQuantizesInItsTiles(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const guard = 64
	every := make([]int, 64)
	for i := range every {
		every[i] = i + 1
	}
	sweeps := []struct {
		capacity, embd, ffn int
		calls               []int
	}{{512, 4096, 14336, []int{1, 2, 3, 4, 5, 8, 9}}, {64, 1536, 8960, every}}
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			t.Logf("%s: %d bytes of workgroup memory, %d units", d.API(), dev.Shared, dev.Units)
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
				form := func(firstRows, skew bool) *loneOp {
					r := composer.Default()
					p := r.Profile(composer.DeviceGPU)
					p.Passes = slices.Clone(p.Passes)
					for i, ps := range p.Passes {
						if pr, ok := ps.(composer.Prologue); ok {
							pr.FirstRows, pr.Skew = firstRows, skew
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
				op := form(false, false)
				// A census entry is one launch reading one role's weight:
				// tile is the rows of the capacity each of its workgroups
				// holds (Code.Live over Code.LiveUnits, 0 where the code
				// states no rows), and fused whether the quantize of what
				// it reads ran in it rather than in a launch of its own.
				type launch struct {
					role  jlm.Role
					call  int
					tile  int
					fused bool
				}
				var census []launch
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
						for _, r := range roles {
							if !bindsRole(c, r) {
								continue
							}
							tile := 0
							if c.LiveUnits > 0 {
								tile = c.Live / c.LiveUnits
							}
							census = append(census, launch{r, L, tile, slices.Contains(c.Passes, "prologue")})
						}
					}
					for i, r := range roles {
						if e := nmse(got, i, L); math.IsNaN(e) || !(e < 2e-6) {
							t.Fatalf("%s: a call of %d rows: %v reads NMSE %.3e against the oracle", name, L, r, e)
						}
					}
					t.Logf("%s: %s: a call of %d rows: %d launches", d.API(), name, L, launches)
				}
				// The tile decides the fusion, so no tile that fused is as
				// wide as one that ran apart. A device whose every call
				// fuses, or whose none does, states only one side of that
				// and the check passes; the pass having run at all is the
				// next one.
				for _, r := range roles {
					wide, narrow, most, apart := 0, 0, 0, 0
					for _, e := range census {
						switch {
						case e.role != r:
						case e.fused:
							most = max(most, e.call)
							if e.tile > 0 {
								wide = max(wide, e.tile)
							}
						default:
							apart++
							if e.tile > 0 && (narrow == 0 || e.tile < narrow) {
								narrow = e.tile
							}
						}
					}
					t.Logf("%s: %s: %v fuses calls of up to %d rows, tiles of up to %d; %d launches of its own, the narrowest tile %d",
						d.API(), name, r, most, wide, apart, narrow)
					if wide > 0 && narrow > 0 && wide >= narrow {
						t.Errorf("%s: %v's quantize runs in its projection's workgroups at a tile of %d rows and in a launch of its own at one of %d: the tile does not decide it", name, r, wide, narrow)
					}
				}
				// fusedAt is the widest call whose attention output fused,
				// and tiled the widest that also reads past its workgroup's
				// own tile of rows.
				fusedAt, tiled := 0, 0
				for _, e := range census {
					if e.role != jlm.RoleAttnOut || !e.fused {
						continue
					}
					fusedAt = max(fusedAt, e.call)
					if e.tile > 0 && e.tile < e.call {
						tiled = max(tiled, e.call)
					}
				}
				if fusedAt == 0 {
					t.Errorf("%s: no call quantizes the attention output's input in its projection's launch: the prologue formed nothing of this shape here", name)
				}
				op.close()
				// Both violations corrupt WHICH rows a fused producer makes,
				// so neither is visible where the producer ran in no
				// consumer's workgroups at all -- the census above says so,
				// and the check on it has already failed. Which of the two
				// the device can see is the census's too: where a fused call
				// reads several tiles, dropping every workgroup to the FIRST
				// tile's rows is a finite wrong answer (FirstRows); where the
				// fused band holds the whole call in one tile there is no
				// other live tile to confuse it with, and the violation is
				// the NEXT tile's rows (Skew), which the call poisoned, so
				// what comes back need not be finite.
				if fusedAt == 0 {
					continue
				}
				rows, what := tiled, "every workgroup quantizing the first tile's rows"
				if tiled == 0 {
					rows, what = fusedAt, "every workgroup quantizing the next tile's rows"
				}
				bad := form(tiled > 0, tiled == 0)
				got, _ := run(bad, rows)
				e := nmse(got, 0, rows)
				if !math.IsNaN(e) && !(e > 1e-4) {
					t.Fatalf("%s: %s reads NMSE %.3e at %d rows: the gate cannot see a tile's rows", name, what, e, rows)
				}
				t.Logf("%s: %s: %s reads NMSE %.3e at %d rows", d.API(), name, what, e, rows)
				bad.close()
			}
		})
	}
}
