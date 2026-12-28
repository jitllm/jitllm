package composer_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUSideJoinsTheTaps is TestComposedCPUSideJoinsTheTaps on
// every GPU, every value poisoned before the launch: front.json's side input
// of a model with taps and per-layer inputs both, at ragged widths and row
// counts, is each row's taps' zeros and then its per-layer values to the bit.
// The join's operands swapped is the violation.
func TestComposedGPUSideJoinsTheTaps(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host")
	}
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			rng := rand.New(rand.NewSource(53))
			ran, fired := 0, 0
			for _, e := range []int{1, 3, 7, 16, 33} {
				for _, taps := range []int{1, 2, 3} {
					for _, p := range []int{1, 5, 16, 34} {
						for _, rows := range []int{1, 3, 8} {
							x, pl := make([]float32, rows*e), make([]float32, rows*p)
							for i := range x {
								x[i] = float32(4 * rng.NormFloat64())
							}
							for i := range pl {
								pl[i] = float32(rng.NormFloat64())
							}
							for _, swap := range []bool{false, true} {
								b := graph.New()
								xv, plv := b.In("x", e), b.In("pl", p)
								tz := b.Emit(graph.OpMap, []graph.ValueID{xv}, []graph.Result{{Name: "taps.zero", Width: taps * e}}, nil,
									graph.Attrs{Fn: graph.MapMul, Const: 0}, nil, nil)[0]
								in := []graph.ValueID{tz, plv}
								if swap {
									in = []graph.ValueID{plv, tz}
								}
								side := b.Emit(graph.OpConcat, in, []graph.Result{{Name: "side", Width: taps*e + p}}, nil, graph.Attrs{}, nil, nil)[0]
								b.Out(side)
								fr, err := formRec(d, dev, b.G, rows, map[jlm.Role]jlm.Type{})
								if err != nil {
									t.Fatalf("e %d, %d taps, p %d, %d rows: %v", e, taps, p, rows, err)
								}
								for id, val := range b.G.Values {
									fr.vals[graph.ValueID(id)] = poisoned(rows * val.Width)
								}
								fr.vals[xv], fr.vals[plv] = f32w(x), f32w(pl)
								clear(fr.bufs)
								if err := fr.launch(); err != nil {
									fr.close()
									t.Fatalf("e %d, %d taps, p %d, %d rows: %v", e, taps, p, rows, err)
								}
								got := wf32(fr.vals[side])
								fr.close()
								w, miss := taps*e+p, -1
								for i := range rows * w {
									r, c := i/w, i%w
									if c < taps*e && got[i] != 0 || c >= taps*e && math.Float32bits(got[i]) != math.Float32bits(pl[r*p+c-taps*e]) {
										miss = i
										break
									}
								}
								switch {
								case swap && miss >= 0:
									fired++
								case swap:
									t.Fatalf("VIOLATION: e %d, %d taps, p %d, %d rows: the per-layer values before the zeros read as after them", e, taps, p, rows)
								case miss >= 0:
									t.Fatalf("e %d, %d taps, p %d, %d rows: row %d's value %d is %v", e, taps, p, rows, miss/w, miss%w, got[miss])
								default:
									ran++
								}
							}
						}
					}
				}
			}
			t.Logf("%s: %d shapes hold the zeros and the per-layer values to the bit; %d swapped joins fire", d.API(), ran, fired)
		})
	}
}
