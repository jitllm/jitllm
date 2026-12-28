package composer

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/graph"
)

// sideJoinGraph is front.json's side input of a model with taps and
// per-layer inputs both: x times 0 broadcast to taps rows of e (taps.zero),
// joined before the p per-layer values (concat), or after them where swap.
func sideJoinGraph(e, taps, p int, swap bool) (*graph.Graph, graph.ValueID) {
	b := graph.New()
	x, pl := b.In("x", e), b.In("pl", p)
	tz := b.Emit(graph.OpMap, []graph.ValueID{x}, []graph.Result{{Name: "taps.zero", Width: taps * e}}, nil,
		graph.Attrs{Fn: graph.MapMul, Const: 0}, nil, nil)[0]
	in := []graph.ValueID{tz, pl}
	if swap {
		in = []graph.ValueID{pl, tz}
	}
	b.Out(b.Emit(graph.OpConcat, in, []graph.Result{{Name: "side", Width: taps*e + p}}, nil, graph.Attrs{}, nil, nil)[0])
	return b.G, pl
}

// sideJoinMiss is the row and value where got, rows of taps*e zeros and then
// pl's p values, first misses them; ok where it holds them to the bit.
func sideJoinMiss(got, pl []float32, rows, e, taps, p int) (row, at int, ok bool) {
	w := taps*e + p
	for r := range rows {
		for i := range w {
			g := got[r*w+i]
			if i < taps*e && g != 0 || i >= taps*e && math.Float32bits(g) != math.Float32bits(pl[r*p+i-taps*e]) {
				return r, i, false
			}
		}
	}
	return 0, 0, true
}

// TestComposedCPUSideJoinsTheTaps forms front.json's side input of a model
// with taps and per-layer inputs both on the CPU, at ragged widths and row
// counts, the output poisoned: each row is the taps' zeros and then the
// per-layer values to the bit. The join's operands swapped is the violation.
func TestComposedCPUSideJoinsTheTaps(t *testing.T) {
	rng := rand.New(rand.NewSource(53))
	cpuOn := hostArm()
	ran, fired := 0, 0
	for _, e := range []int{1, 3, 7, 16, 33} {
		for _, taps := range []int{1, 2, 3} {
			for _, p := range []int{1, 5, 16, 34} {
				for _, rows := range []int{1, 3, 8} {
					x, pl := RandRow(rng, rows*e, 4), RandRow(rng, rows*p, 1)
					for _, swap := range []bool{false, true} {
						g, plID := sideJoinGraph(e, taps, p, swap)
						got, err := formHeadOnCPUWith(t, cpuOn, g, rows, x, &headWeights{},
							map[graph.ValueID][]uint32{plID: unsafe.Slice((*uint32)(unsafe.Pointer(&pl[0])), len(pl))})
						if err != nil {
							t.Fatalf("e %d, %d taps, p %d, %d rows: %v", e, taps, p, rows, err)
						}
						r, at, ok := sideJoinMiss(got, pl, rows, e, taps, p)
						switch {
						case swap && !ok:
							fired++
						case swap:
							t.Fatalf("VIOLATION: e %d, %d taps, p %d, %d rows: the per-layer values before the zeros read as after them", e, taps, p, rows)
						case !ok:
							t.Fatalf("e %d, %d taps, p %d, %d rows: row %d's value %d is %v", e, taps, p, rows, r, at, got[r*(taps*e+p)+at])
						default:
							ran++
						}
					}
				}
			}
		}
	}
	t.Logf("%d shapes hold the zeros and the per-layer values to the bit; %d swapped joins fire", ran, fired)
}
