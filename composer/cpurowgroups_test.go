package composer

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/graph"
)

// The row groupings' gates (graph.OpRowGroupPool, graph.OpRowGroupSpread):
// the composed form against a reference written here, at ragged group sizes
// and at the widths a tail exercises. The grouping is the gate's own data,
// so a form that pooled uniform groups, the whole run, or the leading rows
// fails it.

const rowGroupGuard = 0x7FC0DEAD

// RowGroupBounds is the gate's grouping over n fine rows: a group of one, a
// group of many, two uneven ones, an empty one, a short tail group, rows
// before the first group and rows past the last. Its 6 groups do not divide
// 16 rows; RowGroupBoundsDividing's 8 do, which is the count a form would cut
// with the call's rows if the grouping were a grid of them (composer's
// liveOf).
func RowGroupBounds(n int) []uint32 {
	b := []uint32{1, 2, 7, 9, 9, 13, 14}
	for i := range b {
		b[i] = min(b[i], uint32(n))
	}
	return b
}

// RowGroupBoundsDividing is a grouping of 8 groups over n rows, ragged as
// the other is and leaving the last row outside every group.
func RowGroupBoundsDividing(n int) []uint32 {
	b := []uint32{0, 1, 4, 4, 5, 9, 11, 14, 15}
	for i := range b {
		b[i] = min(b[i], uint32(n))
	}
	return b
}

// RowGroupData is n rows of w elements, no two alike.
func RowGroupData(n, w int) []float32 {
	x := make([]float32, n*w)
	for i := range x {
		x[i] = float32(math.Sin(0.311*float64(i)+0.7)*(1+float64(i%5)/3)) + float32(i%7)/8
	}
	return x
}

// RowGroupPoolRef is OpRowGroupPool's definition: each group's rows summed,
// held to the rows the input has from the group's first and to s, over that
// count where mean.
func RowGroupPoolRef(x []float32, b []uint32, n, w, s int, mean bool) []float32 {
	g := len(b) - 1
	out := make([]float32, g*w)
	for k := range g {
		lo, hi := int(b[k]), int(b[k+1])
		cnt := min(min(max(hi-lo, 0), max(n-lo, 0)), s)
		for e := range w {
			sum := 0.0
			for i := range cnt {
				sum += float64(x[(lo+i)*w+e])
			}
			if mean && cnt > 0 {
				sum /= float64(cnt)
			}
			out[k*w+e] = float32(sum)
		}
	}
	return out
}

// RowGroupHolder is the group holding fine row r, len(b)-1 for none.
func RowGroupHolder(b []uint32, r int) int {
	for k := range len(b) - 1 {
		if int(b[k]) <= r && r < int(b[k+1]) {
			return k
		}
	}
	return len(b) - 1
}

// RowGroupSpreadRef is OpRowGroupSpread's definition: each fine row its
// group's coarse row, zero for a row no group holds.
func RowGroupSpreadRef(coarse []float32, b []uint32, n, w int) []float32 {
	out := make([]float32, n*w)
	for r := range n {
		if k := RowGroupHolder(b, r); k < len(b)-1 {
			copy(out[r*w:(r+1)*w], coarse[k*w:(k+1)*w])
		}
	}
	return out
}

// RowGroupPoolGraph is x pooled into len(b)-1 rows, reading at most span
// rows a group.
func RowGroupPoolGraph(w, groups, span int, mean bool) (*graph.Graph, graph.ValueID, graph.ValueID, graph.ValueID) {
	b := graph.New()
	x := b.In("x", w)
	bd := b.In("bounds", groups+1)
	b.G.Values[bd].Elem, b.G.Values[bd].Rows = graph.ElemU32, 1
	out := b.RowGroupPool(x, bd, groups, span, mean)
	b.Out(out)
	return b.G, x, bd, out
}

// RowGroupSpreadGraph is coarse rows spread back over fine rows.
func RowGroupSpreadGraph(w, groups, fine int) (*graph.Graph, graph.ValueID, graph.ValueID, graph.ValueID) {
	b := graph.New()
	x := b.In("coarse", w)
	b.G.Values[x].Rows = groups
	bd := b.In("bounds", groups+1)
	b.G.Values[bd].Elem, b.G.Values[bd].Rows = graph.ElemU32, 1
	out := b.RowGroupSpread(x, bd, fine)
	b.Out(out)
	return b.G, x, bd, out
}

// runRowGroups forms g at rows rows on the CPU and runs it, each value's
// buffer followed by guard words: in and bounds hold the inputs, out is read
// back, and a word written past any of them fails.
func runRowGroups(t *testing.T, cpuOn cpuArm, g *graph.Graph, rows int, in graph.ValueID, x []float32, bd graph.ValueID, b []uint32,
	out graph.ValueID, n int) []float32 {
	t.Helper()
	const guard = 32
	r := Default().WithoutInt8(DeviceCPU)
	_, codes, err := r.Form(Request{Graph: g, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(cpuOn), Apart: true})
	if err != nil {
		t.Fatal(err)
	}
	poison := func(n int) []uint32 {
		w := make([]uint32, n)
		for i := range w {
			w[i] = rowGroupGuard
		}
		return w
	}
	bufs := map[string][]uint32{}
	for v := range g.Values {
		n := g.Values[v].Rows
		if n == 0 {
			n = rows
		}
		bufs[g.Values[v].Name] = poison(n*g.Values[v].Width + guard)
	}
	xb := bufs[g.Values[in].Name]
	for i, f := range x {
		xb[i] = math.Float32bits(f)
	}
	copy(bufs[g.Values[bd].Name], b)
	if err := runCPUCalls(cpuOn, codes, g, bufs); err != nil {
		t.Fatal(err)
	}
	for v := range g.Values {
		w := bufs[g.Values[v].Name]
		if slices.ContainsFunc(w[len(w)-guard:], func(u uint32) bool { return u != rowGroupGuard }) {
			t.Fatalf("value %s: a word written past its end", g.Values[v].Name)
		}
	}
	got := make([]float32, n)
	for i := range got {
		got[i] = math.Float32frombits(bufs[g.Values[out].Name][i])
	}
	return got
}

func rowGroupDiff(got, want []float32) (float64, int) {
	worst, at := 0.0, -1
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(d) || d > worst {
			worst, at = d, i
		}
	}
	return worst, at
}

// TestComposedCPURowGroupPool holds graph.OpRowGroupPool to its definition
// on the CPU: every width a tail exercises, a sum and a mean, and a form
// bounded at the largest group as well as one bounded at nothing. The
// grouping is ragged -- a group of one, an empty one, a tail group, rows
// before the first group and past the last -- so a pool over uniform
// groups, over the whole run or over the leading rows fails.
func TestComposedCPURowGroupPool(t *testing.T) { gateComposedCPURowGroupPool(t, hostArm()) }
func gateComposedCPURowGroupPool(t *testing.T, cpuOn cpuArm) {
	const N = 16
	for _, b := range [][]uint32{RowGroupBounds(N), RowGroupBoundsDividing(N)} {
		gateCPURowGroupPoolOver(t, cpuOn, N, b)
	}
}

func gateCPURowGroupPoolOver(t *testing.T, cpuOn cpuArm, N int, b []uint32) {
	G := len(b) - 1
	for _, w := range []int{1, 2, 3, 7, 8, 9, 16, 17, 33} {
		for _, mean := range []bool{false, true} {
			for _, span := range []int{0, 4, 5, 6, 8} {
				name := fmt.Sprintf("g%d/w%d/mean%v/span%d", G, w, mean, span)
				t.Run(name, func(t *testing.T) {
					x := RowGroupData(N, w)
					g, in, bd, out := RowGroupPoolGraph(w, G, span, mean)
					got := runRowGroups(t, cpuOn, g, N, in, x, bd, b, out, G*w)
					s := span
					if s <= 0 {
						s = N
					}
					want := RowGroupPoolRef(x, b, N, w, s, mean)
					if d, at := rowGroupDiff(got, want); d > 1e-5 {
						for i := range want {
							if math.Abs(float64(got[i])-float64(want[i])) > 1e-5 {
								t.Logf("group %d element %d: %g, want %g", i/w, i%w, got[i], want[i])
							}
						}
						t.Fatalf("element %d: %g, want %g (worst %.2e)", at, got[at], want[at], d)
					}
					// The violation: the same rows in uniform groups. A form
					// that ignored the bounds would match it.
					uni := make([]uint32, G+1)
					for k := range uni {
						uni[k] = uint32(min(k*(N/G), N))
					}
					if d, _ := rowGroupDiff(got, RowGroupPoolRef(x, uni, N, w, s, mean)); d <= 1e-5 {
						t.Fatalf("uniform groups give the same answer as %v: the bounds are not read", b)
					}
				})
			}
		}
	}
}

// TestComposedCPURowGroupSpread holds graph.OpRowGroupSpread to its
// definition on the CPU: each fine row its group's coarse row over the same
// ragged bounds, and zero for the rows before the first group and at or
// past the last. A spread that repeated row 0, or read the group index as
// the row, fails.
func TestComposedCPURowGroupSpread(t *testing.T) { gateComposedCPURowGroupSpread(t, hostArm()) }
func gateComposedCPURowGroupSpread(t *testing.T, cpuOn cpuArm) {
	const N = 16
	for _, b := range [][]uint32{RowGroupBounds(N), RowGroupBoundsDividing(N)} {
		gateCPURowGroupSpreadOver(t, cpuOn, N, b)
	}
}

func gateCPURowGroupSpreadOver(t *testing.T, cpuOn cpuArm, N int, b []uint32) {
	G := len(b) - 1
	for _, w := range []int{1, 3, 8, 9, 17, 33} {
		t.Run(fmt.Sprintf("g%d/w%d", G, w), func(t *testing.T) {
			coarse := RowGroupData(G, w)
			g, in, bd, out := RowGroupSpreadGraph(w, G, N)
			got := runRowGroups(t, cpuOn, g, N, in, coarse, bd, b, out, N*w)
			want := RowGroupSpreadRef(coarse, b, N, w)
			if d, at := rowGroupDiff(got, want); d != 0 {
				t.Fatalf("element %d: %g, want %g (worst %.2e)", at, got[at], want[at], d)
			}
			zeros := 0
			for r := range N {
				if RowGroupHolder(b, r) == G {
					zeros++
				}
			}
			if zeros == 0 {
				t.Fatal("no row lies outside every group: the gate cannot see the zero")
			}
			// The violation: each row reading its own index's coarse row.
			bad := make([]float32, N*w)
			for r := range N {
				copy(bad[r*w:(r+1)*w], coarse[min(r, G-1)*w:])
			}
			if d, _ := rowGroupDiff(got, bad); d == 0 {
				t.Fatal("row r reads coarse row r: the bounds are not read")
			}
			t.Logf("%d of %d rows hold no group", zeros, N)
		})
	}
}

// TestComposedCPURowGroupRoundTrip pools fine rows and spreads them back:
// every row of a group takes that group's pooled row, so the answer is the
// pool repeated down each group and zero outside them.
func TestComposedCPURowGroupRoundTrip(t *testing.T) { gateComposedCPURowGroupRoundTrip(t, hostArm()) }
func gateComposedCPURowGroupRoundTrip(t *testing.T, cpuOn cpuArm) {
	const N, W = 16, 12
	b := RowGroupBounds(N)
	G := len(b) - 1
	x := RowGroupData(N, W)
	bld := graph.New()
	in := bld.In("x", W)
	bd := bld.In("bounds", G+1)
	bld.G.Values[bd].Elem, bld.G.Values[bd].Rows = graph.ElemU32, 1
	pooled := bld.RowGroupPool(in, bd, G, 0, true)
	out := bld.RowGroupSpread(pooled, bd, N)
	bld.Out(out)
	got := runRowGroups(t, cpuOn, bld.G, N, in, x, bd, b, out, N*W)
	want := RowGroupSpreadRef(RowGroupPoolRef(x, b, N, W, N, true), b, N, W)
	if d, at := rowGroupDiff(got, want); d > 1e-5 {
		t.Fatalf("element %d: %g, want %g (worst %.2e)", at, got[at], want[at], d)
	}
}
