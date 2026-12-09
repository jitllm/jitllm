package composer

import (
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestComposedCPUGatherNone runs an element gather and a row gather whose
// index names graph.GatherNone for some of their outputs on the CPU, over
// enough rows that the gathers run in vector registers: those outputs are
// zero, the rest their sources'; a gather whose every index is none is
// zero. GatherNone is the top of the index's range, so a source check that
// compared it as a signed word would read the last source element in its
// place.
func TestComposedCPUGatherNone(t *testing.T) {
	const R, W = 37, 6
	rng := rand.New(rand.NewSource(47))
	b := graph.New()
	x := b.In("x", W)
	var ex graph.Index
	row, col := ex.In(graph.GatherRow), ex.In(graph.GatherCol)
	elems := b.Emit(graph.OpGatherElems, []graph.ValueID{x}, []graph.Result{{Name: "elems", Width: W, Rows: R}}, nil,
		ex.Attrs(ex.Where(ex.Less(col, ex.K(W/2)), ex.Add(ex.Mul(row, ex.K(W)), col), ex.K(graph.GatherNone))), nil, nil)[0]
	var rx graph.Index
	rr := rx.In(graph.GatherRow)
	rows := b.Emit(graph.OpGatherRows, []graph.ValueID{elems}, []graph.Result{{Name: "rows", Width: W, Rows: R}}, nil,
		rx.Attrs(rx.Where(rx.Less(rr, rx.K(R-5)), rr, rx.K(graph.GatherNone))), nil, nil)[0]
	var nx graph.Index
	none := b.Emit(graph.OpGatherElems, []graph.ValueID{x}, []graph.Result{{Name: "none", Width: W, Rows: R}}, nil,
		nx.Attrs(nx.Add(nx.K(graph.GatherNone), nx.K(0))), nil, nil)[0]
	b.Out(b.Add(rows, none))
	g := b.G
	in := RandRow(rng, R*W, 1)
	want := make([]float32, R*W)
	for r := range R - 5 {
		copy(want[r*W:r*W+W/2], in[r*W:r*W+W/2])
	}
	_, codes, err := Default().Form(Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: R, Page: 64, Keys: 1}, Device: cpuDevice(hostArm())})
	if err != nil {
		t.Fatal(err)
	}
	vals := map[graph.ValueID][]uint32{g.In[0]: f32Words(in)}
	if err := runCPUGridValues(hostArm(), codes, g, vals, [3][]uint32{}, nil, func(graph.ValueID) int { return R }, nil); err != nil {
		t.Fatal(err)
	}
	got := wordsF32(vals[g.Out[0]])[:R*W]
	bad := 0
	for i := range want {
		if got[i] != want[i] {
			if bad < 4 {
				t.Errorf("row %d, column %d: %v, want %v", i/W, i%W, got[i], want[i])
			}
			bad++
		}
	}
	if bad > 0 {
		t.Fatalf("%d of %d values are not their source's or zero", bad, R*W)
	}
	t.Logf("%d rows of %d: the gathered half of each of the first %d rows its source's, every value an index of none names zero", R, W, R-5)
}
