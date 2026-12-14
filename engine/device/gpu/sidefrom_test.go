package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/graph"
)

// sideGraph is a block of one stream reading its side inputs through each
// of reads, each op of one input and one output.
func sideGraph(reads ...graph.Op) *graph.Graph {
	g := &graph.Graph{Values: []graph.Value{{Name: "x", Width: 8}, {Name: "side", Width: 1024}}, In: []graph.ValueID{0, 1}}
	for _, o := range reads {
		o.In = []graph.ValueID{1}
		o.Out = []graph.ValueID{graph.ValueID(len(g.Values))}
		g.Values = append(g.Values, graph.Value{Name: "piece", Width: o.Attr.Width})
		g.Ops = append(g.Ops, o)
	}
	g.Out = []graph.ValueID{0}
	return g
}

func sideSlice(off, w int) graph.Op {
	return graph.Op{Kind: graph.OpSlice, Attr: graph.Attrs{Offset: off, Width: w}}
}

// TestSideInputsBindFromTheBlocksPiece holds sideFrom to what blocks of one
// structure share a form by: two blocks whose only difference is the piece
// of the side inputs they slice state one graph once each is read from its
// piece, the slice's offset within the view; a side input read by anything
// but slices, or from before the alignment, is left as stated, and the
// stated graph is never written.
func TestSideInputsBindFromTheBlocksPiece(t *testing.T) {
	a, b := sideGraph(sideSlice(256, 256)), sideGraph(sideSlice(512, 256))
	oa, at := sideFrom(a)
	ob, bt := sideFrom(b)
	if at != 256 || bt != 512 || oa[0].Attr.Offset != 0 || ob[0].Attr.Offset != 0 {
		t.Fatalf("pieces at 256 and 512 bound from %d and %d, sliced at %d and %d: want 256, 512, 0, 0", at, bt, oa[0].Attr.Offset, ob[0].Attr.Offset)
	}
	if a.Ops[0].Attr.Offset != 256 {
		t.Fatalf("the stated graph was written: its slice reads from %d", a.Ops[0].Attr.Offset)
	}
	if _, at := sideFrom(sideGraph(sideSlice(300, 8), sideSlice(200, 8))); at != 192 {
		t.Fatalf("slices from 300 and 200 bound from %d, want 192: the least, aligned down", at)
	}
	for name, g := range map[string]*graph.Graph{
		"a slice before the alignment": sideGraph(sideSlice(40, 8)),
		"a reader other than a slice":  sideGraph(sideSlice(256, 8), graph.Op{Kind: graph.OpMap}),
		"a slice of heads":             sideGraph(graph.Op{Kind: graph.OpSlice, Attr: graph.Attrs{Offset: 256, Width: 8, HeadDim: 16}}),
	} {
		if ops, at := sideFrom(g); at != 0 || &ops[0] != &g.Ops[0] {
			t.Errorf("%s: bound from %d, want the graph as stated", name, at)
		}
	}
}
