package convert

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// rowMapGraph is a statement of one gather over one input, the row map and
// the extent it states.
func rowMapGraph(form string, args []string, e *mjExtent) *mjGraph {
	return &mjGraph{Block: []mjBlockOp{
		{Op: "in", Out: "x", Width: "embd"},
		{Op: "emit", Kind: "gather_rows", In: mjNames{"x"}, Out: "y",
			Gather: &mjRowMap{Form: form, Args: args},
			Outs:   []mjResult{{Name: "rows", Width: "embd", Extent: e}}},
		{Op: "out", In: mjNames{"y"}},
	}}
}

// TestAStatementNamesItsRowMapAndItsExtent holds the two things an entry or a
// head states that a block never had to: how a gather maps its rows, and how
// many rows it writes as an expression in the class's grid.
//
// A gather's index is a tree over the row names, which no attribute can spell,
// so the statement names one of the graph language's own maps. A name it does
// not define, or the right name over the wrong number of parameters, is
// refused by the statement rather than building a gather that reads elsewhere.
func TestAStatementNamesItsRowMapAndItsExtent(t *testing.T) {
	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	c := &jlm.Config{NLayer: 1, NEmbd: 8, NHead: 2, NKVHead: 2, HeadDim: 4, NFFN: 16, RMSEps: 1e-6}
	s := newSource(&jlm.Source{Config: c})
	// Built as a tower's entry is built: at no block of its own, its extents
	// bound to a probe grid and verified there, and returned unbound.
	build := func(g *mjGraph) (*graph.Graph, error) {
		if err := g.check(names); err != nil {
			return nil, err
		}
		used, err := usedGraphs(g)
		if err != nil {
			return nil, err
		}
		return towerGraphOf(c, s, jlm.OwnerTokens, g, used, jinja.NewDict(), nil, names, [2]int{8, 8}, nil)
	}

	// A merge of 2 by 2 patches: the rows it writes are the grid's, each side
	// halved -- not the row count over four, which a 7 by 5 grid gets wrong.
	g, err := build(rowMapGraph("drop_rows", []string{"0"}, &mjExtent{WDiv: "2", HDiv: "2"}))
	if err != nil {
		t.Fatalf("a stated row map: %v", err)
	}
	// The builder names a value for its place ("rows.1"), so the result is
	// found by the op that writes it rather than by a name match.
	var got *graph.Value
	for i := range g.Ops {
		if g.Ops[i].Kind == graph.OpGatherRows {
			got = &g.Values[g.Ops[i].Out[0]]
		}
	}
	if got == nil {
		t.Fatal("VIOLATION: the statement built no gather at all")
	}
	if want := (graph.RowExpr{WDiv: 2, HDiv: 2, Mul: 1, Div: 1}); got.Extent != want {
		t.Errorf("VIOLATION: it states the extent %+v, wants %+v", got.Extent, want)
	}
	if n, err := got.Extent.Rows(7, 5); err != nil || n != 4*3 {
		t.Errorf("VIOLATION: a 7 by 5 grid merged by 2 is %d rows (%v), wants %d", n, err, 4*3)
	}
	// The map reached the op: a gather with no index reads row 0 of its input
	// for every row, which is a different graph that verifies.
	var idx int
	for i := range g.Ops {
		if g.Ops[i].Kind == graph.OpGatherRows {
			idx = len(g.Ops[i].Attr.Expr)
		}
	}
	if idx == 0 {
		t.Error("VIOLATION: the gather states no index, so the row map reached nothing")
	}

	for _, c := range []struct {
		name, want string
		g          *mjGraph
	}{
		{"a map the language does not define", "no row map",
			rowMapGraph("every_other_row", []string{"2"}, nil)},
		{"a map over too few parameters", "which reads 2",
			rowMapGraph("upsample_rows", []string{"2"}, nil)},
		{"a map over too many parameters", "which reads 0",
			rowMapGraph("tail_row", []string{"1"}, nil)},
		{"an extent of no rows at all", "no rows at all",
			rowMapGraph("drop_rows", []string{"0"}, &mjExtent{WDiv: "0", HDiv: "0", Mul: "0", Div: "0", Add: "0"})},
	} {
		if _, err := build(c.g); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("VIOLATION: %s: the statement said %v, want a refusal naming %q", c.name, err, c.want)
		}
	}
}
