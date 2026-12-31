package graph

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestAnExtentIsBoundBeforeAnythingReadsIt holds the boundary a stored entry
// or head graph crosses: its extents are expressions in the rows a class
// carries, binding a class resolves every one of them, and nothing past that
// reads a graph that still states one.
func TestAnExtentIsBoundBeforeAnythingReadsIt(t *testing.T) {
	// Every form the picture input's lowering derives from its rows.
	for _, c := range []struct {
		name string
		e    RowExpr
		w, h int
		want int
		says string
	}{
		{name: "the rows themselves", e: RowExpr{Mul: 1}, w: 8, h: 8, want: 64},
		{name: "a merge by two a side", e: RowExpr{WDiv: 2, HDiv: 2, Mul: 1}, w: 8, h: 8, want: 16},
		// What no expression in the row count alone can state: a stride
		// takes a ceiling on EACH side, so an odd grid keeps its last row
		// and its last column.
		{name: "a stride over an odd grid", e: RowExpr{WDiv: 2, HDiv: 2, Mul: 1}, w: 7, h: 5, want: 12},
		{name: "a gather over a merge", e: RowExpr{Mul: 4}, w: 8, h: 8, want: 256},
		{name: "two lines", e: RowExpr{Mul: 2}, w: 7, h: 1, want: 14},
		{name: "an appended row", e: RowExpr{Mul: 1, Add: 1}, w: 8, h: 8, want: 65},
		{name: "a dropped class token", e: RowExpr{Mul: 1, Add: -1}, w: 8, h: 8, want: 63},
		{name: "a frame", e: RowExpr{Mul: 1, Add: 2}, w: 3, h: 3, want: 11},
		{name: "a count of its own", e: RowExpr{Add: 1}, w: 8, h: 8, want: 1},
		{name: "a grid that does not divide", e: RowExpr{Mul: 1, Div: 4}, w: 11, h: 6,
			says: "not a whole number of 4"},
		{name: "a drop past every row", e: RowExpr{Mul: 1, Add: -9}, w: 2, h: 2,
			says: "gives an extent of -5"},
		{name: "no grid at all", e: RowExpr{Mul: 1}, w: 0, h: 8, says: "a grid of 0 by 8"},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, err := c.e.Rows(c.w, c.h)
			switch {
			case c.says != "":
				if err == nil {
					t.Fatalf("VIOLATION: a grid of %d by %d was accepted as %d", c.w, c.h, got)
				}
				if !strings.Contains(err.Error(), c.says) {
					t.Errorf("VIOLATION: it is refused as %q, which does not say %q", err, c.says)
				}
			case err != nil:
				t.Fatalf("binding a grid of %d by %d: %v", c.w, c.h, err)
			case got != c.want:
				t.Errorf("VIOLATION: a grid of %d by %d gives %d, wants %d", c.w, c.h, got, c.want)
			}
		})
	}

	t.Run("binding leaves a concrete graph", func(t *testing.T) {
		g := &Graph{Version: Version, Values: []Value{
			{Name: "rows", Width: 8},
			{Name: "merged", Width: 8, Extent: RowExpr{WDiv: 2, HDiv: 2, Mul: 1}},
		}}
		if g.Bound() {
			t.Fatal("VIOLATION: a graph stating an extent reads as bound")
		}
		if err := g.Bind(8, 8); err != nil {
			t.Fatal(err)
		}
		if !g.Bound() {
			t.Error("VIOLATION: it still states an extent after binding")
		}
		if g.Values[1].Rows != 16 {
			t.Errorf("VIOLATION: the merged rows are %d, wants 16", g.Values[1].Rows)
		}
		if g.Values[0].Rows != 0 {
			t.Errorf("VIOLATION: binding gave the step's own rows a count of %d; 0 is the step's rows "+
				"and a class's capacity is not that", g.Values[0].Rows)
		}
	})

	t.Run("verify refuses one that was not bound", func(t *testing.T) {
		g := &Graph{Version: Version, Values: []Value{{Name: "merged", Width: 8, Extent: RowExpr{WDiv: 2, HDiv: 2, Mul: 1}}}}
		err := Verify(g, Facts{})
		if err == nil {
			t.Fatal("VIOLATION: a graph stating an extent was verified")
		}
		if !strings.Contains(err.Error(), "bound before it is verified") {
			t.Errorf("VIOLATION: it is refused as %q, which does not say it was never bound", err)
		}
	})

	// An extent stated nowhere is a graph that encodes exactly as it did, so
	// every block graph already written is unchanged.
	t.Run("stating none is the zero value", func(t *testing.T) {
		if (RowExpr{}).Set() {
			t.Error("VIOLATION: the zero value states an extent")
		}
		if _, err := (RowExpr{}).Rows(8, 8); err == nil {
			t.Error("VIOLATION: binding nothing gave a count")
		}
	})
}

// TestAStoredExtentSurvivesTheContainer holds that an extent a graph is built
// with is in the bytes the container stores and comes back from them, and that
// what comes back is still unbound.
//
// The encoding is reflective: a field is carried because its name is in the
// struct, so nothing in the codec mentions an extent and nothing would fail if
// it were dropped. A stored entry or head whose extents came back as zero
// would bind to no rows at all and allocate nothing, which is why this is
// checked rather than assumed.
func TestAStoredExtentSurvivesTheContainer(t *testing.T) {
	const d = 8
	b := NewBlock(-1)
	x := b.In("x", d)
	// A merge of 2 by 2 patches into one row of four patches' width.
	y := b.Emit(OpRegroup, []ValueID{x}, []Result{{Name: "grouped", Width: 4 * d,
		Extent: RowExpr{WDiv: 2, HDiv: 2, Mul: 1, Div: 1}}}, nil, Attrs{Span: 2}, nil, nil)[0]
	b.Out(y)
	want := b.G.Values[y].Extent
	if !want.Set() {
		t.Fatal("VIOLATION: the graph was built with no extent, so this gate proved nothing")
	}

	raw, err := Encode(b.G)
	if err != nil {
		t.Fatalf("storing it: %v", err)
	}
	g, err := DecodeUnverified(raw, -1)
	if err != nil {
		t.Fatalf("reading it back: %v", err)
	}
	if g.Bound() {
		t.Fatal("VIOLATION: what came back states no extent: the container dropped it")
	}
	// By the value's id, not its name: the builder names a value for its
	// place, so a name match is a guess about the builder rather than a read
	// of the graph.
	if int(y) >= len(g.Values) {
		t.Fatalf("VIOLATION: what came back holds %d values and the merge was value %d", len(g.Values), y)
	}
	got := g.Values[y].Extent
	if got != want {
		t.Fatalf("VIOLATION: it was stored with the extent %+v and read back with %+v", want, got)
	}

	// And an unbound graph is refused before anything reads it, so a reader
	// that forgot to bind cannot run one.
	f := Facts{Inventory: map[jlm.Role]Shape{}}
	if err := Verify(g, f); err == nil || !strings.Contains(err.Error(), "was not bound") {
		t.Errorf("VIOLATION: an unbound graph verified: %v", err)
	}
	if err := g.Bind(6, 4); err != nil {
		t.Fatalf("binding a 6 by 4 grid: %v", err)
	}
	if !g.Bound() {
		t.Error("VIOLATION: a bound graph still states an extent")
	}
	if n := g.Values[y].Rows; n != 3*2 {
		t.Errorf("VIOLATION: a 6 by 4 grid merged by 2 is %d rows, wants %d", n, 3*2)
	}
}

// TestAnExtentFlowsToTheStepsPastIt holds that an extent passes from a step to
// the steps that read it, as a row count does.
//
// A head reshapes rows and then goes on computing over them: a merge states
// what it writes, and the projection after it states nothing, taking its rows
// from what it reads. If only a NUMBER flowed, every step past the first merge
// would state no rows -- meaning the step's, a live picture's, which is not
// the class's count -- and binding would leave a graph whose own verifier
// refuses it for mixing two grids.
func TestAnExtentFlowsToTheStepsPastIt(t *testing.T) {
	const d = 8
	b := NewBlock(-1)
	x := b.In("x", d)
	folded := b.Emit(OpFold, []ValueID{x}, []Result{{Name: "folded", Width: 4 * d,
		Extent: RowExpr{WDiv: 2, HDiv: 2, Mul: 1, Div: 1}}}, nil, Attrs{Span: 4}, nil, nil)[0]
	// The projection past it states no rows of its own.
	y := b.MatVec(folded, jlm.RoleProj, d)
	b.Out(y)
	if got := b.G.Values[y].Extent; got != b.G.Values[folded].Extent {
		t.Fatalf("VIOLATION: the merge states the extent %+v and the step reading it %+v",
			b.G.Values[folded].Extent, got)
	}

	f := Facts{Inventory: map[jlm.Role]Shape{jlm.RoleProj: {K: 4 * d, Rows: d}}}
	if err := b.G.Bind(6, 4); err != nil {
		t.Fatalf("binding a 6 by 4 grid: %v", err)
	}
	if n := b.G.Values[y].Rows; n != 3*2 {
		t.Errorf("VIOLATION: the step past a merge of a 6 by 4 grid is %d rows, wants %d", n, 3*2)
	}
	if err := Verify(b.G, f); err != nil {
		t.Errorf("VIOLATION: a bound graph whose extent flowed is refused: %v", err)
	}
}
