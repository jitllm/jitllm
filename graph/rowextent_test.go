package graph

import (
	"strings"
	"testing"
)

// TestAnExtentIsBoundBeforeAnythingReadsIt holds the boundary a stored entry
// or head graph crosses: its extents are expressions in the rows a class
// carries, binding a class resolves every one of them, and nothing past that
// reads a graph that still states one.
func TestAnExtentIsBoundBeforeAnythingReadsIt(t *testing.T) {
	// Every form the tower's lowering derives from its rows.
	for _, c := range []struct {
		name string
		e    RowExpr
		r    int
		want int
		says string
	}{
		{name: "a merge's rows", e: RowExpr{Mul: 1, Div: 4}, r: 64, want: 16},
		{name: "a gather over a merge", e: RowExpr{Mul: 4}, r: 64, want: 256},
		{name: "two lines", e: RowExpr{Mul: 2}, r: 7, want: 14},
		{name: "an appended row", e: RowExpr{Mul: 1, Add: 1}, r: 64, want: 65},
		{name: "a dropped class token", e: RowExpr{Mul: 1, Add: -1}, r: 64, want: 63},
		{name: "a frame", e: RowExpr{Mul: 1, Add: 2}, r: 9, want: 11},
		{name: "a count of its own", e: RowExpr{Add: 1}, r: 64, want: 1},
		{name: "rows that do not divide", e: RowExpr{Mul: 1, Div: 4}, r: 66,
			says: "not a whole number of 4"},
		{name: "a drop past every row", e: RowExpr{Mul: 1, Add: -9}, r: 4,
			says: "gives an extent of -5"},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, err := c.e.Rows(c.r)
			switch {
			case c.says != "":
				if err == nil {
					t.Fatalf("VIOLATION: %d rows was accepted as %d", c.r, got)
				}
				if !strings.Contains(err.Error(), c.says) {
					t.Errorf("VIOLATION: it is refused as %q, which does not say %q", err, c.says)
				}
			case err != nil:
				t.Fatalf("binding %d rows: %v", c.r, err)
			case got != c.want:
				t.Errorf("VIOLATION: %d rows gives %d, wants %d", c.r, got, c.want)
			}
		})
	}

	t.Run("binding leaves a concrete graph", func(t *testing.T) {
		g := &Graph{Version: Version, Values: []Value{
			{Name: "rows", Width: 8},
			{Name: "merged", Width: 8, Extent: RowExpr{Mul: 1, Div: 4}},
		}}
		if g.Bound() {
			t.Fatal("VIOLATION: a graph stating an extent reads as bound")
		}
		if err := g.Bind(64); err != nil {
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
		g := &Graph{Version: Version, Values: []Value{{Name: "merged", Width: 8, Extent: RowExpr{Mul: 1, Div: 4}}}}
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
		if _, err := (RowExpr{}).Rows(64); err == nil {
			t.Error("VIOLATION: binding nothing gave a count")
		}
	})
}
