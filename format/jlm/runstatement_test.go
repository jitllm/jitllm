package jlm

import "testing"

// TestARunCarriesTheGraphsItRuns: a run's statement comes back from the run
// record with the graphs its blocks RUN, not merely its shape.
//
// The statement is the graphs. A run record that carried a tower's widths,
// its window, its span and its taps but none of their ops would decode a
// statement that states nothing to run, and every gate that reads a tower's
// SHAPE would still pass -- which is how that very defect reached a commit:
// encodeTower never wrote the graph strings, because the vision section
// wrote them in a record of its own, keyed by the towers it held.
func TestARunCarriesTheGraphsItRuns(t *testing.T) {
	in := sampleTower(t)
	in.ReadoutGraph = "the readout's ops"
	in.Chain = []ChainBlock{{Rows: 4, Width: 8, Graph: "the first chained block's ops"},
		{Rows: 4, Width: 8, Graph: "the second chained block's ops"}}
	in.Shape = &TowerShape{Patch: 14, Lead: 1, Tail: 2, Merge: 2, Marks: 3, RowsAttend: true}

	w := &wbuf{}
	encodeTowerWhole(w, in)
	got := decodeTowerWhole(&rbuf{b: w.b})
	if got == nil {
		t.Fatal("a statement written whole read back as none")
	}
	for _, c := range []struct {
		what     string
		want, in string
	}{
		{"the entry", in.EntryGraph, got.EntryGraph},
		{"the head", in.HeadGraph, got.HeadGraph},
		{"the readout", in.ReadoutGraph, got.ReadoutGraph},
	} {
		if c.in != c.want {
			t.Errorf("%s's ops read back %q, stated %q", c.what, c.in, c.want)
		}
	}
	if len(got.Chain) != len(in.Chain) {
		t.Fatalf("%d chained blocks read back, %d stated", len(got.Chain), len(in.Chain))
	}
	for i := range in.Chain {
		if got.Chain[i].Graph != in.Chain[i].Graph {
			t.Errorf("chained block %d's ops read back %q, stated %q", i, got.Chain[i].Graph, in.Chain[i].Graph)
		}
	}
	if len(got.Taps) != len(in.Taps) {
		t.Fatalf("%d taps read back, %d stated", len(got.Taps), len(in.Taps))
	}
	for i := range in.Taps {
		if got.Taps[i].Graph != in.Taps[i].Graph {
			t.Errorf("tap %d's ops read back %q, stated %q", i, got.Taps[i].Graph, in.Taps[i].Graph)
		}
	}
	if got.Shape == nil || *got.Shape != *in.Shape {
		t.Errorf("the shape read back %+v, stated %+v", got.Shape, in.Shape)
	}
}
