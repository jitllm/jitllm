package jlm

import (
	"reflect"
	"testing"
)

// TestARunCarriesEveryPartOfItsStatement: a run's statement comes back from
// the run record EQUAL to the one that went in, compared whole.
//
// It is compared whole on purpose. The statement was split across four
// records -- the tower's own, the graphs, the chain grouping and the
// geometry, each keyed by the towers the vision section held -- and moving it
// onto the run dropped two of them in turn: first every graph its blocks run,
// then the chain's grouping and each block's sources. Both times every gate
// that read a tower's SHAPE passed, because the shape was perfect. A gate
// that lists the fields it checks can only catch the pieces whoever wrote it
// thought of; this one fails for any part of the statement that does not
// survive the trip, including parts added after it was written.
func TestARunCarriesEveryPartOfItsStatement(t *testing.T) {
	in := sampleTower(t)
	in.ChainGroup = 3
	in.Chain = []ChainBlock{
		{Rows: 4, Width: 8, From: []int32{0, 1}},
		{Rows: 4, Width: 8, From: []int32{ChainBounds}},
	}
	in.Shape = &RowShape{Patch: 14, Lead: 1, Tail: 2, Merge: 2, Marks: 3, RowsAttend: true}
	// In the geometry codec's own normal form: it reads a list the writer
	// left absent back as an empty one, which is faithful and not a loss, so
	// the fixture states it the way a container holds it.
	gw := &wbuf{}
	encodeGeometry(gw, &PictureGeometry{Bounds: PictureBounds{Unit: 14, MaxPatches: 64}})
	in.Geometry = decodeGeometry(&rbuf{b: gw.b})
	in.Rate, in.Hop, in.MostSamples = 16000, 160, 480000
	in.ReadoutRows, in.Side, in.CondWidth, in.CondRows, in.RowParts = 300, 27, 1024, 2, 30
	in.Asks = &Asks{Steps: 50, DefaultSteps: 10, Guidance: [2]float32{1.5, 2.5}, Windows: 4, FreeWindows: 1}

	w := &wbuf{}
	encodeTowerWhole(w, in)
	got := decodeTowerWhole(&rbuf{b: w.b})
	if got == nil {
		t.Fatal("a statement written whole read back as none")
	}
	if !reflect.DeepEqual(in, got) {
		t.Errorf("the statement did not survive the run record.\n stated: %+v\n read:   %+v", in, got)
		rv, gv := reflect.ValueOf(*in), reflect.ValueOf(*got)
		for i := range rv.NumField() {
			if f := rv.Type().Field(i); f.IsExported() &&
				!reflect.DeepEqual(rv.Field(i).Interface(), gv.Field(i).Interface()) {
				t.Errorf("  %s: stated %v, read %v", f.Name, rv.Field(i).Interface(), gv.Field(i).Interface())
			}
		}
	}
}

// TestARunCarriesEveryProgramItStates is the table's half of the gate above,
// and it exists because the table had none.
//
// The video's entry slot was added to BlockGraphs with its accessors and NOT
// to the codec, so a converter wrote it, the run carried it in memory, and it
// vanished on the round trip. Seven families shipped containers the engine
// then refused at Open by name, for a graph the converter had in fact built.
// A gate that listed the slots it checks would have missed it the same way
// the statement's gate would have: this one fills EVERY slot with a distinct
// value and fails for any that does not come back.
func TestARunCarriesEveryProgramItStates(t *testing.T) {
	gs := &BlockGraphs{}
	gs.SetEntry("the entry's ops")
	gs.SetHead("the head's ops")
	gs.SetReadout("the readout's ops")
	gs.SetVideo("the video entry's ops")
	gs.AddTap("the first tap's ops")
	gs.AddTap("the second tap's ops")
	gs.SetBlock(0, "a block's ops")
	gs.SetBlock(1, "another block's ops")

	in := []BlockRun{{Use: UseTrunk, Owner: OwnerTokens, First: 0, Blocks: 2, NEmbd: 8, NFFN: 16,
		Graphs: gs}}
	var w wbuf
	encodeBlockRuns(&w, in)
	got := decodeBlockRuns(&rbuf{b: w.b})
	if len(got) != 1 || got[0].Graphs == nil {
		t.Fatal("VIOLATION: the run's table did not survive the bytes at all")
	}
	g := got[0].Graphs
	for _, c := range []struct{ what, want, got string }{
		{"entry", gs.Entry(), g.Entry()},
		{"head", gs.Head(), g.Head()},
		{"readout", gs.Readout(), g.Readout()},
		{"video's entry", gs.Video(), g.Video()},
		{"tap 0", gs.Tap(0), g.Tap(0)},
		{"tap 1", gs.Tap(1), g.Tap(1)},
		{"block 0", gs.Graph(0), g.Graph(0)},
		{"block 1", gs.Graph(1), g.Graph(1)},
	} {
		if c.got != c.want {
			t.Errorf("VIOLATION: the %s read back %q, wrote %q: a slot the codec does not carry "+
				"is a program the engine refuses the container for", c.what, c.got, c.want)
		}
	}
	if n := g.NTaps(); n != 2 {
		t.Errorf("VIOLATION: %d taps read back, wrote 2", n)
	}
}
