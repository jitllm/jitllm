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
	in.ReadoutGraph = "the readout's ops"
	in.ChainGroup = 3
	in.Chain = []ChainBlock{
		{Rows: 4, Width: 8, Graph: "the first chained block's ops", From: []int32{0, 1}},
		{Rows: 4, Width: 8, Graph: "the second chained block's ops", From: []int32{ChainBounds}},
	}
	in.Shape = &TowerShape{Patch: 14, Lead: 1, Tail: 2, Merge: 2, Marks: 3, RowsAttend: true}
	// In the geometry codec's own normal form: it reads a list the writer
	// left absent back as an empty one, which is faithful and not a loss, so
	// the fixture states it the way a container holds it.
	gw := &wbuf{}
	encodeGeometry(gw, &PictureGeometry{Bounds: PictureBounds{Unit: 14, MaxPatches: 64}})
	in.Geometry = decodeGeometry(&rbuf{b: gw.b})
	in.Rate, in.Hop, in.MostSamples = 16000, 160, 480000
	in.ReadoutRows, in.Side, in.CondWidth, in.CondRows, in.Joints = 300, 27, 1024, 2, 30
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
