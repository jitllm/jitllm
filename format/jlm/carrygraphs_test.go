package jlm

import "testing"

// TestTwoRunsReadingAlikeKeepTheirOwnGraphs holds the identity a restatement
// matches runs by. Two runs may read the SAME thing -- a statement naming a
// second run of picture blocks -- and matching only on (use, reads) gave both
// of them the FIRST one's graphs, so one run ran another run's blocks with no
// reader able to tell.
//
// The order runs of a kind are stated in is what does not move: the counts
// beside them are taken afresh, so First may legitimately differ between the
// statement carried in and the runs derived now, which is the whole reason the
// graphs are carried rather than re-derived.
func TestTwoRunsReadingAlikeKeepTheirOwnGraphs(t *testing.T) {
	g := func(name string) *BlockGraphs {
		return &BlockGraphs{Of: []uint16{0}, Graphs: []string{name}}
	}
	// What a run reads is its statement's, not a label: a statement with a
	// picture's geometry decodes pixels, one that bounds its samples decodes
	// a signal (BlockRun.Decodes). The fixture states them so the matching
	// below is the matching the container really does.
	decoding := func(r Reads) *Statement {
		t := &Statement{Version: StatementVersion, Side: 32}
		switch r {
		case ReadsPixels:
			t.Geometry = testGeometry()
		case ReadsSamples:
			t.MostSamples = 16000
		}
		return t
	}
	reads := func(r Reads, first, blocks uint32, gs *BlockGraphs) BlockRun {
		return BlockRun{Use: UseReads, Owner: OwnerOther, First: first, Blocks: blocks,
			Stated: decoding(r), Graphs: gs}
	}
	prev := []BlockRun{
		{Use: UseTrunk, Owner: OwnerTokens, Blocks: 4, Graphs: g("the trunk's")},
		reads(ReadsPixels, 0, 2, g("the first picture run's")),
		reads(ReadsPixels, 2, 3, g("the second picture run's")),
		reads(ReadsSamples, 5, 1, g("the clip's")),
	}
	// The runs as a fresh derivation makes them: the same kinds in the same
	// order, with the counts moved, and no graphs of their own yet.
	out := []BlockRun{
		{Use: UseTrunk, Owner: OwnerTokens, Blocks: 4},
		reads(ReadsPixels, 0, 7, nil),
		reads(ReadsPixels, 7, 3, nil),
		reads(ReadsSamples, 10, 1, nil),
	}
	CarryRunGraphs(out, prev)

	want := []string{"the trunk's", "the first picture run's", "the second picture run's", "the clip's"}
	for i := range out {
		if out[i].Graphs == nil {
			t.Fatalf("VIOLATION: run %d (%v) carried no graphs", i, out[i].Decodes())
		}
		if got := out[i].Graphs.Graphs[0]; got != want[i] {
			t.Errorf("VIOLATION: run %d (%v, %d blocks at %d) carries %q, wants %q",
				i, out[i].Decodes(), out[i].Blocks, out[i].First, got, want[i])
		}
	}
	// The arm that fails if the identity goes back to (use, reads): the two
	// picture runs must not share one table.
	if out[1].Graphs == out[2].Graphs {
		t.Error("VIOLATION: both picture runs carry the same graphs, so one runs the other's blocks")
	}
	// And the fixture has to contain two runs that read alike, or this gate
	// is about nothing.
	alike := 0
	for i := range out {
		if out[i].Use == UseReads && out[i].Decodes() == ReadsPixels {
			alike++
		}
	}
	if alike < 2 {
		t.Fatalf("the fixture states %d runs reading pixels: this gate sees nothing", alike)
	}

	// A run of a kind the statement carried and the derivation did not simply
	// has nowhere to land: it is dropped, never written onto another kind's.
	short := []BlockRun{{Use: UseTrunk, Owner: OwnerTokens, Blocks: 4}}
	CarryRunGraphs(short, prev)
	if short[0].Graphs == nil || short[0].Graphs.Graphs[0] != "the trunk's" {
		t.Errorf("VIOLATION: the trunk carries %+v", short[0].Graphs)
	}
}
