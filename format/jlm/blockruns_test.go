package jlm

import "testing"

// TestEveryRunStatesWhatItIsForAndWhereItBegins holds the two things a run
// must say that nothing else can say for it.
//
// What a run is FOR is not whose weights it reads: a trunk, a head's blocks
// and a prediction's blocks all read the token blocks', so the use cannot be
// recovered from the inventory. And where a run BEGINS is its own statement,
// never the sum of how many blocks the runs before it happen to state graphs
// for -- a run whose blocks the container holds and whose graphs it states
// none of still takes its place, and deriving the next run's place from the
// graphs moves every run after an unstated one.
func TestEveryRunStatesWhatItIsForAndWhereItBegins(t *testing.T) {
	// A model of 24 token blocks with one prediction block past them, and two
	// things the prompt carries: a picture of 2 blocks and a clip of 3.
	f := &File{
		H:   &Header{NBlocks: 25, NVisBlocks: 5},
		cfg: &Config{NLayer: 24, NEmbd: 64, NFFN: 128, Blocks: BlockGraphs{Of: make([]uint16, 25), Graphs: []string{""}}},
		vis: &before36{NLayer: 2, NEmbd: 32, NFFN: 64, ProjDim: 64, Tower: &Tower{},
			Audio: &clipBefore36{NLayer: 3, NEmbd: 16, NFFN: 32, ProjDim: 64, Tower: &Tower{}}},
	}
	runs := f.BlockRuns()

	type want struct {
		use    BlockUse
		owner  Owner
		reads  Reads
		first  uint32
		blocks uint32
	}
	wants := []want{
		{UseTrunk, OwnerTokens, ReadsNothing, 0, 24},
		{UsePredict, OwnerTokens, ReadsNothing, 24, 1},
		{UseReads, OwnerOther, ReadsPixels, 0, 2},
		{UseReads, OwnerOther, ReadsSamples, 2, 3},
	}
	if len(runs) != len(wants) {
		t.Fatalf("VIOLATION: the model states %d runs of blocks, wants %d: %+v", len(runs), len(wants), runs)
	}
	for i, w := range wants {
		r := runs[i]
		switch {
		case r.Use != w.use:
			t.Errorf("VIOLATION: run %d is run for %v, wants %v", i, r.Use, w.use)
		case r.Owner != w.owner:
			t.Errorf("VIOLATION: run %d reads %v weights, wants %v", i, r.Owner, w.owner)
		case r.Reads != w.reads:
			t.Errorf("VIOLATION: run %d reads %v, wants %v", i, r.Reads, w.reads)
		case r.First != w.first:
			t.Errorf("VIOLATION: run %d begins at block %d of its inventory, wants %d", i, r.First, w.first)
		case r.Blocks != w.blocks:
			t.Errorf("VIOLATION: run %d covers %d blocks, wants %d", i, r.Blocks, w.blocks)
		}
	}

	// The clip's run begins past the picture's, in the same inventory. A
	// reader that took its blocks from its own index instead of its stated
	// first block would bind the PICTURE's pages -- the same inventory, the
	// same shapes, another run's weights.
	pic, clip := runs[2], runs[3]
	if clip.First != pic.First+pic.Blocks {
		t.Errorf("VIOLATION: the clip's run begins at %d and the picture's covers %d blocks from %d",
			clip.First, pic.Blocks, pic.First)
	}
	if pic.Owner != clip.Owner {
		t.Fatal("VIOLATION: the two runs read different inventories, so this gate proved nothing about either")
	}

	// A use the container does not state is no run's use, and never the
	// trunk's: a run of no stated use says nothing about itself.
	if UseNone != 0 {
		t.Error("VIOLATION: no stated use is not the zero value, so an unstated run takes a use")
	}
	if UseTrunk == UseNone {
		t.Error("VIOLATION: the trunk's use is the unstated one, so an unstated run reads as the trunk")
	}
}

// TestAWrittenContainerStatesItsRuns holds that the runs a container is
// written with are the runs it is read back with, so a reader asks the
// statement rather than subtracting one count from another. A record that
// wrote them and did not read them back would leave every reader on the
// derivation and the statement would carry nothing.
func TestAWrittenContainerStatesItsRuns(t *testing.T) {
	c := &Config{NLayer: 6, NEmbd: 32, NFFN: 64,
		Runs: []BlockRun{
			{Use: UseTrunk, Owner: OwnerTokens, First: 0, Blocks: 6, NEmbd: 32, NFFN: 64},
			{Use: UsePredict, Owner: OwnerTokens, First: 6, Blocks: 2, NEmbd: 32, NFFN: 64},
			{Use: UseReads, Reads: ReadsSamples, Owner: OwnerOther, First: 0, Blocks: 4, NEmbd: 16, NFFN: 32, Out: 32},
		}}
	got, err := decodeConfig(encodeConfig(c))
	if err != nil {
		t.Fatalf("reading back what it wrote: %v", err)
	}
	if len(got.Runs) != len(c.Runs) {
		t.Fatalf("VIOLATION: it was written with %d runs and read back with %d", len(c.Runs), len(got.Runs))
	}
	for i, want := range c.Runs {
		if got.Runs[i] != want {
			t.Errorf("VIOLATION: run %d was written %+v and read back %+v", i, want, got.Runs[i])
		}
	}
	// And the counts a reader asks for come from them, not from a subtraction:
	// this record states two prediction blocks and its block-graph table says
	// nothing at all.
	if n := got.PredictionBlocks(); n != 2 {
		t.Errorf("VIOLATION: it states 2 prediction blocks and reads %d", n)
	}
}
