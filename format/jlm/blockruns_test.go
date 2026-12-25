package jlm

import (
	"reflect"
	"testing"
)

// reading is a run of blocks over an input, stating what its blocks are: a
// run whose blocks do not add up is refused where it is read (blocksValid),
// so a fixture states them rather than leaving them zero.
func reading(t *testing.T, first, blocks uint32) BlockRun {
	t.Helper()
	act, err := FlaggedActivation(FlagGELU, false)
	if err != nil {
		t.Fatal(err)
	}
	return BlockRun{Use: UseReads, Owner: OwnerOther, First: first, Blocks: blocks,
		NEmbd: 16, NFFN: 32, Out: 32, NHead: 4, NKVHead: 4, HeadDim: 8, Norm: NormRMS, Eps: 1e-5, Act: act}
}

// stating is reading with a statement and a graph table on it.
func stating(t *testing.T, first, blocks uint32, st *Statement, gs *BlockGraphs) BlockRun {
	t.Helper()
	r := reading(t, first, blocks)
	r.Stated, r.Graphs = st, gs
	return r
}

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
//
// The runs the prompt's inputs go through are laid out by the converter and
// not here (convert.TestARunBeginsWhereTheOneBeforeItEnded); what this holds
// is the one derivation this package still makes, the token blocks' own runs.
func TestEveryRunStatesWhatItIsForAndWhereItBegins(t *testing.T) {
	// A model of 24 token blocks with one prediction block past them.
	c := &Config{NLayer: 24, NEmbd: 64, NFFN: 128,
		Blocks: BlockGraphs{Of: make([]uint16, 25), Graphs: []string{""}}}
	runs := ModelRuns(c)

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
		case r.Decodes() != w.reads:
			t.Errorf("VIOLATION: run %d reads %v, wants %v", i, r.Decodes(), w.reads)
		case r.First != w.first:
			t.Errorf("VIOLATION: run %d begins at block %d of its inventory, wants %d", i, r.First, w.first)
		case r.Blocks != w.blocks:
			t.Errorf("VIOLATION: run %d covers %d blocks, wants %d", i, r.Blocks, w.blocks)
		}
	}
	// The prediction's blocks begin where the trunk's end, in the same
	// inventory: a reader taking them from its own index would bind the
	// TRUNK's pages.
	trunk, pred := runs[0], runs[1]
	if pred.First != trunk.First+trunk.Blocks {
		t.Errorf("VIOLATION: the prediction's run begins at %d and the trunk's covers %d blocks from %d",
			pred.First, trunk.Blocks, trunk.First)
	}
	if trunk.Owner != pred.Owner {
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

// TestARunCarriesItsStatementThroughTheBytes holds that everything a run says
// survives the container's bytes: where it begins, how many blocks it covers,
// the statement its blocks run and the graphs selected per block. This is the
// only place those statements live from version 36 on -- there is no section
// beside the runs to fall back on -- so a field that does not round-trip is a
// field a reader silently loses.
func TestARunCarriesItsStatementThroughTheBytes(t *testing.T) {
	st := &Statement{Version: StatementVersion,
		EntryDrop: 1, Chain: []ChainBlock{{Rows: 376, Width: 8}}}
	if err := st.Valid(); err != nil {
		t.Fatal(err)
	}
	gs := &BlockGraphs{Of: []uint16{0, 1, 0}, Graphs: []string{"a block", "another"}}
	gs.SetEntry("the clip's entry")
	gs.SetHead("the clip's head")
	in := []BlockRun{
		{Use: UseTrunk, Owner: OwnerTokens, First: 0, Blocks: 6, NEmbd: 32, NFFN: 64},
		// A run the container holds blocks for and states nothing that runs
		// them: it still takes its place, so the run after it begins past it.
		reading(t, 0, 2),
		stating(t, 2, 1, st, gs),
	}
	w := &wbuf{}
	encodeBlockRuns(w, in)
	got := decodeBlockRuns(&rbuf{b: w.b})
	if len(got) != len(in) {
		t.Fatalf("VIOLATION: %d runs written, %d read back", len(in), len(got))
	}
	for i := range in {
		a, b := in[i], got[i]
		if a.Use != b.Use || a.Decodes() != b.Decodes() || a.Owner != b.Owner || a.First != b.First ||
			a.Blocks != b.Blocks || a.NEmbd != b.NEmbd || a.NFFN != b.NFFN || a.Out != b.Out {
			t.Errorf("VIOLATION: run %d was written %+v and read back %+v", i, a, b)
		}
	}
	if got[1].Stated != nil {
		t.Errorf("VIOLATION: a run that stated nothing read back the statement %+v", got[1].Stated)
	}
	if got[1].Graphs != nil {
		t.Errorf("VIOLATION: a run that declared no graphs read back %+v", got[1].Graphs)
	}
	s := got[2].Stated
	if s == nil {
		t.Fatal("VIOLATION: the run's statement did not survive the bytes, so its blocks run nothing")
	}
	if s.EntryDrop != st.EntryDrop || len(s.Chain) != len(st.Chain) {
		t.Errorf("VIOLATION: the statement read back %+v, wrote %+v", s, st)
	}
	if len(s.Chain) == len(st.Chain) && (s.Chain[0].Rows != st.Chain[0].Rows ||
		s.Chain[0].Width != st.Chain[0].Width) {
		t.Errorf("VIOLATION: the chained block read back %+v, wrote %+v", s.Chain[0], st.Chain[0])
	}
	// What the run RUNS is the table's, not the statement's: the programs
	// round-trip there or a reader runs nothing.
	if tb := got[2].Graphs; tb == nil || tb.Entry() != "the clip's entry" || tb.Head() != "the clip's head" {
		t.Errorf("VIOLATION: the run's programs did not survive the bytes: entry %q, head %q",
			tb.Entry(), tb.Head())
	}
	g := got[2].Graphs
	if g == nil {
		t.Fatal("VIOLATION: the run's block graphs did not survive the bytes")
	}
	if len(g.Of) != len(gs.Of) || len(g.Graphs) != len(gs.Graphs) {
		t.Fatalf("VIOLATION: the graphs read back %+v, wrote %+v", g, gs)
	}
	for j := range gs.Of {
		if g.Of[j] != gs.Of[j] {
			t.Errorf("VIOLATION: block %d names graph %d, wrote %d", j, g.Of[j], gs.Of[j])
		}
	}
	// A chained block of no rows is refused: the statement is checked, not
	// taken on trust, and this is the violation that proves the check runs.
	bad := *st
	bad.Chain = []ChainBlock{{Rows: 0, Width: 8}}
	if err := bad.Valid(); err == nil {
		t.Fatal("a chained block of no rows is valid")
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
			reading(t, 0, 4),
		}}
	got, err := decodeConfig(encodeConfig(c))
	if err != nil {
		t.Fatalf("reading back what it wrote: %v", err)
	}
	if len(got.Runs) != len(c.Runs) {
		t.Fatalf("VIOLATION: it was written with %d runs and read back with %d", len(c.Runs), len(got.Runs))
	}
	for i, want := range c.Runs {
		// A run carries an activation expression and two slices now, so it is
		// compared whole rather than with !=.
		if !reflect.DeepEqual(got.Runs[i], want) {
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
