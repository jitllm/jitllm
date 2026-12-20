package jlm

import "testing"

// sampleDenoiser is the statement a motion denoiser's run carries: a
// text-to-motion diffusion model of one layer a stage, its two stages'
// blocks chained, over a skeleton of three joints.
func sampleDenoiser() *Statement {
	return &Statement{Version: StatementVersion,
		EntryGraph:   "the step's entry",
		HeadGraph:    "the guided update",
		ReadoutGraph: "the pose",
		RowParts:     3,
		Asks:         &Asks{Steps: 10, DefaultSteps: 4, Guidance: [2]float32{2, 1.5}, Windows: 3, FreeWindows: 2},
		Chain:        []ChainBlock{{Rows: 30, Width: 8, Graph: "a block"}, {Rows: 30, Width: 8, Graph: "a block"}},
	}
}

// TestADenoisersRunIsRefusedWhenItsStatementDoesNotDescribeIt holds the
// refusals the pre-36 record used to carry, now that the record is gone and
// nothing in this package is shaped like a denoiser: a statement asking for
// more free guidance windows than it runs is refused by the statement itself,
// and a chain that does not cover the blocks its run holds is refused by the
// run. The joint ordering is refused at the source instead, where the parents
// are (convert: "joint %d's parent is %d, not a joint before it") -- the
// container carries only the count.
func TestADenoisersRunIsRefusedWhenItsStatementDoesNotDescribeIt(t *testing.T) {
	ok := sampleDenoiser()
	if err := ok.Valid(); err != nil {
		t.Fatalf("the sample statement is refused: %v", err)
	}
	run := []BlockRun{{Use: UseReads, Reads: ReadsRows, Owner: OwnerOther,
		First: 0, Blocks: 2, NEmbd: 8, NFFN: 16, Out: 45, Stated: ok}}
	if err := runsValid(run); err != nil {
		t.Fatalf("a run of 2 blocks chaining 2 is refused: %v", err)
	}

	// Each violation, run against the check that is supposed to catch it. A
	// refusal that fires for neither is a refusal that was deleted.
	bad := sampleDenoiser()
	bad.Asks.FreeWindows = 4
	if err := bad.Valid(); err == nil {
		t.Error("VIOLATION: more guidance windows with no constraint than with one is valid")
	}
	bad = sampleDenoiser()
	bad.Asks.FreeWindows = 1
	if err := bad.Valid(); err == nil {
		t.Error("VIOLATION: one free guidance window is valid, and a scale is measured between two")
	}
	short := []BlockRun{{Use: UseReads, Reads: ReadsRows, Owner: OwnerOther,
		First: 0, Blocks: 2, NEmbd: 8, NFFN: 16, Out: 45, Stated: sampleDenoiser()}}
	short[0].Stated.Chain = short[0].Stated.Chain[:1]
	if err := runsValid(short); err == nil {
		t.Error("VIOLATION: a chain of one block for a run of two is valid, so a block runs nothing")
	}
	long := []BlockRun{{Use: UseReads, Reads: ReadsRows, Owner: OwnerOther,
		First: 0, Blocks: 1, NEmbd: 8, NFFN: 16, Out: 45, Stated: sampleDenoiser()}}
	if err := runsValid(long); err == nil {
		t.Error("VIOLATION: a chain of two blocks for a run of one is valid, so a block has no page")
	}
}

// TestAStatedRunCarriesWhatARequestMayAsk holds that what a caller may name
// survives the run's bytes. It is the statement's, not a record's: every run
// states its asks the same way whatever it reads.
func TestAStatedRunCarriesWhatARequestMayAsk(t *testing.T) {
	in := []BlockRun{{Use: UseReads, Reads: ReadsRows, Owner: OwnerOther,
		First: 0, Blocks: 2, NEmbd: 8, NFFN: 16, Out: 45, Stated: sampleDenoiser()}}
	w := &wbuf{}
	encodeBlockRuns(w, in)
	got := decodeBlockRuns(&rbuf{b: w.b})
	if len(got) != 1 || got[0].Stated == nil {
		t.Fatalf("the run read back %+v", got)
	}
	a, b := in[0].Stated, got[0].Stated
	if b.RowParts != a.RowParts {
		t.Errorf("VIOLATION: %d joints written, %d read back", a.RowParts, b.RowParts)
	}
	if b.ReadoutGraph != a.ReadoutGraph {
		t.Errorf("VIOLATION: the readout read back %q, wrote %q", b.ReadoutGraph, a.ReadoutGraph)
	}
	if b.Asks == nil {
		t.Fatal("VIOLATION: what a request may ask did not survive the bytes")
	}
	if *b.Asks != *a.Asks {
		t.Errorf("VIOLATION: the asks read back %+v, wrote %+v", *b.Asks, *a.Asks)
	}
	if len(b.Chain) != len(a.Chain) {
		t.Fatalf("VIOLATION: %d chained blocks written, %d read back", len(a.Chain), len(b.Chain))
	}
	for i := range a.Chain {
		if b.Chain[i].Rows != a.Chain[i].Rows || b.Chain[i].Graph != a.Chain[i].Graph {
			t.Errorf("VIOLATION: chained block %d read back %+v, wrote %+v", i, b.Chain[i], a.Chain[i])
		}
	}
}
