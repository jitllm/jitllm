package convert

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestARunBeginsWhereTheOneBeforeItEnded holds the one thing only the
// converter can say about the runs the prompt's inputs go through: where each
// one's blocks begin in the inventory that holds them.
//
// They share that inventory. A reader that took a run's blocks from its own
// index instead of its stated first block would bind the run BEFORE it -- the
// same inventory, the same shapes, another run's weights -- and nothing would
// say so. And the extent is the blocks the container HOLDS, never the blocks
// a statement happens to state graphs for: a run the container holds blocks
// for and states nothing for still takes its place, so deriving the next
// run's place from the graphs moves every run after an unstated one.
//
// This is the only place those numbers are made (source.stated calls
// stagedRuns once), so it is the only place that can be wrong about them.
func TestARunBeginsWhereTheOneBeforeItEnded(t *testing.T) {
	// A picture of 2 blocks, a clip of 3, and a denoiser of one layer a stage
	// -- StepBlocks is both stages', so 2 blocks. The picture states no
	// tower at all: it must still take its place.
	// What a run reads is its statement's to say (blockRun.decodes), so
	// the clip's statement bounds the samples it takes and the denoiser's
	// says what a request may ask. The picture's states nothing at all, on
	// purpose: it reads nothing and must still take its place, which is the
	// whole point of this gate.
	front := func() *vision {
		return &vision{NLayer: 2, NEmbd: 32, NFFN: 64, ProjDim: 64,
			Audio: &audioFront{NLayer: 3, NEmbd: 16, NFFN: 32, ProjDim: 64,
				Statement: &inputStatement{MostSamples: 480000, Rate: 16000}},
			Motion: &denoiser{NLayer: 1, NEmbd: 16, NFFN: 32, Dim: 45,
				Statement: &inputStatement{Asks: &jlm.Asks{}}}}
	}

	runs := stagedRuns(front())
	want := []struct {
		reads  reads
		first  uint32
		blocks uint32
	}{
		{readsNothing, 0, 2},
		{readsSamples, 2, 3},
		{readsRows, 5, 2},
	}
	if len(runs) != len(want) {
		t.Fatalf("VIOLATION: %d runs for the prompt's inputs, want %d: %+v", len(runs), len(want), runs)
	}
	for i, w := range want {
		r := runs[i]
		switch {
		case r.decodes() != w.reads:
			t.Errorf("VIOLATION: run %d reads %v, wants %v", i, r.decodes(), w.reads)
		case r.First != w.first:
			t.Errorf("VIOLATION: the run reading %v begins at block %d, wants %d", r.decodes(), r.First, w.first)
		case r.Blocks != w.blocks:
			t.Errorf("VIOLATION: the run reading %v covers %d blocks, wants %d", r.decodes(), r.Blocks, w.blocks)
		}
	}

	// Each begins exactly where the one before it ended, with no gap and no
	// overlap. Stated as the arithmetic rather than as the numbers above, so
	// a change to the fixture cannot quietly make this vacuous.
	for i := 1; i < len(runs); i++ {
		if got, prev := runs[i].First, runs[i-1]; got != prev.First+prev.Blocks {
			t.Errorf("VIOLATION: the run reading %v begins at %d and the one before it covers %d from %d",
				runs[i].decodes(), got, prev.Blocks, prev.First)
		}
	}
	if runs[0].First != 0 {
		t.Errorf("VIOLATION: the first of the prompt's runs begins at %d, not at its inventory's first block",
			runs[0].First)
	}
	// The picture's run states nothing, and the two runs after it still begin
	// past its blocks. This is the arm that fails if a reader ever derives a
	// run's place from the graphs the run before it states.
	if runs[0].Stated != nil {
		t.Fatal("VIOLATION: the picture's run states a tower, so this gate no longer covers an unstated run")
	}

	// A later stage changing an earlier run's block count moves every run
	// after it, because the runs are taken afresh and never frozen.
	f := front()
	f.NLayer = 7
	after := stagedRuns(f)
	if len(after) != len(runs) {
		t.Fatalf("VIOLATION: %d runs after the picture grew, want %d", len(after), len(runs))
	}
	if after[0].Blocks != 7 {
		t.Fatalf("VIOLATION: the picture's run covers %d blocks, want the 7 it was given", after[0].Blocks)
	}
	for i := 1; i < len(after); i++ {
		if got, prev := after[i].First, after[i-1]; got != prev.First+prev.Blocks {
			t.Errorf("VIOLATION: after the picture grew, the run reading %v begins at %d and the one "+
				"before it covers %d from %d", after[i].decodes(), got, prev.Blocks, prev.First)
		}
		if after[i].First == runs[i].First {
			t.Errorf("VIOLATION: the run reading %v still begins at %d after the run before it grew by 5",
				after[i].decodes(), after[i].First)
		}
	}
}

// TestAFrontWithoutAPictureStatesNoPictureRun: a front carrying only a
// denoiser states no run of picture blocks, which would state no heads and
// be refused at Open.
func TestAFrontWithoutAPictureStatesNoPictureRun(t *testing.T) {
	f := &vision{Motion: &denoiser{NLayer: 1, NEmbd: 16, NFFN: 32, Dim: 45,
		Statement: &inputStatement{Asks: &jlm.Asks{}}}}
	runs := stagedRuns(f)
	if len(runs) != 1 || runs[0].decodes() != readsRows || runs[0].First != 0 {
		t.Fatalf("a front with only a denoiser states %d runs: %+v", len(runs), runs)
	}
}
