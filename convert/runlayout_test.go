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
// This is the only place those numbers are made (source.stated calls runsOf
// once), so it is the only place that can be wrong about them.
func TestARunBeginsWhereTheOneBeforeItEnded(t *testing.T) {
	cfg := func() *jlm.Config {
		return &jlm.Config{NLayer: 24, NEmbd: 64, NFFN: 128,
			Blocks: jlm.BlockGraphs{Of: make([]uint16, 24), Graphs: []string{"a block"}}}
	}
	// A picture of 2 blocks, a clip of 3, and a denoiser of one layer a stage
	// -- StepBlocks is both stages', so 2 blocks. The picture states no
	// tower at all: it must still take its place.
	// What a run reads is its statement's to say (jlm.BlockRun.Decodes), so
	// the clip's statement bounds the samples it takes and the denoiser's
	// says what a request may ask. The picture's states nothing at all, on
	// purpose: it reads nothing and must still take its place, which is the
	// whole point of this gate.
	front := func() *vision {
		return &vision{NLayer: 2, NEmbd: 32, NFFN: 64, ProjDim: 64,
			Audio: &audioFront{NLayer: 3, NEmbd: 16, NFFN: 32, ProjDim: 64,
				Statement: &jlm.Statement{MostSamples: 480000, Rate: 16000}},
			Motion: &denoiser{NLayer: 1, NEmbd: 16, NFFN: 32, Dim: 45,
				Statement: &jlm.Statement{Asks: &jlm.Asks{}}}}
	}

	runs := runsOf(cfg(), front())
	var reads []jlm.BlockRun
	for _, r := range runs {
		if r.Use == jlm.UseReads {
			reads = append(reads, r)
		}
	}
	want := []struct {
		reads  jlm.Reads
		first  uint32
		blocks uint32
	}{
		{jlm.ReadsNothing, 0, 2},
		{jlm.ReadsSamples, 2, 3},
		{jlm.ReadsRows, 5, 2},
	}
	if len(reads) != len(want) {
		t.Fatalf("VIOLATION: %d runs for the prompt's inputs, want %d: %+v", len(reads), len(want), reads)
	}
	for i, w := range want {
		r := reads[i]
		switch {
		case r.Decodes() != w.reads:
			t.Errorf("VIOLATION: run %d reads %v, wants %v", i, r.Decodes(), w.reads)
		case r.First != w.first:
			t.Errorf("VIOLATION: the run reading %v begins at block %d, wants %d", r.Decodes(), r.First, w.first)
		case r.Blocks != w.blocks:
			t.Errorf("VIOLATION: the run reading %v covers %d blocks, wants %d", r.Decodes(), r.Blocks, w.blocks)
		}
		if r.Owner != jlm.OwnerOther {
			t.Errorf("VIOLATION: the run reading %v reads %v weights, wants the second inventory",
				r.Decodes(), r.Owner)
		}
	}

	// Each begins exactly where the one before it ended, with no gap and no
	// overlap. Stated as the arithmetic rather than as the numbers above, so
	// a change to the fixture cannot quietly make this vacuous.
	for i := 1; i < len(reads); i++ {
		if got, prev := reads[i].First, reads[i-1]; got != prev.First+prev.Blocks {
			t.Errorf("VIOLATION: the run reading %v begins at %d and the one before it covers %d from %d",
				reads[i].Decodes(), got, prev.Blocks, prev.First)
		}
	}
	if reads[0].First != 0 {
		t.Errorf("VIOLATION: the first of the prompt's runs begins at %d, not at its inventory's first block",
			reads[0].First)
	}
	// The picture's run states nothing, and the two runs after it still begin
	// past its blocks. This is the arm that fails if a reader ever derives a
	// run's place from the graphs the run before it states.
	if reads[0].Stated != nil {
		t.Fatal("VIOLATION: the picture's run states a tower, so this gate no longer covers an unstated run")
	}

	// A later stage changing an earlier run's block count moves every run
	// after it, because the runs are taken afresh and never frozen.
	f := front()
	f.NLayer = 7
	moved := runsOf(cfg(), f)
	var after []jlm.BlockRun
	for _, r := range moved {
		if r.Use == jlm.UseReads {
			after = append(after, r)
		}
	}
	if len(after) != len(reads) {
		t.Fatalf("VIOLATION: %d runs after the picture grew, want %d", len(after), len(reads))
	}
	if after[0].Blocks != 7 {
		t.Fatalf("VIOLATION: the picture's run covers %d blocks, want the 7 it was given", after[0].Blocks)
	}
	for i := 1; i < len(after); i++ {
		if got, prev := after[i].First, after[i-1]; got != prev.First+prev.Blocks {
			t.Errorf("VIOLATION: after the picture grew, the run reading %v begins at %d and the one "+
				"before it covers %d from %d", after[i].Decodes(), got, prev.Blocks, prev.First)
		}
		if after[i].First == reads[i].First {
			t.Errorf("VIOLATION: the run reading %v still begins at %d after the run before it grew by 5",
				after[i].Decodes(), after[i].First)
		}
	}

	// The token blocks' own runs are a separate block space and are not moved
	// by anything the prompt's inputs state: a trunk that began past a
	// picture would read the picture's pages.
	trunk := runs[0]
	if trunk.Use != jlm.UseTrunk || trunk.First != 0 || trunk.Owner != jlm.OwnerTokens {
		t.Errorf("VIOLATION: the trunk is %+v, wants the token blocks' first %d", trunk, 0)
	}
}

// TestAFrontWithoutAPictureStatesNoPictureRun: a front carrying only a
// denoiser states no run of picture blocks, which would state no heads and
// be refused at Open.
func TestAFrontWithoutAPictureStatesNoPictureRun(t *testing.T) {
	c := &jlm.Config{NLayer: 4, NEmbd: 64, NFFN: 128,
		Blocks: jlm.BlockGraphs{Of: make([]uint16, 4), Graphs: []string{"a block"}}}
	f := &vision{Motion: &denoiser{NLayer: 1, NEmbd: 16, NFFN: 32, Dim: 45,
		Statement: &jlm.Statement{Asks: &jlm.Asks{}}}}
	var reads []jlm.BlockRun
	for _, r := range runsOf(c, f) {
		if r.Use == jlm.UseReads {
			reads = append(reads, r)
		}
	}
	if len(reads) != 1 || reads[0].Decodes() != jlm.ReadsRows || reads[0].First != 0 {
		t.Fatalf("a front with only a denoiser states %d runs: %+v", len(reads), reads)
	}
}
