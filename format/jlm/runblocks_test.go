package jlm

import (
	"strings"
	"testing"
)

// sampleRun is a run of blocks stating everything a block is built from, as a
// picture run states it: the facts the trunk's blocks are stated from, on the
// run, with no record of their own.
func sampleRun(t *testing.T) BlockRun {
	t.Helper()
	act, err := FlaggedActivation(FlagGELU, false)
	if err != nil {
		t.Fatal(err)
	}
	return BlockRun{Use: UseReads, Owner: OwnerOther, First: 0, Blocks: 12, NEmbd: 768, NFFN: 3072, Out: 2048,
		NHead: 12, NKVHead: 12, HeadDim: 64, Norm: NormLayer, Eps: 1e-6, AttnScale: 0, Act: act,
		Rope:   StatedRope{Base: 10000, Dim: 32, Neox: true, Runs: []StatedRopeRun{{16, 0, 0}, {16, 1, 0}}},
		Window: 8, Full: []int32{3, 7}}
}

// TestARunStatesWhatItsBlocksAre holds that the facts a block is built from
// are the RUN's, not a record hanging off its statement. They used to sit in
// a StatedBlock on the statement, and the loader carried a RunConfig whose
// whole job was copying them into the record every other block is read
// through; the run states them in those same fields now, so nothing
// translates.
//
// Each case is a run whose blocks do not add up, with the words the refusal
// must name. A run whose statement CHAINS its blocks states each as a program
// of its own and repeats none, so it states none of these -- the last two
// cases hold both ends of that.
func TestARunStatesWhatItsBlocksAre(t *testing.T) {
	if err := sampleRun(t).blocksValid(); err != nil {
		t.Fatalf("the sample run does not hold: %v", err)
	}
	for _, c := range []struct {
		name  string
		wants string
		edit  func(r *BlockRun)
	}{
		{"a rotary on a third axis", "rotary run", func(r *BlockRun) { r.Rope.Runs[1].Axis = 2 }},
		{"a rotary wider than the head", "pairs of a", func(r *BlockRun) { r.Rope.Runs[0].Pairs = 40 }},
		{"whole-input blocks with no windows", "windows of 0", func(r *BlockRun) { r.Window = 0 }},
		{"a whole-input block before the first", "whole-input block -1", func(r *BlockRun) { r.Full[0] = -1 }},
		{"heads over no kv heads", "kv heads", func(r *BlockRun) { r.NKVHead = 5 }},
		{"no activation", "activation", func(r *BlockRun) { r.Act = Expr{} }},
		{"a normalization of no kind", "normalizes by kind", func(r *BlockRun) { r.Norm = 0 }},
		{"an epsilon of nothing", "epsilon", func(r *BlockRun) { r.Eps = 0 }},
		{"a chain and a repeated block beside it", "repeated block", func(r *BlockRun) {
			r.Stated = &Statement{Version: StatementVersion, Chain: make([]ChainBlock, 12)}
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			r := sampleRun(t)
			c.edit(&r)
			err := r.blocksValid()
			switch {
			case err == nil:
				t.Errorf("VIOLATION: %s holds, wants a refusal naming %q", c.name, c.wants)
			case !strings.Contains(err.Error(), c.wants):
				t.Errorf("VIOLATION: %s is refused with %v, wants one naming %q", c.name, err, c.wants)
			}
		})
	}

	// A run of no blocks states none of them, and holds: a model whose front
	// carries a denoiser and no picture writes the picture's run empty. The
	// same run given a block is refused.
	empty := BlockRun{Use: UseReads, Owner: OwnerOther}
	if err := empty.blocksValid(); err != nil {
		t.Errorf("VIOLATION: a run of no blocks is refused: %v", err)
	}
	if empty.Blocks = 1; empty.blocksValid() == nil {
		t.Error("VIOLATION: a run of one block stating no heads holds")
	}

	// A chained run states none of them, and holds.
	chained := BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: 12, NEmbd: 768, NFFN: 3072,
		Stated: &Statement{Version: StatementVersion, Chain: make([]ChainBlock, 12)}}
	if err := chained.blocksValid(); err != nil {
		t.Errorf("VIOLATION: a run that chains its blocks and states no repeated one is refused: %v", err)
	}
}
