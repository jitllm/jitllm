package jlm

import "fmt"

// Reads is what a run of blocks reads: the representation its source hands
// the first graph over them: the representation its
// source hands it. It names an input, never a kind of model.
type Reads uint8

const (
	// ReadsNothing is a run of blocks whose first graph reads no outside input.
	ReadsNothing Reads = iota
	// ReadsPixels is a decoded picture's samples.
	ReadsPixels
	// ReadsSamples is a clip's samples as its source stores them.
	ReadsSamples
	// ReadsRows is rows the caller brings: a denoiser's step input.
	ReadsRows
)

func (r Reads) String() string {
	switch r {
	case ReadsNothing:
		return "nothing"
	case ReadsPixels:
		return "pixels"
	case ReadsSamples:
		return "samples"
	case ReadsRows:
		return "rows"
	}
	return fmt.Sprintf("Reads(%d)", uint8(r))
}

// BlockUse is what a run of blocks is run for. It is not the inventory that
// holds its weights: a model's trunk, its head blocks and its prediction
// blocks all bind the token blocks' weights, so what a run is FOR cannot be
// recovered from whose weights it reads.
type BlockUse uint8

const (
	// UseNone is no statement of what a run is for, which is no run. It is
	// never read as the trunk's: a container that states no use for a run
	// states nothing about it.
	UseNone BlockUse = iota
	// UseTrunk is the blocks a token runs through, the model's own.
	UseTrunk
	// UseHead is the blocks a head runs past the trunk.
	UseHead
	// UsePredict is the blocks a prediction runs past the trunk.
	UsePredict
	// UseReads is the blocks run for something the prompt carries -- a
	// picture, a clip, rows a caller brings -- which Reads names.
	UseReads
)

func (u BlockUse) String() string {
	switch u {
	case UseTrunk:
		return "the trunk"
	case UseHead:
		return "a head"
	case UsePredict:
		return "a prediction"
	case UseReads:
		return "what the prompt carries"
	}
	return "nothing"
}

// BlockRun is a run of the model's blocks and the graphs that run them: what
// it is run for, what its first graph reads, where its blocks begin and how
// many it covers, their widths, and the graphs themselves.
//
// First and Blocks are its extent in the block space of the inventory that
// holds its weights, counted in blocks and not in pages: WeightsOf maps a
// block onto the page it reads, and several blocks may read one. Blocks is
// the extent whether or not a graph is stated for every one of them, so a run
// the container holds blocks for and states no graphs for still takes its
// place and the run after it begins where it was written. Deriving the next
// run's place from how many graphs this one states moves every run after an
// unstated one.
type BlockRun struct {
	Use    BlockUse
	Reads  Reads
	Owner  Owner
	First  uint32
	Blocks uint32
	// NEmbd and NFFN are its blocks' widths, and Out the width of the rows
	// its last graph writes into the prompt.
	NEmbd, NFFN, Out uint32
	// Stated are its graphs, nil where the container holds its blocks and
	// states nothing that runs them.
	Stated *Tower
}

// BlockRuns is every run of the model's blocks: the trunk a token runs
// through, the head or prediction blocks past it, and one run per thing the
// prompt carries. Each states what it is run for, which inventory holds its
// weights and where its blocks begin in that inventory's block space.
//
// A container states this from v35 on. One written before it states only the
// pieces this is derived from, so this is the one place that derives it, and
// the uses are told apart here rather than by subtracting counts from one
// another.
func (f *File) BlockRuns() []BlockRun {
	var out []BlockRun
	if c := f.cfg; c != nil {
		out = append(out, BlockRun{Use: UseTrunk, Owner: OwnerTokens, First: 0, Blocks: c.NLayer,
			NEmbd: c.NEmbd, NFFN: c.NFFN})
		if n := c.HeadBlocks(); n != 0 {
			out = append(out, BlockRun{Use: UseHead, Owner: OwnerTokens, First: c.NLayer, Blocks: n,
				NEmbd: c.NEmbd, NFFN: c.NFFN})
		}
		if n := c.PredictionBlocks(); n != 0 {
			out = append(out, BlockRun{Use: UsePredict, Owner: OwnerTokens, First: c.NLayer, Blocks: n,
				NEmbd: c.NEmbd, NFFN: c.NFFN})
		}
	}
	v := f.vis
	if v == nil {
		return out
	}
	at := uint32(0)
	run := func(r Reads, blocks, embd, ffn, out uint32, st *Tower) BlockRun {
		b := BlockRun{Use: UseReads, Reads: r, Owner: OwnerOther, First: at, Blocks: blocks,
			NEmbd: embd, NFFN: ffn, Out: out, Stated: st}
		at += blocks
		return b
	}
	out = append(out, run(ReadsPixels, v.NLayer, v.NEmbd, v.NFFN, v.ProjDim, v.Tower))
	if a := v.Audio; a != nil {
		out = append(out, run(ReadsSamples, a.NLayer, a.NEmbd, a.NFFN, a.ProjDim, a.Tower))
	}
	if mo := v.Motion; mo != nil {
		out = append(out, run(ReadsRows, uint32(mo.MotionBlocks()), mo.NEmbd, mo.NFFN, mo.Dim, mo.Tower))
	}
	return out
}
