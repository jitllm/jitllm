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

// BlockRun is a run of the model's blocks and the graphs that run them:
// what the first graph reads, how many of the second array's blocks the run
// covers, those blocks' widths, and the graphs themselves. A model states one
// run per thing it reads, and a model read only as tokens states none.
//
// Blocks counts the array's blocks whether or not Stated lowers them, so a
// run whose blocks the container holds but whose graphs it does not state
// still takes its place: the run after it begins where it did.
type BlockRun struct {
	Reads  Reads
	Blocks uint32
	// NEmbd and NFFN are its blocks' widths, and Out the width of the rows
	// its last graph writes into the prompt.
	NEmbd, NFFN, Out uint32
	// Stated are its graphs, nil where the container holds its blocks and
	// states nothing that runs them.
	Stated *Tower
}

// BlockRuns is every run of blocks the container states, in the order their
// blocks sit in the second block array. The order is the layout, so block j
// of run i is addressed exactly where it was written.
func (f *File) BlockRuns() []BlockRun {
	v := f.vis
	if v == nil {
		return nil
	}
	out := []BlockRun{{Reads: ReadsPixels, Blocks: v.NLayer, NEmbd: v.NEmbd, NFFN: v.NFFN, Out: v.ProjDim, Stated: v.Tower}}
	if a := v.Audio; a != nil {
		out = append(out, BlockRun{Reads: ReadsSamples, Blocks: a.NLayer, NEmbd: a.NEmbd, NFFN: a.NFFN, Out: a.ProjDim, Stated: a.Tower})
	}
	if mo := v.Motion; mo != nil {
		out = append(out, BlockRun{Reads: ReadsRows, Blocks: uint32(mo.MotionBlocks()), NEmbd: mo.NEmbd, NFFN: mo.NFFN, Out: mo.Dim, Stated: mo.Tower})
	}
	return out
}
