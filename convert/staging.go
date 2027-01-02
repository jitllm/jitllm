package convert

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
)

// What a conversion stages about the blocks and programs a picture, a clip or
// a denoiser runs before it writes them into the container's one block space
// (stated). A source states these in pieces -- a config's key, a processor's
// file, a projector's shape -- so they are gathered here first, in the
// families' own terms, and written out once.

// reads is what a staged run's first program reads.
type reads uint8

const (
	readsNothing reads = iota
	readsPixels
	readsSamples
	readsRows
)

func (r reads) String() string {
	switch r {
	case readsNothing:
		return "nothing"
	case readsPixels:
		return "pixels"
	case readsSamples:
		return "samples"
	case readsRows:
		return "rows"
	}
	return fmt.Sprintf("reads(%d)", uint8(r))
}

// owner is which blocks a staged tensor is read by: the token blocks' or a
// staged run's. A staged run's tensors are numbered in their own block space
// until stated() writes them after the token blocks.
type owner uint8

const (
	ownTokens owner = iota
	ownOther
)

// ownerOf is the blocks a staged tensor of role r is read by.
func ownerOf(r jlm.Role) owner {
	if stagedOther(r) {
		return ownOther
	}
	return ownTokens
}

// blockRun is a staged run of blocks: where it begins in the staged block
// space, how many blocks, their widths, the facts its repeated block is built
// from, the statement of its input and output, and its graphs.
type blockRun struct {
	First, Blocks    uint32
	NEmbd, NFFN, Out uint32
	NHead, NKVHead   uint32
	HeadDim          uint32
	Norm             jlm.NormKind
	Eps              float32
	AttnScale        float32
	Act              jlm.Expr
	Rope             jlm.StatedRope
	Window           int32
	Full             []int32
	VNorm            bool
	Stated           *inputStatement
	Graphs           *runGraphs
}

// decodes is what the run's first program reads, from its statement.
func (r blockRun) decodes() reads {
	st := r.Stated
	switch {
	case st == nil:
		return readsNothing
	case st.Geometry != nil:
		return readsPixels
	case st.MostSamples != 0:
		return readsSamples
	case st.Asks != nil:
		return readsRows
	}
	return readsNothing
}

// inputStatement is what a staged run states about its input and its output:
// the steps a picture passes through, the framing of a clip's samples, what a
// request may ask, where its rows stand in a prompt, its taps and its chained
// blocks.
type inputStatement struct {
	Pre                    []jlm.PreStep
	EntryDrop              int32
	Rate, Hop, MostSamples uint32
	ReadoutRows            uint32
	Side                   uint32
	CondWidth, CondRows    uint32
	RowParts               uint32
	Asks                   *jlm.Asks
	Span                   jlm.PromptSpan
	Taps                   []stagedTap
	Chain                  []chainBlock
	HeadFrom               []int32
	ChainGroup             int32
	Video                  *jlm.Video
	Geometry               *jlm.PictureGeometry
	Shape                  *jlm.RowShape
}

// chainBlock is one block of a chain: the rows and width of the grid it reads,
// and the blocks (or jlm.ChainBounds) it reads beside the one before it.
type chainBlock struct {
	Rows, Width int32
	From        []int32
}

// stagedTap is a program over the rows block Block of its run leaves.
type stagedTap struct {
	Block int32
}

// Valid refuses a statement no reader could run.
func (st *inputStatement) Valid() error {
	if err := jlm.AsksValid(st.Asks); err != nil {
		return err
	}
	if err := jlm.PicturesValid(st.Pre, int32(st.Side), st.Geometry, st.Video, len(st.Chain) > 0); err != nil {
		return err
	}
	for i, tp := range st.Taps {
		if tp.Block < 0 || i > 0 && tp.Block <= st.Taps[i-1].Block {
			return fmt.Errorf("convert: the stated tap %d reads block %d, not after the tap before it", i, tp.Block)
		}
	}
	switch {
	case len(st.Chain) > 0:
		if err := st.chainValid(); err != nil {
			return err
		}
	case len(st.HeadFrom) > 0:
		return fmt.Errorf("convert: the stated head reads %d blocks' rows and states no chain", len(st.HeadFrom))
	case st.ChainGroup != 0:
		return fmt.Errorf("convert: the statement groups its chain's rows %d a group and has no chain", st.ChainGroup)
	}
	if st.Span.GridDiv < 0 {
		return fmt.Errorf("convert: the stated rows are a grid divided by %d", st.Span.GridDiv)
	}
	return nil
}

func (st *inputStatement) chainValid() error {
	if len(st.Taps) > 0 {
		return fmt.Errorf("convert: a statement chains %d blocks and states taps beside them", len(st.Chain))
	}
	if st.ChainGroup < 0 {
		return fmt.Errorf("convert: the stated chain groups %d rows a group", st.ChainGroup)
	}
	for i := range st.Chain {
		cb := &st.Chain[i]
		if cb.Rows < 1 || cb.Width < 1 {
			return fmt.Errorf("convert: the stated chained block %d reads %d rows of %d", i, cb.Rows, cb.Width)
		}
		if err := st.sourcesValid(cb.From, i, fmt.Sprintf("chained block %d", i)); err != nil {
			return err
		}
	}
	return st.sourcesValid(st.HeadFrom, len(st.Chain)-1, "head")
}

// sourcesValid holds from, the sources a chained block or the head reads
// beside the rows the one before it left, to the chain: each an earlier block
// than at, in ascending order, or the grouping's bounds, which only a chain
// that groups rows has.
func (st *inputStatement) sourcesValid(from []int32, at int, what string) error {
	last := int32(-1)
	for _, b := range from {
		if b == jlm.ChainBounds {
			if st.ChainGroup == 0 {
				return fmt.Errorf("convert: the stated %s reads the chain's grouping bounds and the chain groups no rows", what)
			}
			continue
		}
		if b < 0 || int(b) >= at || b <= last {
			return fmt.Errorf("convert: the stated %s reads block %d's rows of a chain of %d", what, b, len(st.Chain))
		}
		last = b
	}
	return nil
}

// runGraphs is a staged run's graphs: its blocks' (Of[j] the graph of its
// jth block) and the programs beside them, each stored once.
type runGraphs struct {
	Graphs []string
	Of     []uint16
	// The programs beside the blocks, as places in Graphs counted from one:
	// zero states none.
	entry, head, readout, video int32
	taps                        []int32
}

func (g *runGraphs) Entry() string   { return g.at(g.entry) }
func (g *runGraphs) Head() string    { return g.at(g.head) }
func (g *runGraphs) Readout() string { return g.at(g.readout) }
func (g *runGraphs) Video() string   { return g.at(g.video) }

// NTaps is how many taps the run states graphs for.
func (g *runGraphs) NTaps() int {
	if g == nil {
		return 0
	}
	return len(g.taps)
}

// Tap is tap i's graph, empty past the taps stated.
func (g *runGraphs) Tap(i int) string {
	if g == nil || i < 0 || i >= len(g.taps) {
		return ""
	}
	return g.at(g.taps[i])
}

// Set states the program named slot; an unknown slot states nothing.
func (g *runGraphs) Set(slot, s string) {
	switch slot {
	case "entry":
		g.SetEntry(s)
	case "head":
		g.SetHead(s)
	case "readout":
		g.SetReadout(s)
	case "video":
		g.SetVideo(s)
	}
}

func (g *runGraphs) SetEntry(s string)   { g.entry = g.add(s) }
func (g *runGraphs) SetHead(s string)    { g.head = g.add(s) }
func (g *runGraphs) SetReadout(s string) { g.readout = g.add(s) }
func (g *runGraphs) SetVideo(s string)   { g.video = g.add(s) }
func (g *runGraphs) AddTap(s string)     { g.taps = append(g.taps, g.add(s)) }

// SetBlock states the graph of the run's jth block, growing Of to reach it.
func (g *runGraphs) SetBlock(j int, s string) {
	at := g.place(s)
	for len(g.Of) <= j {
		g.Of = append(g.Of, at)
	}
	g.Of[j] = at
}

// Block is the graph of the run's jth block, empty past Of.
func (g *runGraphs) Block(j int) string {
	if g == nil || j < 0 || j >= len(g.Of) || int(g.Of[j]) >= len(g.Graphs) {
		return ""
	}
	return g.Graphs[g.Of[j]]
}

func (g *runGraphs) at(i int32) string {
	if g == nil || i <= 0 || int(i) > len(g.Graphs) {
		return ""
	}
	return g.Graphs[i-1]
}

func (g *runGraphs) add(s string) int32 {
	if s == "" {
		return 0
	}
	for i, have := range g.Graphs {
		if have == s {
			return int32(i + 1)
		}
	}
	g.Graphs = append(g.Graphs, s)
	return int32(len(g.Graphs))
}

func (g *runGraphs) place(s string) uint16 {
	for i, have := range g.Graphs {
		if have == s {
			return uint16(i)
		}
	}
	g.Graphs = append(g.Graphs, s)
	return uint16(len(g.Graphs) - 1)
}

// mergeBlocks takes o's per-block graphs into g, keeping the programs g
// already states.
func (g *runGraphs) mergeBlocks(o *runGraphs) {
	if o == nil {
		return
	}
	at := make([]uint16, len(o.Graphs))
	for i, s := range o.Graphs {
		at[i] = g.place(s)
	}
	g.Of = g.Of[:0]
	for _, j := range o.Of {
		if int(j) < len(at) {
			g.Of = append(g.Of, at[j])
			continue
		}
		g.Of = append(g.Of, j)
	}
}
