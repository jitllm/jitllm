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
	// Graphs are its blocks' graphs, one selected per block of the run:
	// Graphs.Of[j] names the graph of its jth block. Nil where it declares
	// none; a run that declares them states one for every block it covers,
	// and a short table is a container that is wrong rather than a licence
	// to build those blocks some other way.
	Graphs *BlockGraphs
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
	if c := f.cfg; c != nil && len(c.Runs) != 0 {
		out := append([]BlockRun(nil), c.Runs...)
		// A container written before the runs carried their statements has
		// them in the vision section, told apart there by what each run
		// reads; one written since carries each run's whole.
		if f.ver < 36 {
			for i := range out {
				out[i].Stated = f.statedFor(out[i].Reads)
			}
		}
		return out
	}
	return f.derivedRuns()
}

// statedFor is the graphs the container states for a run reading r.
func (f *File) statedFor(r Reads) *Tower {
	v := f.vis
	if v == nil {
		return nil
	}
	switch r {
	case ReadsPixels:
		return v.Tower
	case ReadsSamples:
		if v.Audio != nil {
			return v.Audio.Tower
		}
	case ReadsRows:
		if v.Motion != nil {
			return v.Motion.Tower
		}
	}
	return nil
}

// derivedRuns is BlockRuns for a container written before it stated them. A
// container that states its runs never reaches here.
func (f *File) derivedRuns() []BlockRun { return RunsOf(f.cfg, f.vis) }

// RunsOf is the runs a model's blocks make, told apart from the pieces a
// record states rather than from one another: the trunk is the config's
// layers, a head's or a prediction's blocks are what the record says follow
// them, and each thing the prompt carries is a run of its own beginning where
// the one before it ended. It is what a conversion states and what a
// container written before the statement is read by, so the two cannot
// disagree.
func RunsOf(c *Config, v *Vision) []BlockRun {
	var out []BlockRun
	if c != nil {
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

// encodeBlockRuns writes the runs as version v states them: a run carries its
// own statement from 36 on, and before that the statements are in the vision
// section, so writing one at an older version must not put them here. The
// version word has to mean what the bytes are.
func encodeBlockRuns(w *wbuf, rs []BlockRun, v uint32) {
	w.u32(uint32(len(rs)))
	for i := range rs {
		r := &rs[i]
		w.u8(uint8(r.Use))
		w.u8(uint8(r.Reads))
		w.u8(uint8(r.Owner))
		w.u32(r.First)
		w.u32(r.Blocks)
		w.u32(r.NEmbd)
		w.u32(r.NFFN)
		w.u32(r.Out)
		// The statement a run runs, carried by the run: a reader takes it
		// whole and never asks what kind of input it is for.
		if v >= 36 {
			w.bool(r.Stated != nil)
			if r.Stated != nil {
				encodeTowerWhole(w, r.Stated)
			}
		}
		if r.Graphs == nil {
			w.u8(0)
			continue
		}
		w.u8(1)
		encodeBlockGraphs(w, r.Graphs)
	}
}

func decodeBlockRuns(r *rbuf, v uint32) []BlockRun {
	// A run is a use, what it reads, its inventory, and four widths.
	var out []BlockRun
	stride := 1 + 1 + 1 + 4*5 + 1
	if v >= 36 {
		stride++
	}
	for range r.count(stride) {
		b := BlockRun{Use: BlockUse(r.u8()), Reads: Reads(r.u8()), Owner: Owner(r.u8()),
			First: r.u32(), Blocks: r.u32(), NEmbd: r.u32(), NFFN: r.u32(), Out: r.u32()}
		if v >= 36 && r.bool() {
			b.Stated = decodeTowerWhole(r)
		}
		if r.u8() != 0 {
			g := decodeBlockGraphs(r)
			b.Graphs = &g
		}
		out = append(out, b)
	}
	return out
}

// RunsRestated is RunsOf with the graphs an earlier statement attached kept,
// matched by what each run is for. A conversion states a run's graphs before
// the counts beside them are known -- a tower states the picture's blocks
// while the trunk's block graphs do not exist yet, so PredictionBlocks has
// nothing to read -- and a record frozen then names one run too few. The
// counts are taken afresh here, once everything is stated, and the graphs are
// carried over, so the runs and the graphs cannot disagree.
func RunsRestated(c *Config, v *Vision, prev []BlockRun) []BlockRun {
	// The old record must not be the input to its own replacement: HeadBlocks
	// and PredictionBlocks read c.Runs and treat a record that states no run
	// of a use as stating none, so a frozen record keeps its own omission.
	// Cleared, they derive the counts from the blocks themselves.
	c.Runs = nil
	out := RunsOf(c, v)
	for i := range out {
		for j := range prev {
			if prev[j].Use == out[i].Use && prev[j].Reads == out[i].Reads && prev[j].Graphs != nil {
				out[i].Graphs = prev[j].Graphs
				break
			}
		}
	}
	return out
}

// WithRunGraphs is rs with the graphs g attached to the run that reads r. A
// run states the graphs of the blocks it covers; the rest are left as they
// were.
func WithRunGraphs(rs []BlockRun, r Reads, g *BlockGraphs) []BlockRun {
	for i := range rs {
		if rs[i].Use == UseReads && rs[i].Reads == r {
			rs[i].Graphs = g
		}
	}
	return rs
}
