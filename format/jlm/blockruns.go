package jlm

import "fmt"

// Reads is what a run of blocks reads: the representation its source hands
// the first graph over them. It names an input, never a kind of model.
//
// It is DERIVED from the run's statement (BlockRun.Decodes) and is not stored
// beside it. A model takes one prompt and writes one output whether its
// prompt carries text alone or pictures and clips with it; the one thing that
// has to be known is which encoder a piece of that prompt needs, which is this
// and nothing more. Storing it too made the container say the same thing
// twice, and two statements of one fact can disagree.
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

// Decodes is what this run's source hands its first graph, read off the
// statement that run carries rather than off a label beside it: a picture's
// grid where it states one, a sampled signal where it bounds the samples it
// takes, and the caller's own rows where a request may ask for steps. A run
// with no statement, or one that states none of the three, reads nothing
// outside the model.
//
// This is the whole of what "multi-modal" costs the engine: which encoder a
// piece of the prompt needs. Nothing past this asks.
func (r BlockRun) Decodes() Reads {
	st := r.Stated
	switch {
	case st == nil:
		return ReadsNothing
	case st.Geometry != nil:
		return ReadsPixels
	case st.MostSamples != 0:
		return ReadsSamples
	case st.Asks != nil:
		return ReadsRows
	}
	return ReadsNothing
}

// blocksValid is why the facts a run states its blocks from do not add up,
// nil when they do. They are held here, beside where they are written, rather
// than in the statement, which says how the run's INPUT becomes rows and not
// what a block of it does.
func (r BlockRun) blocksValid() error {
	if r.Stated != nil && len(r.Stated.Chain) > 0 {
		if r.NHead != 0 || r.NKVHead != 0 || r.HeadDim != 0 || len(r.Rope.Runs) > 0 || r.Window != 0 {
			return fmt.Errorf("jlm: the run of %d blocks at %d chains %d block(s), each a program of its own, "+
				"and states a repeated block beside them", r.Blocks, r.First, len(r.Stated.Chain))
		}
		return nil
	}
	// A run of no blocks has no block to state: a model whose front carries
	// a clip or a denoiser and no picture still writes the picture's run,
	// empty, in its place.
	if r.Use != UseReads || r.Blocks == 0 {
		return nil
	}
	switch {
	case r.NHead == 0 || r.NKVHead == 0 || r.HeadDim == 0 || r.NHead%r.NKVHead != 0:
		return fmt.Errorf("jlm: the run of %d blocks at %d states %d heads over %d kv heads of %d",
			r.Blocks, r.First, r.NHead, r.NKVHead, r.HeadDim)
	case r.Norm != NormLayer && r.Norm != NormRMS:
		return fmt.Errorf("jlm: the run of %d blocks at %d normalizes by kind %d", r.Blocks, r.First, r.Norm)
	case r.Eps <= 0:
		return fmt.Errorf("jlm: the run of %d blocks at %d has an epsilon of %v", r.Blocks, r.First, r.Eps)
	}
	if err := r.Act.Valid(); err != nil {
		return fmt.Errorf("jlm: the run of %d blocks at %d: its activation: %w", r.Blocks, r.First, err)
	}
	if rp := r.Rope; len(rp.Runs) > 0 {
		pairs := int32(0)
		for _, run := range rp.Runs {
			if run.Pairs <= 0 || run.Axis < 0 || run.Axis > 1 || run.Freq < 0 {
				return fmt.Errorf("jlm: the run of %d blocks at %d states a rotary run %+v", r.Blocks, r.First, run)
			}
			pairs += run.Pairs
		}
		if rp.Base <= 0 || rp.Dim <= 0 || 2*pairs > int32(r.HeadDim) {
			return fmt.Errorf("jlm: the run of %d blocks at %d turns %d pairs of a %d-wide head at base %v over %d",
				r.Blocks, r.First, pairs, r.HeadDim, rp.Base, rp.Dim)
		}
	}
	if r.Window < 0 || len(r.Full) > 0 && r.Window == 0 {
		return fmt.Errorf("jlm: the run of %d blocks at %d attends windows of %d with %d whole-input blocks",
			r.Blocks, r.First, r.Window, len(r.Full))
	}
	for _, i := range r.Full {
		if i < 0 {
			return fmt.Errorf("jlm: the run of %d blocks at %d names whole-input block %d", r.Blocks, r.First, i)
		}
	}
	return nil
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
	Owner  Owner
	First  uint32
	Blocks uint32
	// NEmbd and NFFN are its blocks' widths, and Out the width of the rows
	// its last graph writes into the prompt.
	NEmbd, NFFN, Out uint32
	// What its blocks DO, stated here rather than in a record of their own: a
	// run's blocks are blocks, and the facts one is built from are the facts
	// the trunk's are built from. They sat in a StatedBlock hanging off the
	// statement, which is why the loader carried a RunConfig whose whole job
	// was copying them into the record every other block is read through.
	//
	// A run whose statement CHAINS its blocks states each as a program of its
	// own and repeats none, so it leaves all of these zero (blocksValid).
	NHead, NKVHead, HeadDim uint32
	Norm                    NormKind
	Eps                     float32
	// AttnScale is the score scale, 0 for 1/sqrt(HeadDim).
	AttnScale float32
	// Act is the MLP's activation over its gate and up where gated, its up
	// alone where not.
	Act Expr
	// Rope turns q and k by the rows' places on the run's grid; none where it
	// has no runs.
	Rope StatedRope
	// Window, where set, is the side in rows of the square windows the rows
	// are ordered in -- the grid's windows in raster order, those at its right
	// and lower edges cut to it, each window's merge windows in raster order
	// -- and a block attends within its row's; Full the blocks, counted from
	// the run's first, that attend the whole input.
	Window int32
	Full   []int32
	// VNorm says v takes an RMS norm over each head with no weight (Gemma
	// 4's); q's and k's norms are the block's tensors where it holds them.
	VNorm bool
	// Stated are its graphs, nil where the container holds its blocks and
	// states nothing that runs them.
	Stated *Statement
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
	if c := f.cfg; c == nil {
		return nil
	}
	// A run carries the statement it runs, and every container this build
	// opens states its runs: nothing here tells one kind of input from
	// another, and there is no second place the runs could come from.
	return append([]BlockRun(nil), f.cfg.Runs...)
}

// ModelRuns is the runs a token goes through, derived from the config's own
// counts: the trunk is its layers, and a head's or a prediction's blocks are
// what its graph statement says follow them. It is the one derivation of
// them, so a conversion and a container written before the runs were stated
// cannot disagree.
func ModelRuns(c *Config) []BlockRun {
	if c == nil {
		return nil
	}
	out := []BlockRun{{Use: UseTrunk, Owner: OwnerTokens, First: 0, Blocks: c.NLayer,
		NEmbd: c.NEmbd, NFFN: c.NFFN}}
	if n := c.HeadBlocks(); n != 0 {
		out = append(out, BlockRun{Use: UseHead, Owner: OwnerTokens, First: c.NLayer, Blocks: n,
			NEmbd: c.NEmbd, NFFN: c.NFFN})
	}
	if n := c.PredictionBlocks(); n != 0 {
		out = append(out, BlockRun{Use: UsePredict, Owner: OwnerTokens, First: c.NLayer, Blocks: n,
			NEmbd: c.NEmbd, NFFN: c.NFFN})
	}
	return out
}

// encodeBlockRuns writes the runs. A run carries its own statement: there is
// no section beside the runs for one to ride in, and nothing older is read.
func encodeBlockRuns(w *wbuf, rs []BlockRun) {
	w.u32(uint32(len(rs)))
	for i := range rs {
		r := &rs[i]
		w.u8(uint8(r.Use))
		w.u8(uint8(r.Owner))
		w.u32(r.First)
		w.u32(r.Blocks)
		w.u32(r.NEmbd)
		w.u32(r.NFFN)
		w.u32(r.Out)
		w.u32(r.NHead)
		w.u32(r.NKVHead)
		w.u32(r.HeadDim)
		w.u8(uint8(r.Norm))
		w.f32(r.Eps)
		w.f32(r.AttnScale)
		encodeExpr(w, &r.Act)
		w.f32(r.Rope.Base)
		w.i32(r.Rope.Dim)
		w.bool(r.Rope.Neox)
		w.i32(r.Rope.Origin)
		w.u32(uint32(len(r.Rope.Runs)))
		for _, rr := range r.Rope.Runs {
			w.i32(rr.Pairs)
			w.i32(rr.Axis)
			w.i32(rr.Freq)
		}
		w.i32(r.Window)
		w.u32(uint32(len(r.Full)))
		for _, i := range r.Full {
			w.i32(i)
		}
		w.bool(r.VNorm)
		// The statement a run runs, carried by the run: a reader takes it
		// whole and never asks what kind of input it is for.
		w.bool(r.Stated != nil)
		if r.Stated != nil {
			encodeTowerWhole(w, r.Stated)
		}
		if r.Graphs == nil {
			w.u8(0)
			continue
		}
		w.u8(1)
		encodeBlockGraphs(w, r.Graphs)
	}
}

func decodeBlockRuns(r *rbuf) []BlockRun {
	// A run is a use, its inventory, four widths, the facts its blocks are
	// built from, and a byte each for whether it carries a statement and
	// whether it declares graphs. What it READS is not among them: the
	// statement says it (BlockRun.Decodes).
	var out []BlockRun
	stride := 1 + 1 + 4*5 + 4*3 + 1 + 4 + 4 + 1 + 4 + 1 + 4 + 4 + 4 + 4 + 1 + 1
	for range r.count(stride) {
		b := BlockRun{Use: BlockUse(r.u8()), Owner: Owner(r.u8()),
			First: r.u32(), Blocks: r.u32(), NEmbd: r.u32(), NFFN: r.u32(), Out: r.u32()}
		b.NHead, b.NKVHead, b.HeadDim = r.u32(), r.u32(), r.u32()
		b.Norm = NormKind(r.u8())
		b.Eps, b.AttnScale = r.f32(), r.f32()
		decodeExpr(r, &b.Act)
		b.Rope.Base, b.Rope.Dim, b.Rope.Neox, b.Rope.Origin = r.f32(), r.i32(), r.bool(), r.i32()
		for range r.count(12) {
			b.Rope.Runs = append(b.Rope.Runs, StatedRopeRun{Pairs: r.i32(), Axis: r.i32(), Freq: r.i32()})
		}
		b.Window = r.i32()
		for range r.count(4) {
			b.Full = append(b.Full, r.i32())
		}
		b.VNorm = r.bool()
		if r.bool() {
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
//
// With no record to derive the prompt's runs from -- a container read back
// from version 36 on, which holds none -- the runs the caller already has ARE
// the statement, and only the token blocks' own runs are taken afresh.
func RunsRestated(c *Config, prev []BlockRun) []BlockRun {
	// The old record must not be the input to its own replacement: HeadBlocks
	// and PredictionBlocks read c.Runs and treat a record that states no run
	// of a use as stating none, so a frozen record keeps its own omission.
	// Cleared, they derive the counts from the blocks themselves.
	c.Runs = nil
	out := ModelRuns(c)
	// The runs the prompt's inputs go through are the caller's statement and
	// are taken whole: there is no second place they could be derived from.
	for j := range prev {
		if prev[j].Use == UseReads {
			out = append(out, prev[j])
		}
	}
	CarryRunGraphs(out, prev)
	return out
}

// CarryRunGraphs copies each of prev's block graphs onto the run of out it was
// stated for: the Nth run of a USE in prev onto the Nth run of that use in
// out.
//
// It keys on the use ALONE, never on what a run decodes. What a run reads is
// derived from its statement, and a conversion attaches that statement AFTER
// it has stated the run's graphs -- so the same run answers ReadsNothing on
// one stage and ReadsPixels on the next, the keys miss, and every program
// carried by that run is silently dropped. That is how seven families lost
// the entry their video's frames are read by: the container was written
// without it and the engine refused the container at Open, naming a graph
// the converter had in fact built.
//
// Nor is First an identity: the counts are taken afresh here, so a run's
// place may legitimately move between prev and out, which is the whole reason
// these are carried rather than re-derived. What does not move is the ORDER
// runs of a use are stated in.
func CarryRunGraphs(out, prev []BlockRun) {
	seen := map[BlockUse]int{}
	at := map[BlockUse][]int{}
	for i := range out {
		at[out[i].Use] = append(at[out[i].Use], i)
	}
	for j := range prev {
		u := prev[j].Use
		n := seen[u]
		seen[u]++
		if prev[j].Graphs == nil || n >= len(at[u]) {
			continue
		}
		out[at[u][n]].Graphs = prev[j].Graphs
	}
}

// WithRunGraphs is rs with the graphs g MERGED into the run that reads r: its
// blocks' graphs take their place in that run's one table, beside whatever
// programs the run already states there -- its entry, its head, its readout,
// its taps. A run states the graphs of the blocks it covers; the rest are
// left as they were.
//
// It merges rather than replaces because a conversion states a run's programs
// in two passes: the entry and the head are stated when the family's
// statement is read, and the blocks' graphs when the blocks are. Replacing
// threw the first pass away, which is why those programs lived on the
// statement as strings of their own and a run carried two graph tables.
func WithRunGraphs(rs []BlockRun, r Reads, g *BlockGraphs) []BlockRun {
	for i := range rs {
		if rs[i].Use != UseReads || rs[i].Decodes() != r {
			continue
		}
		if rs[i].Graphs == nil || g == nil {
			rs[i].Graphs = g
			continue
		}
		rs[i].Graphs.mergeBlocks(g)
	}
	return rs
}
