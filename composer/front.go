package composer

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// PartKind is what a part of the model is.
type PartKind uint8

const (
	PartBlock PartKind = iota
	PartHead
	PartTable
	// PartSample is the step's sampling of the head's logits.
	PartSample
	// PartEmbed is the step's input rows, each row's token's embedding.
	PartEmbed
	// PartSeam is a model-wide graph between two blocks: its residual in
	// and out, its weights the model's at the index its graph's Block names
	// (-1 for any) -- a decision head's prologue, an input's deepstack tap.
	// An output past the residual is a row the head reads.
	PartSeam
)

// Part is one placeable part of the model and its graph.
type Part struct {
	Kind  PartKind
	Block int
	Graph *graph.Graph
	// Feeds are the inputs past the first that an earlier part writes: a
	// block's per-layer input, the embedding's. The first is the part
	// before's first output.
	Feeds []Feed
}

// Index is the index a part's model-wide weights are found at: a seam's
// its graph's Block, -1 (any) for every other.
func (p Part) Index() int32 {
	if p.Kind == PartSeam && p.Graph.Block >= 0 {
		return int32(p.Graph.Block)
	}
	return -1
}

// Feed is a part's input In that part From writes as its output Out.
type Feed struct {
	In, From, Out int
}

func (p Part) String() string {
	switch p.Kind {
	case PartHead:
		return "head"
	case PartTable:
		return "table"
	case PartSample:
		return "sample"
	case PartEmbed:
		return "embed"
	case PartSeam:
		return fmt.Sprintf("seam before block %d", p.Block)
	}
	return fmt.Sprintf("block %d", p.Block)
}

// Model is what the composer reads of a model: its configuration, its
// tensors' index entries, never their bytes, and its graphs as the engine
// builds them from the container -- each block's (nil for a block it has
// none of), the head's and the input rows'.
type Model interface {
	Config() *jlm.Config
	Find(role jlm.Role, block, index int32) (*jlm.Entry, bool)
	Entries() []jlm.Entry
	BlockGraph(li int) *graph.Graph
	// Blocks is how many block parts the model runs, the config's layers
	// and any blocks its head states after them (a decision head's).
	Blocks() int
	// SeamGraph is a model-wide graph the residual runs through before
	// block li (li == Blocks: before the head), nil for none.
	SeamGraph(li int) *graph.Graph
	HeadGraph() *graph.Graph
	EmbedGraph() *graph.Graph
	// Rotaries is every rotary the blocks turn by, the model's own first;
	// each is a table of the step.
	Rotaries() []graph.Rotary
}

// TableGraph is the step's table of rotary r, the model's i-th: its
// PartTable part's graph.
func TableGraph(r graph.Rotary, i int) *graph.Graph {
	rt := graph.RopeTable{NRot: r.NRot, Index: i, Grid: r.Grid, Merge: r.Merge, Window: r.Window, Lead: r.Lead, Origin: r.Origin, Axes: r.Axes}
	return rt.Build()
}

// Front is the model's graph: the step's rotary tables, its input rows, every
// block's graph as the model states it, the head, then the sampling of its
// logits. A model-wide tensor no graph binds, the front end refuses.
func Front(f Model) ([]Part, error) {
	c := f.Config()
	em, h := f.EmbedGraph(), f.HeadGraph()
	if em == nil || h == nil {
		return nil, fmt.Errorf("jit: the model states no head or input rows")
	}
	rots := f.Rotaries()
	if len(rots) == 0 {
		rots = []graph.Rotary{{NRot: int(c.NRot)}}
	}
	var parts []Part
	at := func() int { return len(parts) }
	for i, r := range rots {
		// A model that turns nothing (absolute positions) has no table to fill.
		if r.NRot == 0 {
			continue
		}
		parts = append(parts, Part{Kind: PartTable, Block: -1, Graph: TableGraph(r, i)})
	}
	var taps []int
	seam := func(li int) {
		s := f.SeamGraph(li)
		if s == nil {
			return
		}
		if len(s.Out) > 1 {
			taps = append(taps, at())
		}
		parts = append(parts, Part{Kind: PartSeam, Block: li, Graph: s})
	}
	embed := at()
	parts = append(parts, Part{Kind: PartEmbed, Block: -1, Graph: em})
	for li := 0; li < f.Blocks(); li++ {
		g := f.BlockGraph(li)
		if g == nil {
			return nil, fmt.Errorf("jit: block %d has no graph", li)
		}
		// A second input is the row's per-layer inputs, the embedding's
		// output after its row, of which the block reads its own.
		var feeds []Feed
		if len(g.In) > 1 {
			if len(g.In) != 2 || len(em.Out) != 2 || em.Values[em.Out[1]].Width != g.Values[g.In[1]].Width {
				return nil, fmt.Errorf("jit: block %d reads %d inputs the input rows do not write", li, len(g.In))
			}
			feeds = []Feed{{In: 1, From: embed, Out: 1}}
		}
		seam(li)
		parts = append(parts, Part{Kind: PartBlock, Block: li, Graph: g, Feeds: feeds})
	}
	seam(f.Blocks())
	// The head's inputs past the first are the seams' rows, in order.
	if len(h.In) != 1+len(taps) {
		return nil, fmt.Errorf("jit: the head reads %d inputs and %d seams give rows", len(h.In), len(taps))
	}
	var hf []Feed
	for i, from := range taps {
		hf = append(hf, Feed{In: 1 + i, From: from, Out: 1})
	}
	parts = append(parts, Part{Kind: PartHead, Block: -1, Graph: h, Feeds: hf})
	// A head that does not write the vocabulary's logits (an encoder's
	// embedding, a projector's rows) has nothing to sample: its rows are what
	// the part after it reads.
	if len(h.Out) == 0 || h.Values[h.Out[0]].Width != int(c.NVocab) {
		return parts, nil
	}
	sm := graph.Sample{NVocab: int(c.NVocab)}
	return append(parts, Part{Kind: PartSample, Block: -1, Graph: sm.Build()}), nil
}

// formats is each of a part's weights' storage format.
func formats(f Model, p Part) map[jlm.Role]jlm.Type {
	out := map[jlm.Role]jlm.Type{}
	block, index := int32(p.Block), p.Index()
	if p.Kind != PartBlock {
		block = jlm.DenseBlock
	}
	for _, o := range p.Graph.Ops {
		for _, w := range o.Weight {
			if e, ok := f.Find(w.Role, block, index); ok {
				out[w.Role] = e.Type
			}
		}
	}
	return out
}
