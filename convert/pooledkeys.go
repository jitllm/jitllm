package convert

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// stateStoredPooled restates a container whose selection an older writer
// stated RankPooledAtStep, every selecting block's graph pooling its keys
// from the history at each step: in each graph the pooled keys become a
// history of their own (graph.Builder.PoolKeys) that the selection ranks
// by, the graph the library's statement now makes, and the selection is
// RankPooled. Everything it needs is in the old selection's op: the keys'
// place in the history row, the norm's scale and epsilon, the rotary.
func stateStoredPooled(f *jlm.File, jc *jlm.Config) (bool, error) {
	if jc.Selection == nil || jc.Selection.Rank != jlm.RankPooledAtStep {
		return false, nil
	}
	s := &jlm.Source{Config: jc, Vision: f.Vision()}
	for i := range f.Entries() {
		e := &f.Entries()[i]
		s.Tensors = append(s.Tensors, jlm.Tensor{Role: e.Role, Block: e.Block, Index: e.Index, Owner: e.Owner, Type: e.Type, NDim: e.NDim,
			Dims: e.Dims, Name: e.Name, RowTable: f.RowTable(e)})
	}
	graphs := slices.Clone(jc.Blocks.Graphs)
	for i, stored := range jc.Blocks.Graphs {
		li := slices.Index(jc.Blocks.Of, uint16(i))
		if li < 0 {
			continue
		}
		g, err := graph.DecodeUnverified([]byte(stored), li)
		if err != nil {
			return false, err
		}
		if err := restatePooled(g); err != nil {
			return false, fmt.Errorf("convert: block %d's pooled selection: %w", li, err)
		}
		if err := graph.Verify(g, blockFactsOf(jc, s, li, jlm.OwnerTokens, tensorNames{}).facts); err != nil {
			return false, fmt.Errorf("convert: block %d's pooled selection restated: %w", li, err)
		}
		b, err := graph.Encode(g)
		if err != nil {
			return false, err
		}
		graphs[i] = string(b)
	}
	sel := *jc.Selection
	sel.Rank, sel.PoolNorm, sel.Eps = jlm.RankPooled, 0, 0
	jc.Selection, jc.Blocks.Graphs = &sel, graphs
	return true, nil
}

// restatePooled puts, before each selection of g that pools its keys at
// each step (one history read, its norm's scale its weight), the ops that
// append them as an entry of a history of the block's own, and has the
// selection rank by that history's entries.
func restatePooled(g *graph.Graph) error {
	for i := 0; i < len(g.Ops); i++ {
		o := g.Ops[i]
		if o.Kind != graph.OpSelect || !o.Attr.Pooled || len(o.Reads) != 1 {
			continue
		}
		if len(o.Weight) != 1 {
			return fmt.Errorf("a selection pooling its keys normed by %d scales", len(o.Weight))
		}
		var at uint8
		for _, p := range g.Ops {
			for _, r := range append(slices.Clone(p.Reads), p.Writes...) {
				if r.State == graph.StateKV && r.From == 0 {
					at = max(at, r.Hist+1)
				}
			}
		}
		a := o.Attr
		n := len(g.Ops)
		keys := (&graph.Builder{G: g}).PoolKeys(o.Reads[0], at, 0, graph.Attrs{Span: a.Span, Width: a.Width, Offset: a.Offset,
			HeadDim: a.HeadDim, Eps: a.Eps, NRot: a.NRot, Base: a.Base, Layout: a.Layout, Freqs: a.Freqs, Mscale: a.Mscale}, o.Weight[0].Role)
		added := slices.Clone(g.Ops[n:])
		g.Ops = slices.Insert(g.Ops[:n], i, added...)
		if r := &g.Routed; *r != (graph.Region{}) && r.Lo >= i {
			r.Lo, r.Hi = r.Lo+len(added), r.Hi+len(added)
		}
		i += len(added)
		sel := &g.Ops[i]
		sel.Reads, sel.Weight = []graph.StateRef{o.Reads[0], keys}, nil
		sel.Attr.Eps, sel.Attr.NRot, sel.Attr.Base, sel.Attr.Layout, sel.Attr.Freqs, sel.Attr.Mscale = 0, 0, 0, 0, false, 0
	}
	return nil
}
