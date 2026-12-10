package composer

import (
	"fmt"
	"math"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// selectPooled is a pooled selection's block scores (graph.Attrs.Pooled):
// each row's query heads dotted with the pooled keys its history of an
// entry each block holds (o.Reads[1], an entry HeadDim wide, block j's the
// one its last position closes), each group's sum of its heads' scores
// through fn, a score a block. Only the complete blocks rank, and each has
// its entry: the scores run over the blocks the row's history holds, an
// incomplete block's read where the row holds a page and never counted.
//
// Over a history read in passes a pass scores the entries its positions
// close, from its first position's block, and the sweep folds them into
// the whole history's scores (sel.in -> sel.out), each entry scored by the
// one pass that closes it.
func selectPooled(o graph.Op, c *Context, fn Op, s *selection) ([]Prim, Operand, error) {
	a := o.Attr
	r := o.Reads[1]
	h, err := c.slotOf(r)
	if err != nil {
		return nil, Operand{}, err
	}
	l, err := c.layoutOf(h)
	if err != nil {
		return nil, Operand{}, err
	}
	if l.Period != a.Span || !l.ValuesInKeys {
		return nil, Operand{}, fmt.Errorf("a pooled selection of blocks of %d over keys kept one each %d positions", a.Span, l.Period)
	}
	if err := l.Keys.check(a.HeadDim); err != nil {
		return nil, Operand{}, err
	}
	keys := l.Keys.operand(pastOf(TableKeys.of(h), r.Hist > 0))
	if r.From > 0 {
		if c.Graph.Block < 0 {
			return nil, Operand{}, fmt.Errorf("a selection over block %d's keys outside a block", r.From-1)
		}
		keys.Of = c.blockPart(r.From - 1)
	}
	U, F := ir.U32, ir.F32
	R, H, D, G, B := c.Step.Rows, a.NHead, a.HeadDim, a.NKVHead, a.Span
	J := H / G
	passes := c.History.Passes
	he := history{a: a, pageSize: c.Step.Page, period: B, passes: passes}
	pages, slots := TablePages.of(h), l.slots(c.Step.Page)
	n, facts := s.NB, Facts{Range: s.hs.blocks(2, B)}
	if passes {
		n, facts = c.Step.Keys/B+1, Facts{}
	}
	iq := c.value(o.In[0])
	heads, scores := s.heads(o, c, fn, n, facts, passes, func(j0, jc int, dots Operand) Prim {
		var dx exprs
		hh, j, d := headOf(&dx, dx.coord(1), J, j0, jc), dx.coord(2), dx.coord(3)
		if passes {
			j = dx.op(OpAdd, U, he.start(&dx), j)
		}
		pid, off := he.page(&dx, j)
		dx.op(OpMul, F, dx.at(0, []int{R, H, D}, dx.coord(0), hh, d), c.poolReadIn(&dx, 3, l.Keys, slots, D, pid, off, d))
		f := facts
		f.Extents = s.ext()
		return Prim{Kind: PrimContract, Shape: []int{R, G * jc, n, D}, In: []Operand{iq, TableRows.op(), pages, keys}, Out: dots,
			Expr: dx.e, Facts: f, Sweep: passes}
	})
	if !passes {
		return heads, scores, nil
	}
	// The pass's scores folded into the whole history's: an entry the
	// pass closes takes its score, every other the running one's (carriedOver).
	var x exprs
	rr, g, b := x.coord(0), x.coord(1), x.coord(2)
	start, end := s.hs.start(&x), s.hs.end(&x)
	first := x.op(OpDiv, U, start, x.u(uint32(B)))
	lb := x.op(OpSub, U, b, first)
	closed := x.op(OpLess, ir.Pred, lb, x.op(OpSub, U, x.op(OpDiv, U, end, x.u(uint32(B))), first))
	v := x.at(0, []int{R, G, n}, rr, g, x.op(OpMin, U, lb, x.u(uint32(n-1))))
	x.op(OpMax, F, carriedOver(&x, x.at(3, []int{R, G, s.NB}, rr, g, b), b, start, end, B), x.sel(F, closed, v, x.f(math.Float32frombits(0xff7fffff))))
	fold := Prim{Kind: PrimMap, Shape: []int{R, G, s.NB}, In: s.tables(scores, TableSelIn.op()), Out: TableSelOut.op(), Expr: x.e,
		Facts: Facts{Extents: s.ext()}, Sweep: true}
	return append(heads, fold), TableSelOut.op(), nil
}
