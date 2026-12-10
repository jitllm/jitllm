package composer

import (
	"fmt"
	"math"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// selectDots is the most bytes a selection's dots hold at once: past it
// each group's heads are dotted a chunk at a time, each chunk's sums added
// to the chunks' before it. A choice of this code: a prompt's selection of
// 64 heads over a model's whole context then fits a 16 GB card's scratch.
const selectDots = 1 << 28

// selectIndexBits is the widest block index a selection's tie order counts.
// Its threshold over indices runs a round each four bits of it, so the
// rounds a selection runs do not follow the blocks it is formed for.
const selectIndexBits = 24

// selectBounds is a selection's block bounds on a row: its first and end
// positions, its own block, and the first of the blocks forced in.
type selectBounds struct{ first, end, own, lo int }

// selection is what a selection's primitives share: its geometry over R
// rows (G groups, NB blocks of the whole history, C positions a row
// reads), the history its rows read over a page table of npages pages, its
// inputs' layout (an operand, the rows' descriptors, the page table, then
// the rest) and the scores it ranks, a group's score a block, read by key.
type selection struct {
	a           graph.Attrs
	R, G, NB, C int
	hs          history
	pages       Operand
	npages      int
	name        string
	ranked      Operand
	key         func(s *selection, x *exprs, j int, bd selectBounds, b int) int
}

func (s *selection) tables(ops ...Operand) []Operand {
	return append([]Operand{ops[0], TableRows.op(), s.pages}, ops[1:]...)
}

func (s *selection) ext() map[int]int { return map[int]int{1: s.R * rowWords, 2: s.npages} }

func (s *selection) scratch(name string, t ir.Type) Operand {
	return Operand{Kind: OperandScratch, Name: s.name + "." + name, Elem: t}
}

// bounds is the row's block bounds: its first and end positions, its own
// block, the first of the blocks forced in.
func (s *selection) bounds(x *exprs) selectBounds {
	U, B := ir.U32, s.a.Span
	first, end := s.hs.start(x), s.hs.end(x)
	own := x.op(OpDiv, U, x.op(OpSub, U, x.op(OpMax, U, end, x.u(1)), x.u(1)), x.u(uint32(B)))
	forced := x.op(OpMin, U, x.u(uint32(s.a.Local)), x.op(OpAdd, U, own, x.u(1)))
	return selectBounds{first, end, own, x.op(OpSub, U, x.op(OpAdd, U, own, x.u(1)), forced)}
}

// held is whether block b holds an attended position.
func (s *selection) held(x *exprs, bd selectBounds, b int) int {
	U, B := ir.U32, uint32(s.a.Span)
	lo, hi := x.op(OpMul, U, b, x.u(B)), x.op(OpMul, U, x.op(OpAdd, U, b, x.u(1)), x.u(B))
	return x.sel(U, x.op(OpLess, ir.Pred, lo, bd.end), x.sel(U, x.op(OpLess, ir.Pred, bd.first, hi), x.u(1), x.u(0)), x.u(0))
}

// complete is whether block b's positions are all written.
func (s *selection) complete(x *exprs, bd selectBounds, b int) int {
	U, B := ir.U32, uint32(s.a.Span)
	last := x.op(OpAdd, U, x.op(OpMul, U, b, x.u(B)), x.u(B-1))
	return x.sel(U, x.op(OpLess, ir.Pred, last, bd.end), x.u(1), x.u(0))
}

// forced is whether block b is kept whatever it scores: the Local blocks
// ending at the row's own, or pooled a held block not complete.
func (s *selection) forced(x *exprs, bd selectBounds, b int) int {
	U := ir.U32
	if s.a.Pooled {
		return x.op(OpAnd, U, s.held(x, bd, b), x.op(OpXor, U, s.complete(x, bd, b), x.u(1)))
	}
	return x.sel(U, x.op(OpLess, ir.Pred, b, bd.lo), x.u(0), x.sel(U, x.op(OpLess, ir.Pred, bd.own, b), x.u(0), x.u(1)))
}

// candidate is whether block b competes: a held block not forced in, or
// pooled a complete one.
func (s *selection) candidate(x *exprs, bd selectBounds, b int) int {
	U := ir.U32
	if s.a.Pooled {
		return s.complete(x, bd, b)
	}
	return x.op(OpAnd, U, s.held(x, bd, b), x.op(OpXor, U, s.forced(x, bd, b), x.u(1)))
}

// quota is how many candidates the row keeps: TopK, less the forced where
// they count against it.
func (s *selection) quota(x *exprs, bd selectBounds) int {
	U, K := ir.U32, x.u(uint32(s.a.TopK))
	if s.a.Pooled {
		return K
	}
	nf := x.op(OpSub, U, x.op(OpAdd, U, bd.own, x.u(1)), bd.lo)
	return x.sel(U, x.op(OpLess, ir.Pred, nf, K), x.op(OpSub, U, K, nf), x.u(0))
}

// blockKey reads a score a block (s.ranked's [R, G, NB]).
func blockKey(s *selection, x *exprs, j int, _ selectBounds, b int) int {
	return x.at(j, []int{s.R, s.G, s.NB}, x.coord(0), x.coord(1), x.op(OpMin, ir.U32, b, x.u(uint32(s.NB-1))))
}

// positionKey reads a score a position (s.ranked's [R, G, C], a block
// each), held from the row's first.
func positionKey(s *selection, x *exprs, j int, bd selectBounds, b int) int {
	U := ir.U32
	rel := x.op(OpMin, U, x.op(OpSub, U, x.op(OpMax, U, b, bd.first), bd.first), x.u(uint32(s.C-1)))
	return x.at(j, []int{s.R, s.G, s.C}, x.coord(0), x.coord(1), rel)
}

// decomposeSelect is OpSelect over the paged history: each query head's dot
// with every attended position's key (its HeadDim elements at Offset of the
// pool row), each group's sum of its heads' scores through Fn and the
// weights, each block's best, the blocks each group keeps by a threshold
// over the candidates' scores (threshold), the Local ones ending at the
// row's own kept apart, then the keep mask an OpAttend reads, one a row,
// group and attended position, and how many positions each group keeps.
// Pooled, a block's score is its pooled key's instead (selectPooled), only
// the complete blocks rank and the row's incomplete one is kept beside
// them. Every primitive runs over the blocks or positions the row's history
// holds (a range of them), not over those the form could hold.
func decomposeSelect(o graph.Op, c *Context) ([]Prim, error) {
	undo, err := c.onHistory(o)
	if err != nil {
		return nil, err
	}
	defer undo()
	a := o.Attr
	if len(o.In) < 1 || len(o.In) > 2 || len(o.Out) != 1 || len(o.Reads) != 1 && !(a.Pooled && len(o.Reads) == 2) ||
		a.Window != 0 || a.Bidir || a.NHead <= 0 || a.NKVHead <= 0 || a.NHead%a.NKVHead != 0 || a.Span <= 0 || a.TopK <= 0 ||
		a.Local < 0 || a.HeadDim <= 0 || a.Offset < 0 || a.Offset+a.HeadDim > a.Width || c.Step.Page <= 0 || c.Step.Keys <= 0 ||
		len(o.Weight) != 0 || a.Pooled && (a.Local != 0 || len(o.Reads) != 2 || a.Firsts) {
		return nil, fmt.Errorf("a selection of %d heads in %d groups, keys of %d at %d of %d, blocks of %d, window %d",
			a.NHead, a.NKVHead, a.HeadDim, a.Offset, a.Width, a.Span, a.Window)
	}
	var fn Op
	switch a.Fn {
	case 0:
	case graph.MapMax:
		fn = OpMax
	case graph.MapMin:
		fn = OpMin
	default:
		return nil, fmt.Errorf("a selection's score through %v", a.Fn)
	}
	pool := c.History.Keys
	keys := pool.operand(c.tab(TableKeys))
	if err := pool.check(a.Width); err != nil {
		return nil, err
	}
	if f := o.Reads[0].From; f > 0 {
		n := f - 1
		if c.Graph.Block < 0 {
			return nil, fmt.Errorf("a selection over block %d's history outside a block", n)
		}
		keys.Of = c.blockPart(n)
	}
	U, F := ir.U32, ir.F32
	period, positions := c.selPositions()
	C, err := c.selWhole()
	if err != nil {
		return nil, err
	}
	R, G, B := c.Step.Rows, a.NKVHead, a.Span
	NB := (C + B - 1) / B
	if NB > 1<<selectIndexBits {
		return nil, fmt.Errorf("a selection over %d blocks, past the %d its tie order counts", NB, 1<<selectIndexBits)
	}
	s := &selection{a: a, R: R, G: G, NB: NB, C: positions, name: c.value(o.Out[0]).Name, key: blockKey,
		hs: history{a: a, pageSize: c.Step.Page, period: period, passes: c.History.Passes}, pages: c.tab(TablePages), npages: c.pages()}

	var scoring []Prim
	switch {
	case a.Pooled:
		if scoring, s.ranked, err = selectPooled(o, c, fn, s); err != nil {
			return nil, err
		}
	case c.History.Passes:
		// A pass scores the blocks it holds, which the sweep folds into the
		// whole history's: the ranking reads the fold after the last.
		var scores Operand
		scoring, scores = s.scores(o, c, fn, pool, keys)
		p, best, nbp := s.best(c, scores)
		scoring = append(scoring, p, foldSelection(c, a, best, nbp, NB, s.hs, s.tables, Facts{Extents: s.ext()}))
		s.ranked = TableSelOut.op()
	case B == 1:
		// A block a position: its score ranks as it is.
		scoring, s.ranked = s.scores(o, c, fn, pool, keys)
		s.key = positionKey
	default:
		var scores Operand
		scoring, scores = s.scores(o, c, fn, pool, keys)
		p, best, _ := s.best(c, scores)
		scoring, s.ranked = append(scoring, p), best
	}

	keeping, keys, t, above, m := s.threshold()
	rg := []int{R, G}

	// The tie's bound: the candidates at the threshold kept below it, none
	// where the quota has no room past those above.
	var lx exprs
	lbd := s.bounds(&lx)
	lr, lg := lx.coord(0), lx.coord(1)
	room := lx.op(OpLess, ir.Pred, lx.at(0, rg, lr, lg), s.quota(&lx, lbd))
	lx.sel(U, room, lx.op(OpAdd, U, lx.at(3, rg, lr, lg), lx.u(1)), lx.u(0))
	lim := s.scratch("lim", U)

	// Each block kept or not: a held block forced in, or a candidate above
	// the threshold, or at it below the tie's bound (keys, t and lim the
	// map's inputs 0, 3 and 4).
	verdict := func(x *exprs, b int) int {
		bd := s.bounds(x)
		r, g := x.coord(0), x.coord(1)
		one := func(p int) int { return x.sel(U, p, x.u(1), x.u(0)) }
		k := x.at(0, []int{R, G, NB}, r, g, b)
		tv := x.at(3, rg, r, g)
		over := one(x.op(OpLess, ir.Pred, tv, k))
		at := x.op(OpXor, U, x.op(OpOr, U, over, one(x.op(OpLess, ir.Pred, k, tv))), x.u(1))
		at = x.op(OpAnd, U, at, one(x.op(OpLess, ir.Pred, x.u(0), k)))
		under := one(x.op(OpLess, ir.Pred, b, x.at(4, rg, r, g)))
		won := x.op(OpOr, U, over, x.op(OpAnd, U, at, under))
		return x.op(OpAnd, U, s.held(x, bd, b), x.op(OpOr, U, s.forced(x, bd, b), won))
	}

	// Each attended position kept where its block is: a block's verdict
	// formed once over the blocks (kept) where a block holds several
	// positions, a position's own where it holds one.
	var mx exprs
	mpos := mx.op(OpAdd, U, s.hs.start(&mx), mx.coord(2))
	b := mx.op(OpMin, U, mx.op(OpDiv, U, mpos, mx.u(uint32(B))), mx.u(uint32(NB-1)))
	live := mx.sel(U, mx.op(OpLess, ir.Pred, mpos, s.hs.end(&mx)), mx.u(1), mx.u(0))
	var keep []Prim
	mask, out := maskOf(c, o.Out[0]), c.value(o.Out[0])
	if B == 1 {
		mx.un(OpCvtF32, F, mx.op(OpAnd, U, live, verdict(&mx, b)))
		keep = append(keep, Prim{Kind: PrimMap, Shape: []int{R, G, C}, In: s.tables(keys, t, lim), Out: mask, Expr: mx.e,
			Facts: Facts{Range: s.hs.span(2), Extents: s.ext()}})
	} else {
		var kx exprs
		verdict(&kx, kx.coord(2))
		kept := s.scratch("kept", U)
		mx.un(OpCvtF32, F, mx.op(OpAnd, U, live, mx.at(0, []int{R, G, NB}, mx.coord(0), mx.coord(1), b)))
		keep = append(keep,
			Prim{Kind: PrimMap, Shape: []int{R, G, NB}, In: s.tables(keys, t, lim), Out: kept, Expr: kx.e, Type: U,
				Facts: Facts{Range: s.hs.blocks(2, B), Extents: s.ext()}},
			Prim{Kind: PrimMap, Shape: []int{R, G, C}, In: s.tables(kept), Out: mask, Expr: mx.e,
				Facts: Facts{Range: s.hs.span(2), Extents: s.ext()}})
	}

	var cx exprs
	cx.at(0, []int{R, G, C}, cx.coord(0), cx.coord(1), cx.coord(2))

	prims := append(append(scoring, keeping...), Prim{Kind: PrimMap, Shape: rg, In: s.tables(above, m), Out: lim, Expr: lx.e, Type: U,
		Facts: Facts{Extents: s.ext()}})
	return append(append(prims, keep...),
		Prim{Kind: PrimReduce, Shape: []int{R, G, C}, In: s.tables(mask), Out: out, Combine: OpAdd, Expr: cx.e,
			Facts: Facts{Range: s.hs.span(2), Extents: s.ext()}},
	), nil
}

// threshold is the threshold each row's groups keep their candidates by, as
// ranking every pair of them would keep them: each candidate's ordered score
// once (keys, 0 where a block does not compete), then in eight rounds of
// four bits the largest score the quota of candidates reach (t), how many
// are above it (above), and in rounds of four bits of a block's index the
// largest index below which fewer candidates at t lie than the quota leaves
// room for (m) -- those above t kept, and those at it up to m, the lower
// index first among equals. Each round counts the blocks the row holds (a
// range of them), so its work follows the live history.
func (s *selection) threshold() (prims []Prim, keys, t, above, m Operand) {
	U := ir.U32
	R, G, NB := s.R, s.G, s.NB
	rg := []int{R, G}
	one := func(x *exprs, p int) int { return x.sel(U, p, x.u(1), x.u(0)) }
	key := func(x *exprs, j, b int) int {
		return x.at(j, []int{R, G, NB}, x.coord(0), x.coord(1), x.op(OpMin, U, b, x.u(uint32(NB-1))))
	}

	keys = s.scratch("keys", U)
	var kx exprs
	kbd := s.bounds(&kx)
	kb := kx.coord(2)
	kk := kx.op(OpMax, U, kx.orderKey(s.key(s, &kx, 0, kbd, kb)), kx.u(1))
	kx.sel(U, kx.op(OpLess, ir.Pred, kx.u(0), s.candidate(&kx, kbd, kb)), kk, kx.u(0))
	prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, G, NB}, In: s.tables(s.ranked), Out: keys, Expr: kx.e, Type: U,
		Facts: Facts{Range: s.hs.blocks(2, s.a.Span), Extents: s.ext()}})

	// count is a round's counts of the keys term takes at fifteen bounds
	// above base (0 for the first round), extra the inputs term reads after
	// the page table.
	count := func(name string, base Operand, has bool, extra []Operand, term func(x *exprs, k, b, bound int) int, shift uint32) Prim {
		var x exprs
		r, g, d, b := x.coord(0), x.coord(1), x.coord(2), x.coord(3)
		in := s.tables(append([]Operand{keys}, extra...)...)
		bound := x.op(OpShl, U, x.op(OpAdd, U, d, x.u(1)), x.u(shift))
		if has {
			bound = x.op(OpAdd, U, x.at(len(in), rg, r, g), bound)
			in = append(in, base)
		}
		term(&x, key(&x, 0, b), b, bound)
		return Prim{Kind: PrimReduce, Shape: []int{R, G, 15, NB}, In: in, Out: s.scratch(name, U), Combine: OpAdd, Type: U, Expr: x.e,
			Facts: Facts{Range: s.hs.blocks(3, s.a.Span), Extents: s.ext()}}
	}
	// next is base raised by 1<<shift for each bound whose count reach
	// takes.
	next := func(name string, cnt, base Operand, has bool, extra []Operand, reach func(x *exprs, c int, bd selectBounds) int, shift uint32) Prim {
		var x exprs
		r, g, j := x.coord(0), x.coord(1), x.coord(2)
		bd := s.bounds(&x)
		in := s.tables(append([]Operand{cnt}, extra...)...)
		prev := x.u(0)
		if has {
			prev = x.at(len(in), rg, r, g)
			in = append(in, base)
		}
		jm := x.op(OpSub, U, x.op(OpMax, U, j, x.u(1)), x.u(1))
		up := x.sel(U, x.op(OpLess, ir.Pred, x.u(0), reach(&x, x.at(0, []int{R, G, 15}, r, g, jm), bd)), x.u(1<<shift), x.u(0))
		x.sel(U, x.op(OpLess, ir.Pred, j, x.u(1)), prev, up)
		return Prim{Kind: PrimReduce, Shape: []int{R, G, 16}, In: in, Out: s.scratch(name, U), Combine: OpAdd, Type: U, Expr: x.e,
			Facts: Facts{Extents: s.ext()}}
	}

	for round := range 8 {
		shift := uint32(28 - 4*round)
		c := count(fmt.Sprintf("tcnt%d", round), t, round > 0, nil, func(x *exprs, k, _, bound int) int {
			return x.op(OpXor, U, one(x, x.op(OpLess, ir.Pred, k, bound)), x.u(1))
		}, shift)
		n := next(fmt.Sprintf("t%d", round+1), c.Out, t, round > 0, nil, func(x *exprs, cnt int, bd selectBounds) int {
			return x.op(OpXor, U, one(x, x.op(OpLess, ir.Pred, cnt, s.quota(x, bd))), x.u(1))
		}, shift)
		prims = append(prims, c, n)
		t = n.Out
	}

	above = s.scratch("above", U)
	var ax exprs
	ak := key(&ax, 0, ax.coord(2))
	one(&ax, ax.op(OpLess, ir.Pred, ax.at(3, rg, ax.coord(0), ax.coord(1)), ak))
	prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, G, NB}, In: s.tables(keys, t), Out: above, Combine: OpAdd, Type: U,
		Expr: ax.e, Facts: Facts{Range: s.hs.blocks(2, s.a.Span), Extents: s.ext()}})

	for round := range selectIndexBits / 4 {
		shift := uint32(selectIndexBits - 4 - 4*round)
		c := count(fmt.Sprintf("mcnt%d", round), m, round > 0, []Operand{t}, func(x *exprs, k, b, bound int) int {
			tv := x.at(3, rg, x.coord(0), x.coord(1))
			ne := x.op(OpOr, U, one(x, x.op(OpLess, ir.Pred, k, tv)), one(x, x.op(OpLess, ir.Pred, tv, k)))
			at := x.op(OpAnd, U, x.op(OpXor, U, ne, x.u(1)), one(x, x.op(OpLess, ir.Pred, x.u(0), k)))
			return x.op(OpAnd, U, at, one(x, x.op(OpLess, ir.Pred, b, bound)))
		}, shift)
		n := next(fmt.Sprintf("m%d", round+1), c.Out, m, round > 0, []Operand{above}, func(x *exprs, cnt int, bd selectBounds) int {
			need := x.op(OpSub, U, s.quota(x, bd), x.at(3, rg, x.coord(0), x.coord(1)))
			return one(x, x.op(OpLess, ir.Pred, cnt, need))
		}, shift)
		prims = append(prims, c, n)
		m = n.Out
	}
	return prims, keys, t, above, m
}

// heads is each group's sum of its heads' dots through fn and the weights,
// over n of what each row reads (facts' range, on axis 2): the dots of a
// chunk of each group's heads at a time (dotsOf, a contraction over
// [R, G*jc, n, D] from head j0 of each group), so that no chunk's dots
// outgrow selectDots, each chunk's sums added to those before it.
func (s *selection) heads(o graph.Op, c *Context, fn Op, n int, facts Facts, sweep bool, dotsOf func(j0, jc int, dots Operand) Prim) ([]Prim, Operand) {
	a := o.Attr
	U, F := ir.U32, ir.F32
	R, H, G := c.Step.Rows, a.NHead, a.NKVHead
	J := H / G
	jc := J
	for jc > 1 && (J%jc != 0 || int64(R)*int64(G*jc)*int64(n)*4 > selectDots) {
		jc--
	}
	dots := Operand{Kind: OperandScratch, Name: s.name + ".dots", Elem: F, Temp: true}
	var prims []Prim
	var sums Operand
	for k, j0 := 0, 0; j0 < J; k, j0 = k+1, j0+jc {
		prims = append(prims, dotsOf(j0, jc, dots))
		var x exprs
		r, g, at, jj := x.coord(0), x.coord(1), x.coord(2), x.coord(3)
		v := x.at(0, []int{R, G * jc, n}, r, x.op(OpAdd, U, x.op(OpMul, U, g, x.u(uint32(jc))), jj), at)
		if fn != 0 {
			v = x.op(fn, F, v, x.f(float32(a.Const)))
		}
		in := s.tables(dots)
		if len(o.In) == 2 {
			h := x.op(OpAdd, U, x.op(OpMul, U, g, x.u(uint32(J))), x.op(OpAdd, U, jj, x.u(uint32(j0))))
			v = x.op(OpMul, F, v, x.at(len(in), []int{R, H}, r, h))
			in = append(in, c.value(o.In[1]))
		}
		if k > 0 {
			v = x.op(OpAdd, F, v, x.sel(F, x.op(OpLess, ir.Pred, jj, x.u(1)), x.at(len(in), []int{R, G, n}, r, g, at), x.f(0)))
			in = append(in, sums)
		}
		name := "scores"
		if jc < J {
			name = fmt.Sprintf("scores%d", k%2)
		}
		out := s.scratch(name, F)
		f := facts
		f.Extents = s.ext()
		prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, G, n, jc}, In: in, Out: out, Combine: OpAdd, Expr: x.e, Facts: f, Sweep: sweep})
		sums = out
	}
	return prims, sums
}

// headOf is chunk head hh's head: of group hh/jc, the group's j0+hh%jc.
func headOf(x *exprs, hh, J, j0, jc int) int {
	if jc == J {
		return hh
	}
	U := ir.U32
	g := x.op(OpDiv, U, hh, x.u(uint32(jc)))
	return x.op(OpAdd, U, x.op(OpMul, U, g, x.u(uint32(J))), x.op(OpAdd, U, x.op(OpRem, U, hh, x.u(uint32(jc))), x.u(uint32(j0))))
}

// scores is a selection's scores of the positions a row attends, each
// group's sum of its heads' dots with every attended position's key
// through fn and the weights, over the step's keys -- a pass's over a
// history read in passes.
func (s *selection) scores(o graph.Op, c *Context, fn Op, pool Pool, keys Operand) ([]Prim, Operand) {
	a := o.Attr
	U, F := ir.U32, ir.F32
	_, C := c.selPositions()
	R, H, D, G := c.Step.Rows, a.NHead, a.HeadDim, a.NKVHead
	J := H / G
	hs := s.hs
	iq := c.value(o.In[0])
	sw := c.History.Passes
	return s.heads(o, c, fn, C, Facts{Range: hs.span(2)}, sw, func(j0, jc int, dots Operand) Prim {
		var dx exprs
		h, d := headOf(&dx, dx.coord(1), J, j0, jc), dx.coord(3)
		pos, first := hs.position(&dx)
		pid, off := hs.page(&dx, hs.held(&dx, pos, first))
		qat := dx.op(OpAdd, U, dx.op(OpMul, U, dx.op(OpAdd, U, dx.op(OpMul, U, dx.coord(0), dx.u(uint32(H))), h), dx.u(uint32(D))), d)
		dx.op(OpMul, F, dx.load(0, qat), c.poolRead(&dx, 3, pool, a.Width, pid, off, dx.op(OpAdd, U, d, dx.u(uint32(a.Offset)))))
		rng := Facts{Range: hs.span(2), Extents: s.ext()}
		rng.Extents[0] = R * H * D
		return Prim{Kind: PrimContract, Shape: []int{R, G * jc, C, D}, In: s.tables(iq, keys), Out: dots, Expr: dx.e, Facts: rng, Sweep: sw}
	})
}

// best is each block's best of the scores (minus where no position of it
// is attended, only its first attended position's where Firsts), and how
// many blocks it scores: those the row holds, or over a history read in
// passes the blocks a pass of C positions reaches from its first, its first
// position's block on.
func (s *selection) best(c *Context, scores Operand) (Prim, Operand, int) {
	a := s.a
	U, F := ir.U32, ir.F32
	_, C := c.selPositions()
	R, G, B := s.R, s.G, a.Span
	minus := math.Float32frombits(0xff7fffff)
	nb, facts := s.NB, Facts{Range: s.hs.blocks(2, B), Extents: s.ext()}
	if c.History.Passes {
		nb, facts = C/B+1, Facts{Extents: s.ext()}
	}
	var bx exprs
	bd := s.bounds(&bx)
	blk := bx.coord(2)
	if c.History.Passes {
		blk = bx.op(OpAdd, U, bx.op(OpDiv, U, bd.first, bx.u(uint32(B))), blk)
	}
	t := bx.op(OpAdd, U, bx.op(OpMul, U, blk, bx.u(uint32(B))), bx.coord(3))
	in := bx.sel(U, bx.op(OpLess, ir.Pred, t, bd.first), bx.u(0), bx.sel(U, bx.op(OpLess, ir.Pred, t, bd.end), bx.u(1), bx.u(0)))
	if a.Firsts {
		// Only the block's first attended position scores it.
		lead := bx.op(OpMax, U, bx.op(OpMul, U, blk, bx.u(uint32(B))), bd.first)
		in = bx.sel(U, bx.op(OpLess, ir.Pred, lead, t), bx.u(0), in)
	}
	rel := bx.op(OpMin, U, bx.op(OpSub, U, bx.op(OpMax, U, t, bd.first), bd.first), bx.u(uint32(C-1)))
	v := bx.at(0, []int{R, G, C}, bx.coord(0), bx.coord(1), rel)
	bx.sel(F, bx.op(OpLess, ir.Pred, bx.u(0), in), v, bx.f(minus))
	best := s.scratch("best", F)
	return Prim{Kind: PrimReduce, Shape: []int{R, G, nb, B}, In: s.tables(scores), Out: best, Combine: OpMax,
		Init: int64(math.Float32bits(minus)), Expr: bx.e, Facts: facts, Sweep: c.History.Passes}, best, nb
}

// foldSelection folds a pass's scores best, of the nbp blocks from its
// first position's, into the running scores of the whole history's nb
// blocks (sel.in -> sel.out): each block the larger, a block outside the
// pass keeping what it had (carriedOver).
func foldSelection(c *Context, a graph.Attrs, best Operand, nbp, nb int, hs history, tables func(...Operand) []Operand, flat Facts) Prim {
	U, F := ir.U32, ir.F32
	R, G := c.Step.Rows, a.NKVHead
	var x exprs
	r, g, b := x.coord(0), x.coord(1), x.coord(2)
	first := hs.start(&x)
	lb := x.op(OpSub, U, b, x.op(OpDiv, U, first, x.u(uint32(a.Span))))
	in := x.op(OpLess, ir.Pred, lb, x.u(uint32(nbp)))
	v := x.sel(F, in, x.at(0, []int{R, G, nbp}, r, g, x.op(OpMin, U, lb, x.u(uint32(nbp-1)))), x.f(math.Float32frombits(0xff7fffff)))
	x.op(OpMax, F, carriedOver(&x, x.at(3, []int{R, G, nb}, r, g, b), b, first, hs.end(&x), a.Span), v)
	return Prim{Kind: PrimMap, Shape: []int{R, G, nb}, In: tables(best, TableSelIn.op()), Out: TableSelOut.op(), Expr: x.e, Facts: flat, Sweep: true}
}

// carriedOver is a block's running score in, where block b of span positions
// starts before the pass's first position or the row reads nothing in the
// pass (its range [first, end) empty, at its own first position), and the
// least float where it does not: every pass writes every block, so a row's
// first pass that reads its history reads none of what sel.in holds, and no
// buffer of least floats is kept for it.
func carriedOver(x *exprs, in, b, first, end, span int) int {
	U, F := ir.U32, ir.F32
	before := x.op(OpLess, ir.Pred, x.op(OpMul, U, b, x.u(uint32(span))), first)
	held := x.op(OpLess, ir.Pred, first, end)
	return x.sel(F, held, x.sel(F, before, in, x.f(math.Float32frombits(0xff7fffff))), in)
}

// selWhole is the positions a selection ranks and its keep mask spans: the
// step's keys, or over a history read in passes the whole history's
// (Step.Context), each over entries the entries they close.
func (c *Context) selWhole() (int, error) { return c.wholeKeys(c.History.Period) }

// wholeKeys is the positions of a history of an entry each period, the
// step's keys or over passes the whole history's (Step.Context).
func (c *Context) wholeKeys(period int) (int, error) {
	w := c.Step.Keys
	if c.History.Passes {
		if c.Step.Context < c.Step.Keys {
			return 0, fmt.Errorf("a selection over a history read in passes of %d positions, %d a pass", c.Step.Context, c.Step.Keys)
		}
		w = c.Step.Context
	}
	return max(1, w/max(1, period)), nil
}

// selPositions is the period of the history a selection reads (1 for one
// of rows) and the positions its rows can see: the step's keys, or over
// entries the entries they close.
func (c *Context) selPositions() (period, positions int) {
	period, positions = max(1, c.History.Period), c.Step.Keys
	if period > 1 {
		positions = max(1, positions/period)
	}
	return period, positions
}
