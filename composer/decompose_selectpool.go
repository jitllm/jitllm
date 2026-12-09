package composer

import (
	"fmt"
	"math"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// selectPooled is a pooled selection's block scores (graph.Attrs.Pooled):
// each block's keys summed, the mean's sum of squares, the rotary's table at
// each block's first position, the mean normed by Weight[0] and turned by
// it, each query head's dot with it, and each group's sum of its heads'
// scores through fn and the weights (selection.heads), a score a block.
//
// A complete block's pooled key is the same for every row that holds it,
// and only complete blocks rank, so the keys are pooled once a history: a
// step of one sequence's rows pools the call's last row's blocks, which hold
// every row's, each block the sum of its own positions; a step of a
// sequence a row pools each row's. Every primitive runs over the blocks the
// history holds (a range of them). A block a row does not hold whole scores
// from its clamped reads; the ranking never counts it.
//
// Over a history read in passes a pass sums the keys of the blocks it
// reaches from its first position's, and the sweep folds them into the
// whole history's sums (sel.in -> sel.out), a row's own; what follows reads
// the fold once, after the last pass.
func selectPooled(o graph.Op, c *Context, fn Op, pool Pool, keys Operand, s *selection) ([]Prim, Operand, error) {
	a := o.Attr
	if a.NRot < 0 || a.NRot%2 != 0 || a.NRot > a.HeadDim || a.NRot > 0 && a.Layout != graph.RopeNorm && a.Layout != graph.RopeNeox {
		return nil, Operand{}, fmt.Errorf("a pooled selection turned by a rotary of %d of %d, layout %d", a.NRot, a.HeadDim, a.Layout)
	}
	U, F := ir.U32, ir.F32
	R, H, D, G, B, C, NB := c.Step.Rows, a.NHead, a.HeadDim, a.NKVHead, a.Span, c.Step.Keys, s.NB
	J := H / G
	hs := history{a: a, pageSize: c.Step.Page}
	tmp := func(n string) Operand { return s.scratch(n, F) }
	sums, sumsq, normed, pooled := tmp("pool"), tmp("poolsq"), tmp("normed"), tmp("pooled")
	wt := Operand{Kind: OperandVector, Role: o.Weight[0].Role, Name: o.Weight[0].Role.String()}

	// The histories the pooled keys are of: one where the step's rows are
	// one sequence's, else a row's own.
	one := !c.History.Passes && (R == 1 || c.Step.Seqs == 1)
	S := R
	if one {
		S = 1
	}
	// on is the inputs ops (s.tables' layout, the call's rows last where
	// the history is the call's last row's) and the history and facts a
	// primitive over the histories' blocks reads them by.
	on := func(ops ...Operand) ([]Operand, history, Facts) {
		in := s.tables(ops...)
		f := Facts{Extents: s.ext(), Whole: one && R > 1}
		if !one {
			return in, hs, f
		}
		call := 0
		if R > 1 {
			call = len(in)
			in = append(in, TableCall.op())
			f.Extents[call] = 1
		}
		return in, hs.shared(call, R), f
	}
	clamp := func(x *exprs, b int) int { return x.op(OpMin, U, b, x.u(uint32(NB-1))) }
	hist := func(x *exprs) int {
		if S == 1 {
			return x.u(0)
		}
		return x.coord(0)
	}

	var prims []Prim
	if c.History.Passes {
		// Each block's mean key: every attended position's key weighted by
		// 1/B where it is of the block, the attention's read of its values.
		NBP := C/B + 1
		part := tmp("poolpass")
		sums = TableSelOut.op()
		var px exprs
		pos, first := hs.position(&px)
		pid, off := hs.page(&px, hs.held(&px, pos, first))
		blk := px.op(OpAdd, U, px.op(OpDiv, U, first, px.u(uint32(B))), px.coord(1))
		in := px.sel(F, px.op(OpLess, ir.Pred, px.op(OpDiv, U, pos, px.u(uint32(B))), px.op(OpAdd, U, blk, px.u(1))),
			px.sel(F, px.op(OpLess, ir.Pred, px.op(OpDiv, U, pos, px.u(uint32(B))), blk), px.f(0), px.f(1/float32(B))), px.f(0))
		px.op(OpMul, F, in, c.poolRead(&px, 0, pool, a.Width, pid, off, px.op(OpAdd, U, px.coord(2), px.u(uint32(a.Offset)))))
		prims = append(prims, Prim{Kind: PrimContract, Shape: []int{R, NBP, D, C}, In: s.tables(keys), Out: part, Expr: px.e,
			Facts: Facts{Range: hs.span(3), Extents: s.ext()}, Sweep: true})

		// The pass's blocks, from its first position's, added to the running
		// sums: a block past the row's end in the pass holds no position of
		// it, and no sum. The least float is a block no pass has reached.
		var fx exprs
		r, b, d := fx.coord(0), fx.coord(1), fx.coord(2)
		lb := fx.op(OpSub, U, b, fx.op(OpDiv, U, hs.start(&fx), fx.u(uint32(B))))
		held := fx.op(OpLess, ir.Pred, fx.op(OpMul, U, b, fx.u(uint32(B))), hs.end(&fx))
		v := fx.sel(F, fx.op(OpLess, ir.Pred, lb, fx.u(uint32(NBP))),
			fx.sel(F, held, fx.at(0, []int{R, NBP, D}, r, fx.op(OpMin, U, lb, fx.u(uint32(NBP-1))), d), fx.f(0)), fx.f(0))
		was := fx.at(3, []int{R, NB, D}, r, b, d)
		was = fx.sel(F, fx.op(OpLess, ir.Pred, fx.f(math.Float32frombits(0xff7fffff)/2), was), was, fx.f(0))
		fx.op(OpAdd, F, was, v)
		prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, NB, D}, In: s.tables(part, TableSelIn.op()), Out: TableSelOut.op(),
			Expr: fx.e, Facts: Facts{Extents: s.ext()}, Sweep: true})
	} else {
		// Each block's mean key: the sum of its own positions' keys over B,
		// a position read where the history holds it.
		in, h, f := on(keys)
		var px exprs
		t := px.op(OpAdd, U, px.op(OpMul, U, px.coord(1), px.u(uint32(B))), px.coord(3))
		last := px.op(OpSub, U, px.op(OpMax, U, h.end(&px), px.u(1)), px.u(1))
		pid, off := h.page(&px, px.op(OpMin, U, px.op(OpMax, U, t, h.start(&px)), last))
		px.op(OpMul, F, c.poolRead(&px, 0, pool, a.Width, pid, off, px.op(OpAdd, U, px.coord(2), px.u(uint32(a.Offset)))), px.f(1/float32(B)))
		f.Range = h.blocks(1, B)
		prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{S, NB, D, B}, In: in, Out: sums, Combine: OpAdd, Expr: px.e, Facts: f})
	}

	in, h, f := on(sums)
	var sx exprs
	mean := sx.at(0, []int{S, NB, D}, sx.coord(0), clamp(&sx, sx.coord(1)), sx.coord(2))
	sx.op(OpMul, F, mean, mean)
	f.Range = h.blocks(1, B)
	prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{S, NB, D}, In: in, Out: sumsq, Combine: OpAdd, Expr: sx.e, Facts: f})

	// The mean normed, then turned at the block's first position: a pair an
	// element of the map, as OpRope turns a head, the rest of the key the
	// normed mean's.
	in, h, f = on(sums, sumsq, wt)
	var kx exprs
	r, b, d := kx.coord(0), clamp(&kx, kx.coord(1)), kx.coord(2)
	inv := kx.op(OpDiv, F, kx.f(1), kx.un(OpSqrt, F, kx.op(OpAdd, F,
		kx.op(OpMul, F, kx.at(3, []int{S, NB}, r, b), kx.f(1/float32(D))), kx.f(float32(a.Eps)))))
	kx.op(OpMul, F, kx.op(OpMul, F, kx.at(0, []int{S, NB, D}, r, b, d), inv), kx.at(4, []int{D}, d))
	out := pooled
	if a.NRot > 0 {
		out = normed
	}
	f.Range = h.blocks(1, B)
	prims = append(prims, Prim{Kind: PrimMap, Shape: []int{S, NB, D}, In: in, Out: out, Expr: kx.e, Facts: f})
	if a.NRot > 0 {
		P := a.NRot / 2
		stride := graph.RopeStride(P)
		table, err := c.rotaryTable(a)
		if err != nil {
			return nil, Operand{}, err
		}
		// The table at each block's first position, a pair's cosine and
		// sine: over the blocks the one history holds, or every block where
		// the rows' histories are their own.
		tab := tmp("pooltab")
		planes := TablePlanes.of(table.Instance)
		tin := []Operand{planes, TableRopeConst.op()}
		kon := 1
		tf := Facts{Extents: map[int]int{}, Whole: true}
		if one {
			var th history
			tin, th, tf = on(planes)
			kon = len(tin)
			tin = append(tin, TableRopeConst.op())
			tf.Range, tf.Whole = th.blocks(0, B), true
		}
		tf.Extents[0] = 8*stride + 1
		tf.Words = map[int][]uint32{kon: ropeConsts()}
		var tx exprs
		cvs, svs, quarter := ropeTurn(&tx, tx.op(OpMul, U, tx.coord(0), tx.u(uint32(B))), tx.coord(1), 0, kon, stride)
		tx.sel(F, tx.op(OpLess, ir.Pred, tx.coord(2), tx.u(1)), cvs, svs)
		tf.Quarter = quarter
		prims = append(prims, Prim{Kind: PrimMap, Shape: []int{NB, P, 2}, In: tin, Out: tab, Expr: tx.e, Facts: tf})

		// Each element of the mean turned with its pair's partner: NEOX
		// pairs d and d+P, NORM pairs neighbours; the first of a pair
		// takes -sin, the second +sin, and past NRot the normed mean.
		in, h, f = on(normed, tab)
		var rx exprs
		rr, rb, rd := rx.coord(0), clamp(&rx, rx.coord(1)), rx.coord(2)
		turned := rx.op(OpLess, ir.Pred, rd, rx.u(uint32(a.NRot)))
		var firstOf, partner, pair int
		if a.Layout == graph.RopeNeox {
			firstOf = rx.op(OpLess, ir.Pred, rd, rx.u(uint32(P)))
			partner = rx.sel(U, firstOf, rx.op(OpAdd, U, rd, rx.u(uint32(P))), rx.op(OpSub, U, rd, rx.u(uint32(P))))
			pair = rx.sel(U, firstOf, rd, rx.op(OpSub, U, rd, rx.u(uint32(P))))
		} else {
			firstOf = rx.op(OpLess, ir.Pred, rx.op(OpAnd, U, rd, rx.u(1)), rx.u(1))
			partner = rx.op(OpXor, U, rd, rx.u(1))
			pair = rx.op(OpShr, U, rd, rx.u(1))
		}
		partner = rx.sel(U, turned, partner, rd)
		pair = rx.sel(U, turned, pair, rx.u(0))
		sh := []int{S, NB, D}
		x0, x1 := rx.at(0, sh, rr, rb, rd), rx.at(0, sh, rr, rb, partner)
		co, si := rx.at(3, []int{NB, P, 2}, rb, pair, rx.u(0)), rx.at(3, []int{NB, P, 2}, rb, pair, rx.u(1))
		si = rx.sel(F, firstOf, rx.op(OpSub, F, rx.f(0), si), si)
		y := rx.op(OpAdd, F, rx.op(OpMul, F, x0, co), rx.op(OpMul, F, x1, si))
		rx.sel(F, turned, y, x0)
		f.Range = h.blocks(1, B)
		prims = append(prims, Prim{Kind: PrimMap, Shape: sh, In: in, Out: pooled, Expr: rx.e, Facts: f})
	}

	// Each row's query heads dotted with the pooled keys of the blocks its
	// history holds.
	iq := c.value(o.In[0])
	heads, best := s.heads(o, c, fn, NB, Facts{Range: hs.blocks(2, B)}, false, func(j0, jc int, dots Operand) Prim {
		var dx exprs
		h, bb, d := headOf(&dx, dx.coord(1), J, j0, jc), clamp(&dx, dx.coord(2)), dx.coord(3)
		dx.op(OpMul, F, dx.at(0, []int{R, H, D}, dx.coord(0), h, d), dx.at(3, []int{S, NB, D}, hist(&dx), bb, d))
		return Prim{Kind: PrimContract, Shape: []int{R, G * jc, NB, D}, In: s.tables(iq, pooled), Out: dots, Expr: dx.e,
			Facts: Facts{Range: hs.blocks(2, B), Extents: s.ext()}}
	})
	return append(prims, heads...), best, nil
}
