package composer

import (
	"fmt"
	"maps"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// pairGroups is a step's live pairs grouped by the expert their selection
// names (groupPairs): each expert's count of them; each expert's run's
// start, the runs in expert order, each padded to g; each pair's rank among
// its expert's before it; the table of the runs' pairs, a pair at its run's
// start plus its rank; and each block of g grouped rows' expert, a block
// past the runs the last run's. most is the grouped rows a step reserves,
// and prims form the grouping where no earlier op of the step formed it.
type pairGroups struct {
	count, start, rank, table, block, sel Operand
	most, g, experts                      int
	of                                    string
	prims                                 []Prim
}

// pairOf is grouped row p's pair: inputs at, at+1, at+2 and at+3 the
// blocks' experts, the runs' starts, the counts and the table.
func (pg *pairGroups) pairOf(x *exprs, p, at int) int {
	U, G, E := ir.U32, pg.g, pg.experts
	b := x.op(OpShr, U, p, x.u(uint32(bitsOf(G))))
	e := x.load(at, b)
	end := x.op(OpSub, U, x.op(OpAdd, U, x.load(at+1, e), x.load(at+2, e)), x.u(1))
	used := x.op(OpSub, U, x.op(OpShr, U, x.load(at+1, x.u(uint32(E))), x.u(uint32(bitsOf(G)))), x.u(1))
	q := x.op(OpAdd, U, x.op(OpShl, U, x.op(OpMin, U, b, used), x.u(uint32(bitsOf(G)))), x.op(OpAnd, U, p, x.u(uint32(G-1))))
	return x.load(at+3, x.op(OpMin, U, q, end))
}

// extents states the extents of pairOf's inputs at, at+1, at+2 and at+3.
func (pg *pairGroups) extents(at int, f *Facts) {
	maps.Copy(f.Extents, map[int]int{at: pg.most / pg.g, at + 1: pg.experts + 1, at + 2: pg.experts, at + 3: pg.most + 1})
}

// groupPairs is the grouping of o's step's live pairs by expert, its runs
// padded to G pairs (pairGroups).
func groupPairs(o graph.Op, c *Context, G int) *pairGroups {
	w := o.Weight[0]
	E, P := w.Sheets, pairsOf(o, c)
	R := c.Step.Rows
	Q := R * P
	most := groupedRows(Q, E, G)
	U := ir.U32
	sel := c.value(o.In[1])
	sel.Elem = U
	// The grouping is the selection's, of its experts, pairs and rows, and
	// of the runs' padding: the projections the selection routes read one.
	of := fmt.Sprintf("%s.group%dx%dx%dg%d", sel.Name, E, P, R, G)
	word := func(n string) Operand {
		return Operand{Kind: OperandScratch, Name: of + "." + n, Elem: U}
	}
	count, start, rank, table, block := word("count"), word("start"), word("rank"), word("table"), word("block")
	blockCount, blockStart := word("blockcount"), word("blockstart")
	formed := c.grouped[of]
	c.grouped[of] = true
	less := func(x *exprs, a, b int) int { return x.op(OpLess, ir.Pred, a, b) }
	// same is 1 where words a and b are equal, else 0.
	same := func(x *exprs, a, b int) int {
		return x.sel(U, less(x, a, b), x.u(0), x.sel(U, less(x, b, a), x.u(0), x.u(1)))
	}
	// key is pair s's expert, E for a pair of a row past the call's: inputs
	// 0 and 1 the selection and the call's rows.
	key := func(x *exprs, s int) int {
		live := x.op(OpMin, U, x.op(OpMax, U, x.load(1, x.u(0)), x.u(1)), x.u(uint32(R)))
		e := x.op(OpMin, U, x.load(0, s), x.u(uint32(E-1)))
		return x.sel(U, less(x, s, x.op(OpMul, U, live, x.u(uint32(P)))), e, x.u(uint32(E)))
	}
	keyed := func() ([]Operand, Facts) {
		return []Operand{sel, TableCall.op()}, Facts{Extents: map[int]int{0: Q, 1: 1}}
	}
	var prims []Prim
	if !formed {
		{
			var x exprs
			e, s := x.coord(0), x.coord(1)
			k := key(&x, s)
			same(&x, k, e)
			in, f := keyed()
			f.Whole = true
			prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{E, Q}, In: in, Out: count, Combine: OpAdd, Type: U, Expr: x.e, Facts: f})
		}
		{
			var x exprs
			e, f := x.coord(0), x.coord(1)
			run := x.op(OpAnd, U, x.op(OpAdd, U, x.at(0, []int{E}, f), x.u(uint32(G-1))), x.u(^uint32(G-1)))
			x.sel(U, less(&x, f, e), run, x.u(0))
			prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{E + 1, E}, In: []Operand{count}, Out: start, Combine: OpAdd, Type: U, Expr: x.e, Facts: Facts{Whole: true}})
		}
		// A pair's rank is its expert's pairs in the blocks of BQ pairs
		// before its own (each block's count of each expert, then their sum
		// over the blocks before) and in its own block before it:
		// Q*BQ+nb*E*(BQ+nb) terms, not Q*Q.
		BQ := min(Q, rankBlock)
		nb := (Q + BQ - 1) / BQ
		{
			var x exprs
			b, e, i := x.coord(0), x.coord(1), x.coord(2)
			t := x.op(OpAdd, U, x.op(OpMul, U, b, x.u(uint32(BQ))), i)
			kt := key(&x, x.op(OpMin, U, t, x.u(uint32(Q-1))))
			x.sel(U, less(&x, t, x.u(uint32(Q))), same(&x, kt, e), x.u(0))
			in, f := keyed()
			f.Whole = true
			prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{nb, E, BQ}, In: in, Out: blockCount, Combine: OpAdd, Type: U, Expr: x.e, Facts: f})
		}
		{
			var x exprs
			b, e, b2 := x.coord(0), x.coord(1), x.coord(2)
			x.sel(U, less(&x, b2, b), x.at(0, []int{nb, E}, b2, e), x.u(0))
			prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{nb, E, nb}, In: []Operand{blockCount}, Out: blockStart, Combine: OpAdd, Type: U, Expr: x.e, Facts: Facts{Whole: true}})
		}
		{
			var x exprs
			s, i := x.coord(0), x.coord(1)
			b := x.op(OpDiv, U, s, x.u(uint32(BQ)))
			t := x.op(OpAdd, U, x.op(OpMul, U, b, x.u(uint32(BQ))), i)
			ks := key(&x, s)
			kt := key(&x, x.op(OpMin, U, t, x.u(uint32(Q-1))))
			within := x.sel(U, less(&x, t, s), same(&x, ks, kt), x.u(0))
			before := x.at(2, []int{nb, E}, b, x.op(OpMin, U, ks, x.u(uint32(E-1))))
			x.op(OpAdd, U, within, x.sel(U, less(&x, i, x.u(1)), before, x.u(0)))
			in, f := keyed()
			in = append(in, blockStart)
			f.Extents[2] = nb * E
			prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{Q, BQ}, In: in, Out: rank, Combine: OpAdd, Type: U, Expr: x.e, Facts: f})
		}
		{
			var x exprs
			s := x.coord(0)
			k := key(&x, s)
			in, f := keyed()
			in = append(in, start, rank)
			f.Extents[2], f.Extents[3] = E+1, Q
			ix := x.sel(U, less(&x, k, x.u(uint32(E))), x.op(OpAdd, U, x.load(2, k), x.load(3, s)), x.u(uint32(most)))
			prims = append(prims, Prim{Kind: PrimMap, Shape: []int{Q}, In: in, Expr: x.e, Facts: f,
				Stores: []PrimStore{{Out: table, Index: ix, Value: s, Extent: most + 1}}})
		}
		{
			var x exprs
			b, e := x.coord(0), x.coord(1)
			used := x.op(OpSub, U, x.op(OpShr, U, x.load(0, x.u(uint32(E))), x.u(uint32(bitsOf(G)))), x.u(1))
			first := x.op(OpShl, U, x.op(OpMin, U, b, used), x.u(uint32(bitsOf(G))))
			x.sel(U, less(&x, first, x.load(0, x.op(OpAdd, U, e, x.u(1)))), x.u(0), x.u(1))
			prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{most / G, E}, In: []Operand{start}, Out: block, Combine: OpAdd, Type: U,
				Expr: x.e, Facts: Facts{Extents: map[int]int{0: E + 1}, Whole: true}})
		}
	}
	return &pairGroups{count: count, start: start, rank: rank, table: table, block: block, sel: sel, most: most, g: G, experts: E, of: of, prims: prims}
}

// expertGroupedInt8 is expertInt8 over a step's pairs grouped by expert
// (groupPairs), each expert's run padded to the device's GroupPairs: the
// leading axis is the grouped rows. The input's int8 form is gathered into
// the grouped rows' order first, so a grouped row reads its activations as
// a dense row reads its own, against the sheet of its block's expert; the
// rows of a block -- RowJam's unit -- share that sheet, its words decoded
// once for all of them. The grouped rows the runs reach are live (the
// runs' end, Facts.RowsAt); each pair's outputs are then read from its
// grouped row, its run's start plus its rank.
func expertGroupedInt8(o graph.Op, c *Context, wo Operand, l jlm.TypeLayout, out Operand) (prims []Prim, ok bool) {
	w, q, v := o.Weight[0], c.Int8, o.In[0]
	G := c.groupPairs
	if q == nil || G < 2 || c.split != nil && c.split.ungrouped[c.Of] || len(o.In) != 2 || c.Step.Rows < 2 || q.Word != 4 || l.Sub%q.Sums != 0 || w.K%(l.Sub*l.SuperSub) != 0 {
		return nil, false
	}
	win, stride := c.window(v), pairStride(o)
	// A pick's slice of a row starts at a scale and a sum of its own, so a
	// grouped row's activations are whole words, scales and sums of it.
	if slot := c.slot(v); win%l.Sub != 0 || w.K%win != 0 || stride%slot != 0 || stride%q.Sums != 0 || stride%q.Word != 0 {
		return nil, false
	}
	E, P, R, rows, K := w.Sheets, pairsOf(o, c), c.Step.Rows, w.Rows, w.K
	// A run padded to G pairs costs its padding: an expert must average
	// G pairs a step, or the grouped rows outnumber the pairs twice.
	if groupedRows(R*P, E, G) > 2*R*P {
		return nil, false
	}
	if !c.formed[v] {
		c.formed[v] = true
		prims = c.int8(v)
	}
	pg := groupPairs(o, c, G)
	prims = append(prims, pg.prims...)
	most := pg.most
	U, I, F := ir.U32, ir.I32, ir.F32
	W := (P-1)*stride + K
	win = c.slot(v)
	nsub, nwd, nw, ns := K/l.Sub, W/q.Word, W/win, W/q.Sums
	x := c.value(v)
	words := Operand{Kind: OperandScratch, Name: x.Name + ".q8a", Elem: U}
	scales := Operand{Kind: OperandScratch, Name: x.Name + ".q8x"}
	name := c.value(o.Out[0]).Name
	dot := Operand{Kind: OperandScratch, Name: name + ".gdot", Elem: I, Temp: true}
	grouped := Operand{Kind: OperandScratch, Name: name + ".grouped", Temp: true}
	live := &WordAt{Operand: pg.start, At: E}
	kw, kx, ks := K/q.Word, K/win, K/q.Sums
	// The gathered activations are the input's and the grouping's: the
	// projections reading one input through one selection read one.
	gathered := fmt.Sprintf("%s.%s.s%d", x.Name, pg.of, stride)
	gw := Operand{Kind: OperandScratch, Name: gathered + ".q8a", Elem: U}
	gx := Operand{Kind: OperandScratch, Name: gathered + ".q8x"}
	sh := uint32(bitsOf(G))

	// The activations in the grouped rows' order: each grouped row its
	// pair's row's words and scales, the pick's slice of them, so the
	// projections read a grouped row as a dense one reads a row.
	gather := func(src Operand, ext, width int, at func(x *exprs, r, j, i int) int) Prim {
		var x exprs
		p, i := x.coord(0), x.coord(1)
		s := pg.pairOf(&x, p, 1)
		x.load(0, at(&x, x.op(OpDiv, U, s, x.u(uint32(P))), x.op(OpRem, U, s, x.u(uint32(P))), i))
		f := Facts{Extents: map[int]int{0: ext}, RowsAt: live}
		pg.extents(1, &f)
		t := ir.F32
		if src.Elem == U {
			t = U
		}
		return Prim{Kind: PrimMap, Shape: []int{most, width}, In: []Operand{src, pg.block, pg.start, pg.count, pg.table}, Out: gw, Expr: x.e, Type: t, Facts: f}
	}
	pw := gather(words, R*nwd, kw, func(x *exprs, r, j, i int) int {
		return x.op(OpAdd, U, x.op(OpAdd, U, x.op(OpMul, U, r, x.u(uint32(nwd))), x.op(OpMul, U, j, x.u(uint32(stride/q.Word)))), i)
	})
	px := gather(scales, R*(nw+ns), kx+ks, func(x *exprs, r, j, i int) int {
		row := x.op(OpMul, U, r, x.u(uint32(nw+ns)))
		sc := x.op(OpAdd, U, x.op(OpMul, U, j, x.u(uint32(stride/win))), i)
		sum := x.op(OpAdd, U, x.u(uint32(nw)), x.op(OpAdd, U, x.op(OpMul, U, j, x.u(uint32(stride/q.Sums))), x.op(OpSub, U, i, x.u(uint32(kx)))))
		return x.op(OpAdd, U, row, x.sel(U, x.op(OpLess, ir.Pred, i, x.u(uint32(kx))), sc, sum))
	})
	px.Out = gx
	if !c.grouped[gathered] {
		c.grouped[gathered] = true
		prims = append(prims, pw, px)
	}

	expert := func(x *exprs, p int) int { return x.load(1, x.op(OpShr, U, p, x.u(sh))) }
	var d exprs
	p, row, s, t := d.coord(0), d.coord(1), d.coord(2), d.coord(3)
	in := []Operand{gw, pg.block}
	facts := Facts{Extents: map[int]int{0: most * kw, 1: most / G}, RowsAt: live}
	sheet, held := pageOf(o, c, &d, &in, &facts, expert(&d, p))
	pk, dr, dw := sheetRow(o, &d, wo, l, &in, &facts, sheet, held, c.Strides[w.Role], row)
	per := l.Sub
	if l.WordCodes() {
		per = l.Sub / 4
		col := d.op(OpAdd, U, d.op(OpMul, U, s, d.u(uint32(l.Sub))), d.op(OpMul, U, t, d.u(4)))
		pk.byteTable, pk.permutes = c.byteTable, c.permutes
		wq, _ := jlm.DecodeWord[int](pk, l, dr, dw, col)
		xw := d.load(0, d.op(OpAdd, U, d.op(OpMul, U, p, d.u(uint32(kw))), d.op(OpShr, U, col, d.u(2))))
		d.add(Expr{Op: OpDot4, Type: I, A: wq, B: xw, C: d.i(0)})
	} else {
		col := d.op(OpAdd, U, d.op(OpMul, U, s, d.u(uint32(l.Sub))), t)
		code, _, _ := jlm.DecodeParts[int](pk, l, dr, dw, col)
		xw := d.load(0, d.op(OpAdd, U, d.op(OpMul, U, p, d.u(uint32(kw))), d.op(OpShr, U, col, d.u(2))))
		xb := d.op(OpAnd, U, d.op(OpShr, U, xw, d.op(OpMul, U, d.op(OpAnd, U, col, d.u(3)), d.u(8))), d.u(0xff))
		xc := d.op(OpSub, U, d.op(OpXor, U, xb, d.u(0x80)), d.u(0x80))
		d.op(OpMul, I, d.un(OpBitcast, I, code), d.un(OpBitcast, I, xc))
	}
	facts.Jam = c.aliasedRows(rows, K, l)
	prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{most, rows, nsub, per}, In: in, Out: dot, Combine: OpAdd, Type: I,
		Expr: d.e, Facts: facts})

	var g exprs
	gp, grow, gs := g.coord(0), g.coord(1), g.coord(2)
	gin := []Operand{dot, pg.block, gx}
	gfacts := Facts{Extents: map[int]int{0: most * rows * nsub, 1: most / G, 2: most * (kx + ks)}, RowsAt: live}
	gsheet, gheld := pageOf(o, c, &g, &gin, &gfacts, expert(&g, gp))
	ep, edr, edw := sheetRow(o, &g, wo, l, &gin, &gfacts, gsheet, gheld, c.Strides[w.Role], grow)
	first := g.op(OpMul, U, gs, g.u(uint32(l.Sub)))
	_, scale, bias := jlm.DecodeParts[int](ep, l, edr, edw, first)
	df := g.un(OpCvtF32, F, g.at(0, []int{most, rows, nsub}, gp, grow, gs))
	xrow := g.op(OpMul, U, gp, g.u(uint32(kx+ks)))
	xs := g.load(2, g.op(OpAdd, U, xrow, g.op(OpDiv, U, first, g.u(uint32(win)))))
	sumAt := g.op(OpAdd, U, g.u(uint32(kx)), g.op(OpAdd, U, xrow, g.op(OpDiv, U, first, g.u(uint32(q.Sums)))))
	csum := g.load(2, sumAt)
	for k := 1; k < l.Sub/q.Sums; k++ {
		csum = g.op(OpAdd, F, csum, g.load(2, g.op(OpAdd, U, sumAt, g.u(uint32(k)))))
	}
	g.op(OpMul, F, xs, g.op(OpSub, F, g.op(OpMul, F, scale, df), g.op(OpMul, F, bias, csum)))
	gfacts.Jam = facts.Jam
	prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{most, rows, nsub}, In: gin, Out: grouped, Combine: OpAdd,
		Expr: g.e, Facts: gfacts})

	var y exprs
	yr, yc := y.coord(0), y.coord(1)
	yj, yrow := y.op(OpDiv, U, yc, y.u(uint32(rows))), y.op(OpRem, U, yc, y.u(uint32(rows)))
	ys := y.op(OpAdd, U, y.op(OpMul, U, yr, y.u(uint32(P))), yj)
	ye := y.op(OpMin, U, y.load(3, ys), y.u(uint32(E-1)))
	yat := y.op(OpMin, U, y.op(OpAdd, U, y.load(1, ye), y.load(2, ys)), y.u(uint32(most-1)))
	y.at(0, []int{most, rows}, yat, yrow)
	Q := R * P
	return append(prims, Prim{Kind: PrimMap, Shape: []int{R, P * rows}, In: []Operand{grouped, pg.start, pg.rank, pg.sel}, Out: out, Expr: y.e,
		Facts: Facts{Extents: map[int]int{0: most * rows, 1: E + 1, 2: Q, 3: Q}}}), true
}

// aliasedRows is the most grouped rows a call of a packed weight of rows
// rows of k jams, 0 for no limit. A plane holds word w of every row at w
// rows on (jlm.TypeLayout), so a row's words are rows*4 bytes apart: where
// that is a multiple of the bytes two addresses share a level-1 data set
// apart (Device.DataSet), every word of a row falls in one set, and where a
// row has more words than the set's ways a word is gone before a jammed
// row reads it again. One row a call reads each word once.
func (c *Context) aliasedRows(rows, k int, l jlm.TypeLayout) int {
	words := k / 32 * (l.Planes[0] + l.Planes[1])
	if c.dataSet <= 0 || c.dataWays <= 0 || rows*4%c.dataSet != 0 || words <= c.dataWays {
		return 0
	}
	return 1
}
