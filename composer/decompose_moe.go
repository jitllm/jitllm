package composer

import (
	"fmt"
	"maps"
	"math"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// groups is an op's row seen as groups of span elements: the row's width
// and the groups' count (one group where span is 0).
func (c *Context) groups(v graph.ValueID, span int) (W, G, S int, err error) {
	W = c.width(v)
	S = span
	if S == 0 {
		S = W
	}
	if S <= 0 || W%S != 0 {
		return 0, 0, 0, fmt.Errorf("groups of %d over a row of %d", span, W)
	}
	return W, W / S, S, nil
}

// decomposeReduce combines each group of Span elements in order from the
// first.
func decomposeReduce(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || o.Attr.Order != graph.OrderSeq && o.Attr.Order != graph.OrderTree {
		return nil, fmt.Errorf("a reduce of %d operands in order %d", len(o.In), o.Attr.Order)
	}
	_, G, S, err := c.groups(o.In[0], o.Attr.Span)
	if err != nil {
		return nil, err
	}
	var comb Op
	init := int64(0)
	switch o.Attr.Fn {
	case graph.MapAdd:
		comb = OpAdd
	case graph.MapMax:
		comb, init = OpMax, int64(math.Float32bits(float32(math.Inf(-1))))
	case graph.MapMin:
		comb, init = OpMin, int64(math.Float32bits(float32(math.Inf(1))))
	default:
		return nil, fmt.Errorf("a reduce by %v", o.Attr.Fn)
	}
	// An index row's words reduce as unsigned integers: a max from 0, a min
	// from the largest word.
	var t ir.Type
	if c.value(o.In[0]).Elem == ir.U32 {
		if c.value(o.Out[0]).Elem != ir.U32 {
			return nil, fmt.Errorf("a reduce of an index row into a float row")
		}
		t = ir.U32
		switch o.Attr.Fn {
		case graph.MapMax:
			init = 0
		case graph.MapMin:
			init = math.MaxUint32
		}
	}
	R := c.Step.Rows
	if D := o.Attr.HeadDim; D > 0 {
		// Each column of Span rows of D, in order from the first.
		W := c.width(o.In[0])
		if o.Attr.Order != graph.OrderSeq || W%(S*D) != 0 || c.width(o.Out[0]) != W/S {
			return nil, fmt.Errorf("columns of %d rows of %d over a row of %d into %d in order %d", S, D, W, c.width(o.Out[0]), o.Attr.Order)
		}
		U := ir.U32
		var x exprs
		b, j, i := x.coord(1), x.coord(2), x.coord(3)
		x.at(0, []int{R, W}, x.coord(0), x.op(OpAdd, U, x.op(OpMul, U, x.op(OpAdd, U, x.op(OpMul, U, b, x.u(uint32(S))), i), x.u(uint32(D))), j))
		return []Prim{{Kind: PrimReduce, Shape: []int{R, W / (S * D), D, S}, In: []Operand{c.value(o.In[0])}, Out: c.value(o.Out[0]),
			Combine: comb, Init: init, Type: t, Expr: x.e}}, nil
	}
	if o.Attr.Order == graph.OrderTree {
		return reduceTree(c, o, comb, G, S, t)
	}
	sh := []int{R, G, S}
	var x exprs
	if G == 1 {
		sh = []int{R, S}
		x.at(0, sh, x.coord(0), x.coord(1))
	} else {
		x.at(0, sh, x.coord(0), x.coord(1), x.coord(2))
	}
	return []Prim{{Kind: PrimReduce, Shape: sh, In: []Operand{c.value(o.In[0])}, Out: c.value(o.Out[0]), Combine: comb,
		Init: init, Type: t, Expr: x.e}}, nil
}

// decomposeTake is In[0]'s element at each index of In[1], held to the row.
func decomposeTake(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 2 || len(o.Out) != 1 {
		return nil, fmt.Errorf("a take of %d operands", len(o.In))
	}
	U := ir.U32
	R, W, K := c.Step.Rows, c.width(o.In[0]), c.width(o.In[1])
	var x exprs
	r, j := x.coord(0), x.coord(1)
	ix := x.op(OpMin, U, x.at(1, []int{R, K}, r, j), x.u(uint32(W-1)))
	x.load(0, x.op(OpAdd, U, x.op(OpMul, U, r, x.u(uint32(W))), ix))
	return []Prim{{Kind: PrimMap, Shape: []int{R, K}, In: []Operand{c.value(o.In[0]), c.value(o.In[1])}, Out: c.value(o.Out[0]),
		Expr: x.e, Facts: Facts{Extents: map[int]int{0: R * W}}}}, nil
}

// decomposePut is a row copied to a scratch a slot wider, each value stored
// at its index there (one past the row, the slot, at none), and the row
// copied back.
func decomposePut(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 3 || len(o.Out) != 1 {
		return nil, fmt.Errorf("a put of %d operands", len(o.In))
	}
	U := ir.U32
	R, W, K := c.Step.Rows, c.width(o.In[0]), c.width(o.In[1])
	row := c.value(o.In[0])
	put := Operand{Kind: OperandScratch, Name: c.value(o.Out[0]).Name + ".put", Elem: row.Elem}
	var a exprs
	ar, ai := a.coord(0), a.coord(1)
	v := a.at(0, []int{R, W}, ar, ai)
	var b exprs
	br, bj := b.coord(0), b.coord(1)
	ix := b.at(0, []int{R, K}, br, bj)
	at := b.op(OpAdd, U, b.op(OpMul, U, br, b.u(uint32(W+1))),
		b.sel(U, b.op(OpLess, ir.Pred, ix, b.u(uint32(W))), ix, b.u(uint32(W))))
	val := b.at(1, []int{R, K}, br, bj)
	var d exprs
	d.at(0, []int{R, W + 1}, d.coord(0), d.coord(1))
	return []Prim{
		{Kind: PrimMap, Shape: []int{R, W}, In: []Operand{row}, Expr: a.e,
			Stores: []PrimStore{{Out: put, Ax: []int{ar, ai}, Ext: []int{R, W + 1}, Value: v}}},
		{Kind: PrimMap, Shape: []int{R, K}, In: []Operand{c.value(o.In[1]), c.value(o.In[2])}, Expr: b.e,
			Stores: []PrimStore{{Out: put, Index: at, Value: val, Extent: R * (W + 1)}}},
		{Kind: PrimMap, Shape: []int{R, W}, In: []Operand{put}, Out: c.value(o.Out[0]), Expr: d.e},
	}, nil
}

// decomposeTopKRanked is the TopK largest of each group: each element's
// rank among its group -- how many are larger, or equal and before it --
// then each of the K places the index and the value of the element ranked
// there, the one element of the group whose rank it is.
func decomposeTopKRanked(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 2 || o.Attr.TopK <= 0 {
		return nil, fmt.Errorf("a top %d of %d operands", o.Attr.TopK, len(o.In))
	}
	_, G, S, err := c.groups(o.In[0], o.Attr.Span)
	if err != nil {
		return nil, err
	}
	K := o.Attr.TopK
	if K > S {
		return nil, fmt.Errorf("a top %d of groups of %d", K, S)
	}
	sel := c.value(o.Out[0])
	sel.Elem = ir.U32
	if G == 1 && S > selectMin && K < S {
		return decomposeTopKSelect(c, c.value(o.In[0]), sel, c.value(o.Out[1]), S, K), nil
	}
	if G == 1 && K == S && sortPays(S) {
		return sortedPlaces(c, c.value(o.In[0]), nil, sel, c.value(o.Out[1]), S, S), nil
	}
	return rankedPlaces(c, c.value(o.In[0]), nil, sel, c.value(o.Out[1]), G, S, K, G*S), nil
}

// rankedPlaces is the K largest of each group of S of in: each element's
// rank among its group, then each of the K places the index and the value
// of the element ranked there, the one element of the group whose rank it
// is. Where ids is given, an element's index is its word of ids rather than
// its place. A row of in and of ids is w wide, its groups first.
func rankedPlaces(c *Context, in Operand, ids *Operand, sel, val Operand, G, S, K, w int) []Prim {
	U, I, F := ir.U32, ir.I32, ir.F32
	gs := grouped{c.Step.Rows, G, S}
	rank := Operand{Kind: OperandScratch, Name: val.Name + ".rank", Elem: I, Temp: true}

	// The element at place s: its index, and its value, alone of the group.
	at := func(x *exprs, val func(r, g, i int) int, t ir.Type, zero func() int) {
		r, g, si := gs.coords(x, 2)
		s, i := si[0], si[1]
		k := gs.at(x, 1, r, g, i)
		ks := x.un(OpBitcast, I, s)
		x.sel(t, x.op(OpLess, ir.Pred, k, ks), zero(), x.sel(t, x.op(OpLess, ir.Pred, k, x.op(OpAdd, I, ks, x.i(1))), val(r, g, i), zero()))
	}
	ixIn := []Operand{in, rank}
	var ix exprs
	if ids == nil {
		at(&ix, func(_, _, i int) int { return i }, U, func() int { return ix.u(0) })
	} else {
		ixIn = append(ixIn, *ids)
		at(&ix, func(r, g, i int) int { return gs.atRow(&ix, 2, w, r, g, i) }, U, func() int { return ix.u(0) })
	}
	var vx exprs
	at(&vx, func(r, g, i int) int { return gs.atRow(&vx, 0, w, r, g, i) }, F, func() int { return vx.f(0) })

	return []Prim{
		rankPrim(c, in, rank, G, S, w),
		{Kind: PrimReduce, Shape: gs.shape(K, S), In: ixIn, Out: sel, Combine: OpAdd, Type: U, Expr: ix.e},
		{Kind: PrimReduce, Shape: gs.shape(K, S), In: []Operand{in, rank}, Out: val, Combine: OpAdd, Expr: vx.e},
	}
}

// decomposeExpertMatVec is a matvec per pair of the selection: pair j's row
// of the input against the sheet of the bank the selection names at j --
// over the input's int8 form where the format and the form allow, as a
// plain matvec runs, else the weights decoded -- and the bank's bias row
// for that expert added after where the op binds one. With no selection
// pair j reads sheet j.
func decomposeExpertMatVec(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 && len(o.In) != 2 || len(o.Out) != 1 || len(o.Weight) < 1 || len(o.Weight) > 2 {
		return nil, fmt.Errorf("an expert matvec of %d operands, %d weights", len(o.In), len(o.Weight))
	}
	w := o.Weight[0]
	E, P, K, rows := w.Sheets, pairsOf(o, c), w.K, w.Rows
	if E < 1 || len(o.In) == 1 && P != E || c.width(o.In[0]) != P*K || c.width(o.Out[0]) != P*rows {
		return nil, fmt.Errorf("an expert matvec of %d pairs of %d over %d", P, K, c.width(o.In[0]))
	}
	// A card's page space may hold more sheets than one bank's experts:
	// other blocks' pages share it (gpu expSpace).
	if n, ok := c.Paged[w.Role]; ok && n < 1 {
		return nil, fmt.Errorf("a bank of %d experts held in %d sheets", E, n)
	}
	wo, err := c.weight(w)
	if err != nil {
		return nil, err
	}
	out := c.value(o.Out[0])
	if len(o.Weight) == 2 {
		out = Operand{Kind: OperandScratch, Name: out.Name + ".unbiased", Temp: true}
	}
	var prims []Prim
	if c.matrix && len(o.In) == 2 && wo.Format != jlm.TypeF32 && groupedRows(c.Step.Rows*P, E, groupRows) <= groupSlack*c.Step.Rows*P {
		ps, err := expertGrouped(o, c, wo, out)
		if err != nil {
			return nil, err
		}
		prims = ps
	}
	if l, ok := jlm.Layout(wo.Format); ok && prims == nil {
		if ps, ok := expertInt8(o, c, wo, l, out); ok {
			prims = ps
		}
	}
	if prims == nil {
		p, err := expertDecoded(o, c, wo, out)
		if err != nil {
			return nil, err
		}
		prims = []Prim{p}
	}
	if len(o.Weight) == 2 {
		U := ir.U32
		R := c.Step.Rows
		var x exprs
		r, j, row := x.coord(0), x.coord(1), x.coord(2)
		in := []Operand{out}
		var f Facts
		sel := sheetAt(o, c, &x, &in, &f, 1, r, j)
		bias := Operand{Kind: OperandVector, Role: o.Weight[1].Role, Name: o.Weight[1].Role.String()}
		b := x.load(len(in), x.op(OpAdd, U, x.op(OpMul, U, sel, x.u(uint32(rows))), row))
		x.op(OpAdd, ir.F32, x.at(0, []int{R, P, rows}, r, j, row), b)
		if f.Extents == nil {
			f.Extents = map[int]int{}
		}
		f.Extents[len(in)] = E * rows
		prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, P, rows}, In: append(in, bias),
			Out: c.value(o.Out[0]), Expr: x.e, Facts: f})
	}
	return prims, nil
}

// pairStride is how far apart in the input two pairs' rows are: a row each
// for an expert matvec, none for a row-selected matvec, whose pairs all read
// the one input row.
func pairStride(o graph.Op) int {
	if o.Kind == graph.OpMatVec {
		return 0
	}
	return o.Weight[0].K
}

// decomposeMatVecRows is a matvec over the rows its selection names: pair
// j the selected row of the matrix against the input, the selection bounded
// by the matrix. Over Q8_0 it is the plain matvec's form at those rows;
// over any other format the matrix is read by expert matvec's decode, its
// sheets the matrix's rows. A bias is added after, each pair its selected
// row's element (decomposeRowsBiased).
func decomposeMatVecRows(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.Weight) == 2 && len(o.In) == 2 && len(o.Out) == 1 {
		return decomposeRowsBiased(o, c)
	}
	if len(o.Weight) != 1 || len(o.In) != 2 || len(o.Out) != 1 || c.width(o.Out[0]) != c.width(o.In[1]) {
		return nil, fmt.Errorf("a row-selected matvec of %d weights over %d operands", len(o.Weight), len(o.In))
	}
	w := o.Weight[0]
	if c.width(o.In[0]) != w.K {
		return nil, fmt.Errorf("a row-selected matvec of %d over a row of %d", w.K, c.width(o.In[0]))
	}
	rows := o
	rows.Weight = []graph.Binding{w}
	rows.Weight[0].Sheets, rows.Weight[0].Rows = w.Rows, 1
	wo, err := c.weight(w)
	if err != nil {
		return nil, err
	}
	if wo.Format == jlm.TypeQ8 && c.Int8 != nil && c.Graph.Values[o.In[0]].Elem != graph.ElemI8 && w.K%q8Block == 0 {
		// The plain matvec's Q8_0 form, at the selected rows.
		return decomposeMatVecQ8(o, c, wo)
	}
	out := c.value(o.Out[0])
	if l, ok := jlm.Layout(wo.Format); ok {
		if ps, ok := expertInt8(rows, c, wo, l, out); ok {
			return ps, nil
		}
	}
	p, err := expertDecoded(rows, c, wo, out)
	if err != nil {
		return nil, err
	}
	return []Prim{p}, nil
}

// decomposeRowsBiased is a row-selected matvec with a bias: the product, then
// each pair plus the bias's element at its selected row, the selection
// bounded by the matrix as the product's is.
func decomposeRowsBiased(o graph.Op, c *Context) ([]Prim, error) {
	b := o.Weight[1]
	if f := c.Formats[b.Role]; f != jlm.TypeF32 {
		return nil, fmt.Errorf("a bias %s stored as %s", b.Role, f)
	}
	inner := o
	inner.Weight = o.Weight[:1]
	prims, err := decomposeMatVecRows(inner, c)
	if err != nil {
		return nil, err
	}
	out := c.value(o.Out[0])
	raw := Operand{Kind: OperandScratch, Name: out.Name + ".raw"}
	for i := range prims {
		if prims[i].Out == out {
			prims[i].Out = raw
		}
	}
	sh := c.rows(o.Out[0])
	V := o.Weight[0].Rows
	var x exprs
	r, j := x.coord(0), x.coord(1)
	id := x.op(OpMin, ir.U32, x.at(1, sh, r, j), x.u(uint32(V-1)))
	x.op(OpAdd, ir.F32, x.at(0, sh, r, j), x.load(2, id))
	bias := Operand{Kind: OperandVector, Role: b.Role, Name: b.Role.String()}
	return append(prims, Prim{Kind: PrimMap, Shape: sh, In: []Operand{raw, c.value(o.In[1]), bias}, Out: out, Expr: x.e,
		Facts: Facts{Extents: map[int]int{2: V}}}), nil
}

// sheetRow is the packed weight a pair reads and the row of it: the pair's
// sheet of a bank, its row the coordinate's, or for a row-selected matvec
// the one matrix of the bank's sheets as rows, its row the selection's.
func sheetRow(o graph.Op, x *exprs, wo Operand, l jlm.TypeLayout, in *[]Operand, facts *Facts, sheet, sheets, stride, row int) (p *packed, rows, at int) {
	w := o.Weight[0]
	if pairStride(o) == 0 {
		return packedOperands(x, wo, l, w.Sheets, w.K, in, facts), w.Sheets, sheet
	}
	p = packedOperands(x, wo, l, w.Rows, w.K, in, facts)
	p.bank(sheet, sheets, stride)
	return p, w.Rows, row
}

// tableExperts is the step's table of a bank held in pages: a word an
// expert, the sheet of the held bank that holds it.

// pageOf is the sheet of o's bank that holds expert sheet, and how many
// sheets the bank holds: where the call site holds the bank in pages
// (Context.Paged), the expert's word of the step's table, bounded by the
// sheets held, which it appends to in; else the expert's own sheet of the
// whole bank.
func pageOf(o graph.Op, c *Context, x *exprs, in *[]Operand, f *Facts, sheet int) (slot, sheets int) {
	w := o.Weight[0]
	n, ok := c.Paged[w.Role]
	if !ok {
		return sheet, w.Sheets
	}
	at := len(*in)
	*in = append(*in, TableExperts.op())
	if f.Extents == nil {
		f.Extents = map[int]int{}
	}
	f.Extents[at] = w.Sheets
	return x.op(OpMin, ir.U32, x.load(at, sheet), x.u(uint32(n-1))), n
}

// pairsOf is how many pairs an expert matvec runs: its selection's width,
// or with none its bank's sheets.
func pairsOf(o graph.Op, c *Context) int {
	if len(o.In) == 1 {
		return o.Weight[0].Sheets
	}
	return c.width(o.In[1])
}

// sheetAt is the sheet pair j of row r reads: the selection's word, which
// it appends to in as operand at, bounded by the bank, or with no selection
// j itself.
func sheetAt(o graph.Op, c *Context, x *exprs, in *[]Operand, f *Facts, at, r, j int) int {
	if len(o.In) == 1 {
		return j
	}
	*in = append(*in, c.value(o.In[1]))
	P, E := c.width(o.In[1]), o.Weight[0].Sheets
	if f.Extents == nil {
		f.Extents = map[int]int{}
	}
	f.Extents[at] = c.Step.Rows * P
	return x.op(OpMin, ir.U32, x.at(at, []int{c.Step.Rows, P}, r, j), x.u(uint32(E-1)))
}

// expertDecoded is each pair's sum over K of its sheet's weights, decoded,
// times the pair's input.
func expertDecoded(o graph.Op, c *Context, wo Operand, out Operand) (Prim, error) {
	w := o.Weight[0]
	P, K, rows := pairsOf(o, c), w.K, w.Rows
	U := ir.U32
	R := c.Step.Rows
	var x exprs
	r, j, row, col := x.coord(0), x.coord(1), x.coord(2), x.coord(3)
	in := []Operand{c.value(o.In[0])}
	stride := pairStride(o)
	W := (P-1)*stride + K
	facts := Facts{Extents: map[int]int{0: R * W}}
	sel, held := pageOf(o, c, &x, &in, &facts, sheetAt(o, c, &x, &in, &facts, 1, r, j))
	// The input read as the row its producer writes and its other readers
	// see, pair j's K from j*stride.
	xv := x.at(0, []int{R, W}, r, x.op(OpAdd, U, x.op(OpMul, U, j, x.u(uint32(stride))), col))
	wv, err := expertWeight(o, c, wo, &x, &in, &facts, sel, held, row, col)
	if err != nil {
		return Prim{}, err
	}
	x.op(OpMul, ir.F32, wv, xv)
	return Prim{Kind: PrimReduce, Shape: []int{R, P, rows, K}, In: in, Out: out, Combine: OpAdd, Expr: x.e, Facts: facts}, nil
}

// expertWeight is element col of row row of the sheet sel of o's bank,
// decoded, of a bank held in held sheets.
func expertWeight(o graph.Op, c *Context, wo Operand, x *exprs, inp *[]Operand, facts *Facts, sel, held, row, col int) (int, error) {
	w := o.Weight[0]
	K, rows := w.K, w.Rows
	U := ir.U32
	in := *inp
	defer func() { *inp = in }()
	var wv int
	if st := c.Strides[w.Role]; jlm.VerbatimRows(wo.Format) && st > 0 && pairStride(o) != 0 {
		// Each sheet stride words from the last: the sheet's rows read
		// from its own start.
		words, err := jlm.VerbatimWords(wo.Format, rows, K)
		if err != nil {
			return 0, err
		}
		p := &packed{x: x, in: &in, facts: facts, codes: -1, sheet: sel, stride: st, planes: [3]int{len(in), -1, -1}}
		facts.Extents[len(in)] = (held-1)*st + words
		in = append(in, wo)
		wv = jlm.DecodeVerbatim[int](p, wo.Format, K, row, col)
	} else if jlm.VerbatimRows(wo.Format) {
		v, err := weightElement(x, wo, held*rows, K, &in, facts, x.op(OpAdd, U, x.op(OpMul, U, sel, x.u(uint32(rows))), row), col)
		if err != nil {
			return 0, err
		}
		wv = v
	} else {
		l, ok := jlm.Layout(wo.Format)
		if !ok || K%(l.Sub*l.SuperSub) != 0 {
			return 0, fmt.Errorf("no reading rules for a bank of rows of %d", K)
		}
		p, dr, dw := sheetRow(o, x, wo, l, &in, facts, sel, held, c.Strides[w.Role], row)
		wv = jlm.DecodeElement[int](p, l, dr, dw, col)
	}
	return wv, nil
}

// groupRows is the rows a run of one expert's pairs is padded to where a
// step's pairs are grouped by expert: a workgroup of the matrix unit's
// rows (Matrix.Rows) at most this many, the rows of each block of it read
// one expert's weight.
const groupRows = 64

// groupFor is the rows a run of one expert's pairs is padded to at a step
// of q pairs over e experts: the power of two at or above the pairs an
// expert averages, at least the unit's tile rows (tm) and at most
// groupRows. Every block reads its expert's weight whole, so a run cut in
// blocks narrower than its pairs reads it once a block; a run padded past
// its pairs multiplies the padding. A mixture of many experts at a
// prompt's rows (512 of them at 512 rows, ten pairs a row) averages ten
// pairs an expert: padded to 64, the unit ran six rows of padding for
// every pair.
func groupFor(q, e, tm int) int {
	g := max(tm, 1)
	for g < groupRows && g*e < q {
		g *= 2
	}
	return min(g, groupRows)
}

// groupedRows is the grouped rows a step of q pairs over e experts reserves
// in runs padded to g: the pairs, and each run they can reach padded to g,
// rounded to it.
func groupedRows(q, e, g int) int {
	return (q + min(q, e)*(g-1) + g - 1) / g * g
}

// groupSlack is how many grouped rows a pair may cost before the grouped
// form gives way to the per-pair one: the matrix unit runs a padded row for
// less than the pair form runs a pair, but not for a fraction of it. A
// choice of this code, not a measured rate, priced at runs of groupRows
// whatever runs the grouping pads to (groupFor).
const groupSlack = 16

// rankBlock is the pairs a block of a grouping's ranks counts its experts
// over.
const rankBlock = 64

// expertGrouped is an expert matvec over a step of rows the device's matrix
// unit runs (Context.matrix), the step's live pairs grouped by the expert
// their selection names: each expert's count of them; each expert's run's
// start, the runs in expert order, each padded to groupRows; each pair's
// rank among its expert's before it; the table of the runs' pairs, a pair
// at its run's start plus its rank; each block of groupRows grouped rows'
// expert, a block past the runs the last run's; the projection of the
// grouped rows, row p of a block the block's run's pair at p, or its last
// where p is past them, against its expert's sheet -- a weight of the
// block alone, which the matrix unit takes; and each pair's outputs read
// from its grouped row, its run's start plus its rank. A pair of a row past
// the call's is in no run.
func expertGrouped(o graph.Op, c *Context, wo Operand, out Operand) ([]Prim, error) {
	w := o.Weight[0]
	E, P, K, rows := w.Sheets, pairsOf(o, c), w.K, w.Rows
	R := c.Step.Rows
	Q := R * P
	G := groupFor(Q, E, c.tileRows)
	most := groupedRows(Q, E, G)
	stride := pairStride(o)
	W := (P-1)*stride + K
	U, F := ir.U32, ir.F32
	name := c.value(o.Out[0]).Name
	sel := c.value(o.In[1])
	sel.Elem = U
	// The grouping is the selection's, of its experts, pairs and rows: the
	// projections the selection routes read one.
	of := fmt.Sprintf("%s.group%dx%dx%d", sel.Name, E, P, R)
	word := func(n string) Operand {
		return Operand{Kind: OperandScratch, Name: of + "." + n, Elem: U}
	}
	count, start, rank, table, block := word("count"), word("start"), word("rank"), word("table"), word("block")
	blockCount, blockStart := word("blockcount"), word("blockstart")
	grouped := Operand{Kind: OperandScratch, Name: name + ".grouped", Temp: true}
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
	// pairOf is grouped row p's pair: inputs at, at+1, at+2 and at+3 the
	// blocks' experts, the runs' starts, the counts and the table.
	pairOf := func(x *exprs, p, at int) int {
		b := x.op(OpShr, U, p, x.u(uint32(bitsOf(G))))
		e := x.load(at, b)
		end := x.op(OpSub, U, x.op(OpAdd, U, x.load(at+1, e), x.load(at+2, e)), x.u(1))
		used := x.op(OpSub, U, x.op(OpShr, U, x.load(at+1, x.u(uint32(E))), x.u(uint32(bitsOf(G)))), x.u(1))
		q := x.op(OpAdd, U, x.op(OpShl, U, x.op(OpMin, U, b, used), x.u(uint32(bitsOf(G)))), x.op(OpAnd, U, p, x.u(uint32(G-1))))
		return x.load(at+3, x.op(OpMin, U, q, end))
	}
	grouping := func(at int, f *Facts) {
		maps.Copy(f.Extents, map[int]int{at: most / G, at + 1: E + 1, at + 2: E, at + 3: most + 1})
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
	{
		var x exprs
		p, row, col := x.coord(0), x.coord(1), x.coord(2)
		in := []Operand{c.value(o.In[0]), block, start, count, table}
		facts := Facts{Extents: map[int]int{0: R * W}, Whole: true}
		grouping(1, &facts)
		s := pairOf(&x, p, 1)
		r, j := x.op(OpDiv, U, s, x.u(uint32(P))), x.op(OpRem, U, s, x.u(uint32(P)))
		// A pair's row read as a row of pairs; a tile of a row a pair's
		// width, as the row itself.
		var xv int
		if t := c.producer(o.In[0]); t != nil && t.Kind == graph.OpTile && t.Attr.Span == K && stride == K && c.width(t.In[0]) == K {
			in[0], facts.Extents[0] = c.value(t.In[0]), R*K
			xv = x.at(0, []int{R, K}, r, col)
		} else if stride == K && W == P*K {
			xv = x.at(0, []int{R * P, K}, s, col)
		} else {
			xv = x.at(0, []int{R, W}, r, x.op(OpAdd, U, x.op(OpMul, U, j, x.u(uint32(stride))), col))
		}
		e := x.load(1, x.op(OpShr, U, p, x.u(uint32(bitsOf(G)))))
		sheet, held := pageOf(o, c, &x, &in, &facts, e)
		wv, err := expertWeight(o, c, wo, &x, &in, &facts, sheet, held, row, col)
		if err != nil {
			return nil, err
		}
		x.op(OpMul, F, wv, xv)
		// The runs' rows are the live ones: a block past them is read as
		// the last run's block by the scatter.
		var live exprs
		live.load(2, live.u(uint32(E)))
		facts.Rows = live.e
		prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{most, rows, K}, In: in, Out: grouped, Combine: OpAdd, Expr: x.e, Facts: facts})
	}
	{
		var x exprs
		r, c1 := x.coord(0), x.coord(1)
		j, row := x.op(OpDiv, U, c1, x.u(uint32(rows))), x.op(OpRem, U, c1, x.u(uint32(rows)))
		s := x.op(OpAdd, U, x.op(OpMul, U, r, x.u(uint32(P))), j)
		e := x.op(OpMin, U, x.load(3, s), x.u(uint32(E-1)))
		at := x.op(OpMin, U, x.op(OpAdd, U, x.load(1, e), x.load(2, s)), x.u(uint32(most-1)))
		x.at(0, []int{most, rows}, at, row)
		prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, P * rows}, In: []Operand{grouped, start, rank, sel}, Out: out, Expr: x.e,
			Facts: Facts{Extents: map[int]int{0: most * rows, 1: E + 1, 2: Q, 3: Q}}})
	}
	return prims, nil
}

// expertInt8 is decomposeMatVecInt8 a pair at a time: pair j's slice of the
// input's int8 form against the codes of the sheet the selection names.
func expertInt8(o graph.Op, c *Context, wo Operand, l jlm.TypeLayout, out Operand) (prims []Prim, ok bool) {
	w, q, v := o.Weight[0], c.Int8, o.In[0]
	// A grid type keeps its activations f32: its 1- to 3-bit weights amplify
	// the int8 rounding of a row into the logits.
	if q == nil || l.Grid != nil || q.Word != 4 || l.Sub%q.Sums != 0 || w.K%(l.Sub*l.SuperSub) != 0 {
		return nil, false
	}
	win := c.window(v)
	if win%l.Sub != 0 || w.K%win != 0 {
		return nil, false
	}
	if !c.formed[v] {
		c.formed[v] = true
		prims = c.int8(v)
	}
	U, I, F := ir.U32, ir.I32, ir.F32
	P, R, rows, K := pairsOf(o, c), c.Step.Rows, w.Rows, w.K
	stride := pairStride(o)
	W := (P-1)*stride + K
	win = c.slot(v)
	nsub, nwd, nw, ns := K/l.Sub, W/q.Word, W/win, W/q.Sums
	x := c.value(v)
	words := Operand{Kind: OperandScratch, Name: x.Name + ".q8a", Elem: U}
	scales := Operand{Kind: OperandScratch, Name: x.Name + ".q8x"}
	dot := Operand{Kind: OperandScratch, Name: c.value(o.Out[0]).Name + ".dot", Elem: I, Temp: true}

	var d exprs
	r, j, row, s, t := d.coord(0), d.coord(1), d.coord(2), d.coord(3), d.coord(4)
	in := []Operand{words}
	facts := Facts{Extents: map[int]int{0: R * nwd}}
	sheet, held := pageOf(o, c, &d, &in, &facts, sheetAt(o, c, &d, &in, &facts, 1, r, j))
	p, dr, dw := sheetRow(o, &d, wo, l, &in, &facts, sheet, held, c.Strides[w.Role], row)
	at := func(col int) int { return d.op(OpAdd, U, d.op(OpMul, U, j, d.u(uint32(stride))), col) }
	per := l.Sub
	if l.WordCodes() {
		per = l.Sub / 4
		col := d.op(OpAdd, U, d.op(OpMul, U, s, d.u(uint32(l.Sub))), d.op(OpMul, U, t, d.u(4)))
		p.byteTable = c.byteTable
		wq, _ := jlm.DecodeWord[int](p, l, dr, dw, col)
		wcol := d.op(OpShr, U, at(col), d.u(2))
		if stride%4 == 0 {
			wcol = d.op(OpAdd, U, d.op(OpShr, U, at(d.op(OpMul, U, s, d.u(uint32(l.Sub)))), d.u(2)), t)
		}
		xw := d.load(0, d.op(OpAdd, U, d.op(OpMul, U, r, d.u(uint32(nwd))), wcol))
		d.add(Expr{Op: OpDot4, Type: I, A: wq, B: xw, C: d.i(0)})
	} else {
		col := d.op(OpAdd, U, d.op(OpMul, U, s, d.u(uint32(l.Sub))), t)
		code, _, _ := jlm.DecodeParts[int](p, l, dr, dw, col)
		xw := d.load(0, d.op(OpAdd, U, d.op(OpMul, U, r, d.u(uint32(nwd))), d.op(OpShr, U, at(col), d.u(2))))
		xb := d.op(OpAnd, U, d.op(OpShr, U, xw, d.op(OpMul, U, d.op(OpAnd, U, col, d.u(3)), d.u(8))), d.u(0xff))
		xc := d.op(OpSub, U, d.op(OpXor, U, xb, d.u(0x80)), d.u(0x80))
		d.op(OpMul, I, d.un(OpBitcast, I, code), d.un(OpBitcast, I, xc))
	}
	prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, P, rows, nsub, per}, In: in, Out: dot, Combine: OpAdd, Type: I,
		Expr: d.e, Facts: facts})

	var e exprs
	er, ej, erow, es := e.coord(0), e.coord(1), e.coord(2), e.coord(3)
	ein := []Operand{dot, scales}
	efacts := Facts{Extents: map[int]int{0: R * P * rows * nsub, 1: R * (nw + ns)}}
	esheet, eheld := pageOf(o, c, &e, &ein, &efacts, sheetAt(o, c, &e, &ein, &efacts, 2, er, ej))
	ep, edr, edw := sheetRow(o, &e, wo, l, &ein, &efacts, esheet, eheld, c.Strides[w.Role], erow)
	first := e.op(OpMul, U, es, e.u(uint32(l.Sub)))
	_, scale, bias := jlm.DecodeParts[int](ep, l, edr, edw, first)
	df := e.un(OpCvtF32, F, e.at(0, []int{R, P, rows, nsub}, er, ej, erow, es))
	col := e.op(OpAdd, U, e.op(OpMul, U, ej, e.u(uint32(stride))), first)
	xs := e.load(1, e.op(OpAdd, U, e.op(OpMul, U, er, e.u(uint32(nw+ns))), e.op(OpDiv, U, col, e.u(uint32(win)))))
	sumAt := e.op(OpAdd, U, e.u(uint32(nw)), e.op(OpAdd, U, e.op(OpMul, U, er, e.u(uint32(nw+ns))), e.op(OpDiv, U, col, e.u(uint32(q.Sums)))))
	csum := e.load(1, sumAt)
	for k := 1; k < l.Sub/q.Sums; k++ {
		csum = e.op(OpAdd, F, csum, e.load(1, e.op(OpAdd, U, sumAt, e.u(uint32(k)))))
	}
	e.op(OpMul, F, xs, e.op(OpSub, F, e.op(OpMul, F, scale, df), e.op(OpMul, F, bias, csum)))
	return append(prims, Prim{Kind: PrimReduce, Shape: []int{R, P, rows, nsub}, In: ein, Out: out, Combine: OpAdd,
		Expr: e.e, Facts: efacts}), true
}

// decomposeRank is each element's place among its group, largest first,
// equal values to the lower index: how many of the group come before it.
func decomposeRank(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 {
		return nil, fmt.Errorf("a rank of %d operands", len(o.In))
	}
	_, G, S, err := c.groups(o.In[0], o.Attr.Span)
	if err != nil {
		return nil, err
	}
	out := c.value(o.Out[0])
	out.Elem = ir.U32
	return []Prim{rankPrim(c, c.value(o.In[0]), out, G, S, G*S)}, nil
}

// rankPrim is element i's count of the j of its group with x_i < x_j, or
// x_j == x_i and j < i.
func rankPrim(c *Context, in, out Operand, G, S, w int) Prim {
	I := out.Elem
	if I == 0 {
		I = ir.I32
	}
	one, zero := func(x *exprs) int { return x.add(Expr{Op: OpConst, Type: I, Imm: 1}) }, func(x *exprs) int { return x.add(Expr{Op: OpConst, Type: I}) }
	gs := grouped{c.Step.Rows, G, S}
	var rk exprs
	r, g, ij := gs.coords(&rk, 2)
	i, j := ij[0], ij[1]
	xi, xj := gs.atRow(&rk, 0, w, r, g, i), gs.atRow(&rk, 0, w, r, g, j)
	before := rk.sel(I, rk.op(OpLess, ir.Pred, j, i), one(&rk), zero(&rk))
	rk.sel(I, rk.op(OpLess, ir.Pred, xi, xj), one(&rk), rk.sel(I, rk.op(OpLess, ir.Pred, xj, xi), zero(&rk), before))
	return Prim{Kind: PrimReduce, Shape: gs.shape(S, S), In: []Operand{in}, Out: out, Combine: OpAdd, Type: I, Expr: rk.e}
}

// grouped is a row seen as G groups of S, the group axis left out where
// there is one group: a value of one group keeps the [rows][width] its
// producer and its other readers see it at.
type grouped struct{ R, G, S int }

// shape is the rows, the group where there are several, then more.
func (g grouped) shape(more ...int) []int {
	if g.G == 1 {
		return append([]int{g.R}, more...)
	}
	return append([]int{g.R, g.G}, more...)
}

// coords is a primitive of g.shape's coordinates: the row's, the group's (a
// constant 0 where there is one group), and the n after them.
func (g grouped) coords(x *exprs, n int) (r, grp int, rest []int) {
	r, at := x.coord(0), 1
	if g.G == 1 {
		grp = x.u(0)
	} else {
		grp, at = x.coord(1), 2
	}
	for k := range n {
		rest = append(rest, x.coord(at+k))
	}
	return r, grp, rest
}

// at reads operand j, a row of g's groups, at element i of group grp.
func (g grouped) at(x *exprs, j, r, grp, i int) int {
	if g.G == 1 {
		return x.at(j, []int{g.R, g.S}, r, i)
	}
	return x.at(j, []int{g.R, g.G, g.S}, r, grp, i)
}

// atRow is at for an operand whose rows are w wide.
func (g grouped) atRow(x *exprs, j, w, r, grp, i int) int {
	if w == g.G*g.S {
		return g.at(x, j, r, grp, i)
	}
	return x.at(j, []int{g.R, w}, r, x.op(OpAdd, ir.U32, x.op(OpMul, ir.U32, grp, x.u(uint32(g.S))), i))
}

// decomposeClamp is the input held to [-Bound, Bound], or to the bounds
// table's pair at Offset.
func decomposeClamp(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) > 1 {
		return nil, fmt.Errorf("a clamp of %d operands", len(o.In))
	}
	F := ir.F32
	sh := c.rows(o.Out[0])
	var x exprs
	v := x.at(0, sh, x.coord(0), x.coord(1))
	in := []Operand{c.value(o.In[0])}
	lo, hi := x.f(float32(-o.Attr.Bound)), x.f(float32(o.Attr.Bound))
	if len(o.Weight) == 1 {
		in = append(in, Operand{Kind: OperandVector, Role: o.Weight[0].Role, Name: o.Weight[0].Role.String()})
		lo, hi = x.load(1, x.u(uint32(o.Attr.Offset))), x.load(1, x.u(uint32(o.Attr.Offset+1)))
	}
	x.op(OpMax, F, x.op(OpMin, F, v, hi), lo)
	p := Prim{Kind: PrimMap, Shape: sh, In: in, Out: c.value(o.Out[0]), Expr: x.e}
	if len(o.Weight) == 1 {
		p.Facts.Extents = map[int]int{1: o.Weight[0].K}
	}
	return []Prim{p}, nil
}

// convWindow is where a state convolution keeps its window: a slot of
// "rec.conv", the window alone, or where the op reads the recurrent state,
// Offset floats into a slot of "rec.state" of Span floats (a recurrent
// block's tail past its rule's state).
type convWindow struct {
	in, out Operand
	// keep is the table a step that keeps its rows' windows stores them to
	// (graph.Attrs.Keeps), a slot a row's entry.
	keep        Operand
	stride, off int
	extent      int
}

// stateConvWindow is o's window of w floats a slot.
func stateConvWindow(o graph.Op, w int) (convWindow, error) {
	if len(o.Reads) == 1 && o.Reads[0].State == graph.StateRecState {
		a := &o.Attr
		if a.Offset < 0 || a.Span < a.Offset+w {
			return convWindow{}, fmt.Errorf("a state convolution's window of %d at %d of a state slot of %d", w, a.Offset, a.Span)
		}
		return convWindow{in: TableRecState.op(), out: TableRecStateOut.op(), keep: TableRecKeep.op(), stride: a.Span, off: a.Offset,
			extent: a.Offset + w}, nil
	}
	return convWindow{in: TableRecConv.op(), out: TableRecConvOut.op(), keep: TableRecConvKeep.op(), stride: w, extent: w}, nil
}

// slot is the window's first element in the slot the step's descriptor
// (operand j) names at word w.
func (cw convWindow) slot(x *exprs, j, w int) int {
	return x.op(OpAdd, ir.U32, x.recSlot(j, w, cw.stride), x.u(uint32(cw.off)))
}

// rowTapGroup is the channels sharing one group of a state convolution's
// per-row taps (In[1]: each row's groups' Taps taps side by side, in the
// static taps' order), 0 where the op has none.
func rowTapGroup(o graph.Op, c *Context, C, T int) (int, error) {
	if len(o.In) < 2 {
		return 0, nil
	}
	w := c.width(o.In[1])
	if w < T || w%T != 0 || C%(w/T) != 0 {
		return 0, fmt.Errorf("per-row taps %d wide for %d taps over %d channels", w, T, C)
	}
	return C / (w / T), nil
}

// rowTap is tap t of channel ch at row r: the static tap v plus the row's
// tap t of the channel's group (operand 3), where the op has per-row taps.
func rowTap(x *exprs, v, gw, R, C, T, r, ch, t int) int {
	if gw == 0 {
		return v
	}
	U := ir.U32
	at := x.op(OpAdd, U, x.op(OpMul, U, x.op(OpDiv, U, ch, x.u(uint32(gw))), x.u(uint32(T))), x.u(uint32(t)))
	return x.op(OpAdd, ir.F32, v, x.at(3, []int{R, C / gw * T}, r, at))
}

// decomposeStateConv is a causal depthwise convolution over the part's
// window state (Taps-1 rows of the channels, Dil times as many where the
// taps are dilated): each channel's row and window against its taps, the
// newest tap the row's, tap t the window's row (Taps-1-t)*Dil back; then
// the window less its oldest row and with the row, into a scratch row and
// to the slot written, so no kernel reads the window while writing it.
func decomposeStateConv(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) < 1 || len(o.In) > 2 || len(o.Out) != 1 || len(o.Weight) != 1 || c.Step.Rows < 1 {
		return nil, fmt.Errorf("a state convolution of %d operands over %d rows", len(o.In), c.Step.Rows)
	}
	if c.Step.Rows > 1 || o.Attr.Keeps {
		return stateConvRuns(o, c)
	}
	U, F := ir.U32, ir.F32
	C, T := c.width(o.In[0]), o.Attr.Taps
	if T < 2 || o.Weight[0].K != T || o.Weight[0].Rows != C {
		return nil, fmt.Errorf("a state convolution of %d taps over %d channels", T, C)
	}
	gw, err := rowTapGroup(o, c, C, T)
	if err != nil {
		return nil, err
	}
	wo, err := c.weight(o.Weight[0])
	if err != nil {
		return nil, err
	}
	if !jlm.Verbatim(wo.Format) {
		return nil, fmt.Errorf("a state convolution over %s taps", wo.Format)
	}
	D := max(1, o.Attr.Dil)
	H := (T - 1) * D
	W := H * C
	cw, err := stateConvWindow(o, W)
	if err != nil {
		return nil, err
	}
	next := Operand{Kind: OperandScratch, Name: c.value(o.Out[0]).Name + ".window"}
	in := c.value(o.In[0])

	var x exprs
	ch := x.coord(1)
	tapIn := []Operand{in, cw.in, TableRecRows.op()}
	if gw > 0 {
		tapIn = append(tapIn, c.value(o.In[1]))
	}
	facts := Facts{Extents: map[int]int{1: cw.extent, 2: 3}}
	tap := func(t int) int {
		v, _ := weightElement(&x, wo, C, T, &tapIn, &facts, ch, x.u(uint32(t)))
		return rowTap(&x, v, gw, 1, C, T, x.coord(0), ch, t)
	}
	base := cw.slot(&x, 2, 1)
	acc := x.op(OpMul, F, x.at(0, []int{1, C}, x.coord(0), ch), tap(T-1))
	for t := 0; t < T-1; t++ {
		row := H - (T-1-t)*D
		acc = x.op(OpAdd, F, acc, x.op(OpMul, F, x.load(1, x.op(OpAdd, U, base, x.op(OpAdd, U, x.u(uint32(row*C)), ch))), tap(t)))
	}

	// The window less its oldest row, then the row after it.
	var n exprs
	nt, nc := n.coord(0), n.coord(1)
	nix := n.op(OpAdd, U, n.op(OpMul, U, nt, n.u(uint32(C))), nc)
	n.load(0, n.op(OpAdd, U, cw.slot(&n, 1, 1), n.op(OpAdd, U, nix, n.u(uint32(C)))))
	var m exprs
	mix := m.op(OpAdd, U, m.u(uint32((H-1)*C)), m.coord(1))
	mv := m.at(0, []int{1, C}, m.coord(0), m.coord(1))

	var k exprs
	kt, kc := k.coord(0), k.coord(1)
	ix := k.op(OpAdd, U, k.op(OpMul, U, kt, k.u(uint32(C))), kc)
	v := k.load(0, ix)
	to := k.op(OpAdd, U, cw.slot(&k, 1, 2), ix)
	ps := []Prim{{Kind: PrimMap, Shape: []int{1, C}, In: tapIn, Out: c.value(o.Out[0]), Expr: x.e, Facts: facts}}
	if H > 1 {
		ps = append(ps, Prim{Kind: PrimMap, Shape: []int{H - 1, C}, In: []Operand{cw.in, TableRecRows.op()}, Expr: n.e,
			Facts: Facts{Extents: map[int]int{0: cw.extent, 1: 3}}, Stores: []PrimStore{{Out: next, Index: nix, Value: len(n.e) - 1, Extent: W}}})
	}
	return append(ps,
		Prim{Kind: PrimMap, Shape: []int{1, C}, In: []Operand{in}, Expr: m.e, Stores: []PrimStore{{Out: next, Index: mix, Value: mv, Extent: W}}},
		Prim{Kind: PrimMap, Shape: []int{H, C}, In: []Operand{next, TableRecRows.op()}, Expr: k.e, Facts: Facts{Extents: map[int]int{0: W, 1: 3}},
			Stores: []PrimStore{{Out: cw.out, Index: to, Value: v, Extent: cw.extent}}},
	), nil
}

// stateConvRuns is the causal convolution over a step of several rows, each
// row in its run (a sequence's rows of the step, in order, the run
// descriptor's): a row's window is its run's window state (the run's slot
// read) followed by the run's rows before it, the taps in order. Then each
// run's window after its last row -- the newest (Taps-1)*Dil of its state
// and its rows -- to its slot written. A row or run past the step's live
// count is the last live one's, as every row op of the step repeats it.
func stateConvRuns(o graph.Op, c *Context) ([]Prim, error) {
	U, F := ir.U32, ir.F32
	R, C, T := c.Step.Rows, c.width(o.In[0]), o.Attr.Taps
	if T < 2 || o.Weight[0].K != T || o.Weight[0].Rows != C {
		return nil, fmt.Errorf("a state convolution of %d taps over %d channels", T, C)
	}
	gw, err := rowTapGroup(o, c, C, T)
	if err != nil {
		return nil, err
	}
	wo, err := c.weight(o.Weight[0])
	if err != nil {
		return nil, err
	}
	if !jlm.Verbatim(wo.Format) {
		return nil, fmt.Errorf("a state convolution over %s taps", wo.Format)
	}
	src := c.value(o.In[0])
	D := max(1, o.Attr.Dil)
	H := (T - 1) * D
	W := H * C
	cw, err := stateConvWindow(o, W)
	if err != nil {
		return nil, err
	}
	const desc = 2
	// word is the descriptor's word at a+b*n; the n and run are the step's
	// live rows and a run clamped to them.
	type at struct{ n, run, start, count int }
	runOf := func(x *exprs, j int) at {
		n := x.load(desc, x.u(0))
		j = x.op(OpMin, U, j, x.op(OpSub, U, x.op(OpMax, U, n, x.u(1)), x.u(1)))
		word := func(a, b, j int) int {
			return x.load(desc, x.op(OpAdd, U, x.op(OpAdd, U, x.u(uint32(a)), x.op(OpMul, U, n, x.u(uint32(b)))), j))
		}
		twoJ := x.op(OpAdd, U, j, j)
		return at{n: n, run: j, start: word(1, 2, twoJ), count: word(2, 2, twoJ)}
	}
	slot := func(x *exprs, a at, w int) int {
		s := x.load(desc, x.op(OpAdd, U, x.op(OpAdd, U, a.run, a.run), x.u(uint32(w))))
		return x.op(OpAdd, U, x.op(OpMul, U, s, x.u(uint32(cw.stride))), x.u(uint32(cw.off)))
	}
	// order is the order list's entry e.
	order := func(x *exprs, a at, e int) int {
		return x.load(desc, x.op(OpAdd, U, x.op(OpAdd, U, x.u(1), x.op(OpMul, U, a.n, x.u(4))), e))
	}
	// byPlace is the order list's entry of place p of a's sequence (its
	// run's start where p is the state's), for a p made with no difference
	// of two words; byEntry is the same of the place counted from the
	// list's head, a's start plus p, so the entry is clamped against the
	// start rather than offset from it.
	byPlace := func(x *exprs, a at, p int) int {
		return x.op(OpAdd, U, a.start, x.op(OpSub, U, x.op(OpMax, U, p, x.u(uint32(H))), x.u(uint32(H))))
	}
	byEntry := func(x *exprs, a at, abs int) int {
		return x.op(OpSub, U, x.op(OpMax, U, abs, x.op(OpAdd, U, a.start, x.u(uint32(H)))), x.u(uint32(H)))
	}
	// value is the run's window state and rows as one sequence at place p
	// (p < H the state's row p, else the run's row p-H), e the row's entry
	// (byPlace or byEntry).
	value := func(x *exprs, a at, p, e, ch int) int {
		held := x.op(OpLess, ir.Pred, p, x.u(uint32(H)))
		row := order(x, a, e)
		st := x.load(1, x.op(OpAdd, U, slot(x, a, 1), x.op(OpAdd, U, x.op(OpMul, U, x.sel(U, held, p, x.u(0)), x.u(uint32(C))), ch)))
		return x.sel(F, held, st, x.at(0, []int{R, C}, row, ch))
	}
	ext := map[int]int{1: cw.extent, desc: RunDescWords(R)}

	var x exprs
	r, ch := x.coord(0), x.coord(1)
	tapIn := []Operand{src, cw.in, TableRecRows.op()}
	if gw > 0 {
		tapIn = append(tapIn, c.value(o.In[1]))
	}
	facts := Facts{Extents: maps.Clone(ext)}
	n := x.load(desc, x.u(0))
	rr := x.op(OpMin, U, r, x.op(OpSub, U, x.op(OpMax, U, n, x.u(1)), x.u(1)))
	word := func(a, b, j int) int {
		return x.load(desc, x.op(OpAdd, U, x.op(OpAdd, U, x.u(uint32(a)), x.op(OpMul, U, n, x.u(uint32(b)))), j))
	}
	a := runOf(&x, word(1, 6, rr))
	// The row's entry in the order list; tap t reads the sequence's place
	// t*D past the entry's own, less H.
	pos := word(1, 5, rr)
	acc := -1
	for t := 0; t < T; t++ {
		tap, err := weightElement(&x, wo, C, T, &tapIn, &facts, ch, x.u(uint32(t)))
		if err != nil {
			return nil, err
		}
		tap = rowTap(&x, tap, gw, R, C, T, rr, ch, t)
		abs := x.op(OpAdd, U, pos, x.u(uint32(t*D)))
		v := x.op(OpMul, F, value(&x, a, x.op(OpSub, U, abs, a.start), byEntry(&x, a, abs), ch), tap)
		if acc < 0 {
			acc = v
			continue
		}
		acc = x.op(OpAdd, F, acc, v)
	}

	// A thread a run and channel stores the run's whole window, its rows
	// the window's: a thread a window row besides read the run's words H
	// times, and widened the convolution it is launched with (Parts) to H
	// times its rows.
	var w exprs
	j, wc := w.coord(0), w.coord(1)
	wa := runOf(&w, j)
	// The window's row wr after the run: place count+wr of its sequence.
	wv, to := make([]int, H), make([]int, H)
	for wr := range H {
		at := w.op(OpAdd, U, wa.count, w.u(uint32(wr)))
		wv[wr] = value(&w, wa, at, byPlace(&w, wa, at), wc)
		to[wr] = w.op(OpAdd, U, slot(&w, wa, 2), w.op(OpAdd, U, w.u(uint32(wr*C)), wc))
	}
	windowStores := func(out Operand, ix []int, extent int) []PrimStore {
		st := make([]PrimStore, H)
		for wr := range H {
			st[wr] = PrimStore{Out: out, Index: ix[wr], Value: wv[wr], Extent: extent}
		}
		return st
	}
	ps := []Prim{{Kind: PrimMap, Shape: []int{R, C}, In: tapIn, Out: c.value(o.Out[0]), Expr: x.e, Facts: facts}}
	if o.Attr.Keeps {
		// Each entry's window after its row -- place local+1+qr of its run's
		// sequence -- to the entry's slot of the keep table, read before any
		// slot written is (the state's own storage, in the shared pool).
		var q exprs
		e, qr, qc := q.coord(0), q.coord(1), q.coord(2)
		qn := q.load(desc, q.u(0))
		ee := q.op(OpMin, U, e, q.op(OpSub, U, q.op(OpMax, U, qn, q.u(1)), q.u(1)))
		qword := func(a, b, j int) int {
			return q.load(desc, q.op(OpAdd, U, q.op(OpAdd, U, q.u(uint32(a)), q.op(OpMul, U, qn, q.u(uint32(b)))), j))
		}
		qa := runOf(&q, qword(1, 6, qword(1, 4, ee)))
		local := q.op(OpSub, U, ee, qa.start)
		qv := value(&q, qa, q.op(OpAdd, U, q.op(OpAdd, U, local, q.u(1)), qr), byEntry(&q, qa, q.op(OpAdd, U, q.op(OpAdd, U, ee, q.u(1)), qr)), qc)
		qto := q.op(OpAdd, U, q.op(OpAdd, U, q.op(OpMul, U, ee, q.u(uint32(cw.stride))), q.u(uint32(cw.off))),
			q.op(OpAdd, U, q.op(OpMul, U, qr, q.u(uint32(C))), qc))
		ps = append(ps, Prim{Kind: PrimMap, Shape: []int{R, H, C}, In: []Operand{src, cw.in, TableRecRows.op()}, Expr: q.e,
			Facts: Facts{Extents: maps.Clone(ext)}, Stores: []PrimStore{{Out: cw.keep, Index: qto, Value: qv, Extent: R * cw.stride}}})
	}
	if cw.in != TableRecState.op() {
		return append(ps, Prim{Kind: PrimMap, Shape: []int{R, C}, In: []Operand{src, cw.in, TableRecRows.op()}, Expr: w.e,
			Facts: Facts{Extents: maps.Clone(ext)}, Stores: windowStores(cw.out, to, cw.extent)}), nil
	}
	// A window in the state's slots may be read and written in one storage:
	// the runs' windows go through a scratch first.
	next := Operand{Kind: OperandScratch, Name: c.value(o.Out[0]).Name + ".windows"}
	nix := make([]int, H)
	for wr := range H {
		nix[wr] = w.op(OpAdd, U, w.op(OpMul, U, w.op(OpAdd, U, w.op(OpMul, U, j, w.u(uint32(H))), w.u(uint32(wr))), w.u(uint32(C))), wc)
	}
	var k exprs
	kj, kc := k.coord(0), k.coord(1)
	ka := runOf(&k, kj)
	ks := make([]PrimStore, H)
	for kr := range H {
		kv := k.load(0, k.op(OpAdd, U, k.op(OpMul, U, k.op(OpAdd, U, k.op(OpMul, U, kj, k.u(uint32(H))), k.u(uint32(kr))), k.u(uint32(C))), kc))
		kto := k.op(OpAdd, U, slot(&k, ka, 2), k.op(OpAdd, U, k.u(uint32(kr*C)), kc))
		ks[kr] = PrimStore{Out: cw.out, Index: kto, Value: kv, Extent: cw.extent}
	}
	return append(ps,
		Prim{Kind: PrimMap, Shape: []int{R, C}, In: []Operand{src, cw.in, TableRecRows.op()}, Expr: w.e,
			Facts: Facts{Extents: maps.Clone(ext)}, Stores: windowStores(next, nix, R*W)},
		Prim{Kind: PrimMap, Shape: []int{R, C}, In: []Operand{next, cw.in, TableRecRows.op()}, Expr: k.e,
			Facts:  Facts{Extents: map[int]int{0: R * W, 1: cw.extent, desc: RunDescWords(R)}},
			Stores: ks},
	), nil
}

// decomposeRowConv is a centred depthwise convolution across the step's
// live rows: each channel's centre tap on its own row first, then its
// other taps in order on the rows before and after, a row past the live
// ones zero -- the host's order (lfConv). The live count is the positions
// table's first word; a row past the live ones is the last live row's, as
// every row op of the step repeats it (run.Session.tables).
func decomposeRowConv(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 1 {
		return nil, fmt.Errorf("a row convolution of %d operands", len(o.In))
	}
	U, F := ir.U32, ir.F32
	sh := c.rows(o.In[0])
	R, C, T := sh[0], sh[1], o.Attr.Taps
	if T < 1 || T%2 == 0 || o.Weight[0].K != T || o.Weight[0].Rows != C {
		return nil, fmt.Errorf("a row convolution of %d taps over %d channels", T, C)
	}
	wo, err := c.weight(o.Weight[0])
	if err != nil {
		return nil, err
	}
	if !jlm.Verbatim(wo.Format) {
		return nil, fmt.Errorf("a row convolution over %s taps", wo.Format)
	}
	// A sum over the taps, each its own trip: a map of every tap held a
	// predicate and a row a tap across the channels' loop, more than the
	// registers below a loop's body hold at nine taps.
	var x exprs
	ch, t := x.coord(1), x.coord(2)
	in := []Operand{c.value(o.In[0]), TablePos.op()}
	facts := Facts{Extents: map[int]int{1: R + 1}}
	live := x.op(OpMax, U, x.load(1, x.u(0)), x.u(1))
	r := x.op(OpMin, U, x.coord(0), x.op(OpSub, U, live, x.u(1)))
	// A row's taps stay inside the live rows, or inside its window, the
	// rows its descriptor states (RowWindows). The window is in positions
	// and the taps in the call's rows: the call's first row is at position
	// rowWrite-r, which a piece of a run past its first (gpu.GPU.phased)
	// does not start at 0.
	lo, hi := x.u(0), live
	if o.Attr.RowWindows {
		in = append(in, TableWindows.op())
		facts.Extents[2] = R * rowWords
		at := func(w int) int { return x.load(2, x.op(OpAdd, U, x.op(OpMul, U, r, x.u(rowWords)), x.u(uint32(w)))) }
		first := x.op(OpSub, U, at(rowWrite), r)
		rowOf := func(w int) int { return x.op(OpSub, U, x.op(OpMax, U, at(w), first), first) }
		lo, hi = rowOf(rowStart), x.op(OpMin, U, rowOf(rowEnd), live)
	}
	w, err := weightElement(&x, wo, C, T, &in, &facts, ch, t)
	if err != nil {
		return nil, err
	}
	// Row r+t-T/2, held in the step's rows; zero outside the row's bounds,
	// lo <= at < hi as one unsigned comparison (below lo, at - lo wraps).
	at := x.op(OpSub, U, x.op(OpAdd, U, r, t), x.u(uint32(T/2)))
	ok := x.op(OpLess, ir.Pred, x.op(OpSub, U, at, lo), x.op(OpSub, U, hi, lo))
	v := x.at(0, sh, x.op(OpMin, U, at, x.u(uint32(R-1))), ch)
	x.sel(F, ok, x.op(OpMul, F, v, w), x.f(0))
	return []Prim{{Kind: PrimReduce, Shape: []int{R, C, T}, In: in, Out: c.value(o.Out[0]), Combine: OpAdd, Expr: x.e, Facts: facts}}, nil
}

// reduceTree combines each group of S elements pairwise, a map a level: of
// a level of w, element i of the next is element i combined with element
// i+w/2. A group of a width not a power of two starts at the next power of
// two, element i passed on alone where i+w/2 is past the group
// (graph.OrderTree).
func reduceTree(c *Context, o graph.Op, comb Op, G, S int, t ir.Type) ([]Prim, error) {
	R, U, F := c.Step.Rows, ir.U32, elemOf(t)
	P := 1
	for P < S {
		P <<= 1
	}
	in := c.value(o.In[0])
	var prims []Prim
	for w, lvl := P, 0; w > 1 || lvl == 0; lvl++ {
		h := max(w/2, 1)
		// The first level reads the group as it is laid, S wide; every
		// later one a level's row, w wide.
		stride := w
		if lvl == 0 {
			stride = S
		}
		out := c.value(o.Out[0])
		if h > 1 {
			out = Operand{Kind: OperandScratch, Name: fmt.Sprintf("%s.tree%d", c.value(o.Out[0]).Name, lvl), Temp: true, Elem: t}
		}
		var x exprs
		r, e := x.coord(0), x.coord(1)
		// Group g's element i is element g*h+i of the level's row of
		// G*h, its pair g*stride+i and g*stride+i+h of the row before.
		g, i := e, e
		if G > 1 {
			g, i = x.op(OpDiv, U, e, x.u(uint32(h))), x.op(OpRem, U, e, x.u(uint32(h)))
		}
		at := x.op(OpAdd, U, x.op(OpMul, U, g, x.u(uint32(stride))), i)
		if G == 1 {
			at = x.op(OpAdd, U, x.u(0), e)
		}
		a := x.at(0, []int{R, G * stride}, r, at)
		if w > 1 {
			pair := x.op(OpAdd, U, at, x.u(uint32(h)))
			if lvl == 0 && P != S {
				// A pair past the group's S elements: the element alone, the
				// read kept inside the group.
				held := x.op(OpLess, ir.Pred, x.op(OpAdd, U, i, x.u(uint32(h))), x.u(uint32(S)))
				b := x.at(0, []int{R, G * stride}, r, x.sel(U, held, pair, at))
				x.sel(F, held, x.op(comb, F, a, b), a)
			} else {
				x.op(comb, F, a, x.at(0, []int{R, G * stride}, r, pair))
			}
		}
		prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, G * h}, In: []Operand{in}, Out: out, Expr: x.e})
		in, w = out, h
	}
	return prims, nil
}
