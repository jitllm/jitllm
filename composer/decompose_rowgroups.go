package composer

import (
	"fmt"
	"math/bits"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// rowGroups is a row grouping's geometry: G coarse rows over N fine rows W
// wide, the groups' bounds one row of G+1 elements, and S the largest group
// a form reads. The grouping is data, so neither geometry is a proportion of
// the call's rows: every primitive states Facts.Whole, or a coarse count that
// divides the step's rows would be cut with them (liveOf's rowGrid).
type rowGroups struct {
	G, N, W, S int
	bounds     Operand
	bext       []int
}

func rowGroupsOf(o graph.Op, c *Context, coarse, fine graph.ValueID) (rowGroups, error) {
	if len(o.In) != 2 || len(o.Out) != 1 || c.width(o.In[0]) != c.width(o.Out[0]) {
		return rowGroups{}, fmt.Errorf("a row grouping of %d operands into %d", len(o.In), len(o.Out))
	}
	csh, fsh := c.rows(coarse), c.rows(fine)
	g := rowGroups{G: csh[0], N: fsh[0], W: fsh[1], S: o.Attr.Span,
		bounds: c.value(o.In[1]), bext: []int{c.width(o.In[1])}}
	if g.G < 1 || g.N < 1 || g.W < 1 || g.bext[0] != g.G+1 || g.bounds.Elem != ir.U32 {
		return rowGroups{}, fmt.Errorf("%d groups of %d rows %d wide bounded by %d elements", g.G, g.N, g.W, g.bext[0])
	}
	// A group reaches no further than the fine rows, so an unstated bound is
	// every row: one form either way, its reduction's extent the bound.
	if g.S <= 0 || g.S > g.N {
		g.S = g.N
	}
	return g, nil
}

// span is group g's bounds, read as operand j: its first fine row, and how
// many of its rows the form reads -- its size, held to the rows the input
// has from its first and to the largest group stated.
// whole is what every row grouping's primitives state: the leading axis is
// the grouping's geometry, which the bounds state, not the call's rows.
func (r rowGroups) whole() Facts { return Facts{Whole: true} }

func (r rowGroups) span(x *exprs, j, g int) (lo, lim int) {
	U := ir.U32
	lo = x.at(j, r.bext, g)
	hi := x.at(j, r.bext, x.op(OpAdd, U, g, x.u(1)))
	size := x.op(OpSub, U, x.op(OpMax, U, hi, lo), lo)
	room := x.op(OpSub, U, x.op(OpMax, U, x.u(uint32(r.N)), lo), lo)
	return lo, x.op(OpMin, U, x.op(OpMin, U, size, room), x.u(uint32(r.S)))
}

// holder is the group holding fine row row, the bounds operand j: the last
// bound at or before the row, found by halving steps over the groups'
// count, G for a row before the first bound or at or past the last.
func (r rowGroups) holder(x *exprs, j, row int) int {
	U := ir.U32
	none := x.u(uint32(r.G))
	k := x.u(0)
	for step := 1 << (bits.Len(uint(r.G)) - 1); step >= 1; step >>= 1 {
		cand := x.op(OpAdd, U, k, x.u(uint32(step)))
		b := x.at(j, r.bext, x.op(OpMin, U, cand, none))
		take := x.sel(U, x.op(OpLess, ir.Pred, row, b), k, cand)
		k = x.sel(U, x.op(OpLess, ir.Pred, none, cand), k, take)
	}
	held := x.sel(U, x.op(OpLess, ir.Pred, k, none), k, none)
	return x.sel(U, x.op(OpLess, ir.Pred, row, x.at(j, r.bext, x.u(0))), none, held)
}

// decomposeRowGroupPool is each coarse row its group's fine rows summed
// (graph.OpRowGroupPool): a reduction over the largest group stated, every
// term past the group's own none, and -- where it pools a mean -- that sum
// over the group's size, an empty group's zero.
func decomposeRowGroupPool(o graph.Op, c *Context) ([]Prim, error) {
	r, err := rowGroupsOf(o, c, o.Out[0], o.In[0])
	if err != nil {
		return nil, err
	}
	U, F := ir.U32, ir.F32
	in, out := c.value(o.In[0]), c.value(o.Out[0])
	mean := jlm.Pooling(o.Attr.Pooling) == jlm.PoolMean

	sum := out
	if mean {
		sum = Operand{Kind: OperandScratch, Name: out.Name + ".sum", Temp: true}
	}
	// Which of a group's rows the reduction takes, one weight a (group, row)
	// and the same for every column: the reduction then reads it once for
	// the whole vector it holds of a row, rather than deciding per element.
	takes := Operand{Kind: OperandScratch, Name: out.Name + ".takes", Temp: true}
	var h exprs
	{
		g, u := h.coord(0), h.coord(1)
		_, lim := r.span(&h, 0, g)
		h.sel(F, h.op(OpLess, ir.Pred, u, lim), h.f(1), h.f(0))
	}
	var s exprs
	{
		g, col, u := s.coord(0), s.coord(1), s.coord(2)
		lo, _ := r.span(&s, 1, g)
		row := s.op(OpMin, U, s.op(OpAdd, U, lo, u), s.u(uint32(r.N-1)))
		v := s.at(0, []int{r.N, r.W}, row, col)
		s.op(OpMul, F, v, s.at(2, []int{r.G, r.S}, g, u))
	}
	prims := []Prim{
		{Kind: PrimMap, Shape: []int{r.G, r.S}, In: []Operand{r.bounds}, Out: takes, Expr: h.e, Facts: r.whole()},
		{Kind: PrimReduce, Shape: []int{r.G, r.W, r.S}, In: []Operand{in, r.bounds, takes}, Out: sum,
			Combine: OpAdd, Expr: s.e, Facts: r.whole()},
	}
	if !mean {
		return prims, nil
	}
	var m exprs
	{
		g, col := m.coord(0), m.coord(1)
		_, lim := r.span(&m, 1, g)
		n := m.un(OpCvtF32, F, m.un(OpBitcast, ir.I32, m.op(OpMax, U, lim, m.u(1))))
		m.op(OpDiv, F, m.at(0, []int{r.G, r.W}, g, col), n)
	}
	return append(prims, Prim{Kind: PrimMap, Shape: []int{r.G, r.W}, In: []Operand{sum, r.bounds}, Out: out, Expr: m.e,
		Facts: r.whole()}), nil
}

// decomposeRowGroupSpread is each fine row its group's coarse row
// (graph.OpRowGroupSpread): each row's group found in the bounds, which
// ascend, then each of its elements read from that group's row -- a row no
// group holds reading zero.
func decomposeRowGroupSpread(o graph.Op, c *Context) ([]Prim, error) {
	r, err := rowGroupsOf(o, c, o.In[0], o.Out[0])
	if err != nil {
		return nil, err
	}
	U, F := ir.U32, ir.F32
	group := Operand{Kind: OperandScratch, Name: c.value(o.Out[0]).Name + ".group", Elem: U, Temp: true}
	var s exprs
	r.holder(&s, 0, s.coord(0))
	var m exprs
	{
		row, col := m.coord(0), m.coord(1)
		g := m.at(0, []int{r.N}, row)
		v := m.at(1, []int{r.G, r.W}, m.op(OpMin, U, g, m.u(uint32(r.G-1))), col)
		m.sel(F, m.op(OpLess, ir.Pred, g, m.u(uint32(r.G))), v, m.f(0))
	}
	return []Prim{
		{Kind: PrimMap, Shape: []int{r.N, 1}, In: []Operand{r.bounds}, Out: group, Expr: s.e, Facts: r.whole()},
		{Kind: PrimMap, Shape: []int{r.N, r.W}, In: []Operand{group, c.value(o.In[0])}, Out: c.value(o.Out[0]), Expr: m.e,
			Facts: r.whole()},
	}, nil
}
