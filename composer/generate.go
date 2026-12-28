package composer

import (
	"fmt"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
)

// generate is primitive p's naive IR: an element of its output space each,
// a reduction's terms a loop, nothing fused and nothing bound.
func generate(p Prim) (*Kernel, error) {
	switch p.Kind {
	case PrimMap, PrimReduce, PrimContract:
	case PrimScan:
		if p.Scan != nil && p.Scan.Loops {
			return generateScanLoops(p)
		}
		return generateScan(p)
	case PrimIterate:
		return generateIterate(p)
	default:
		return nil, fmt.Errorf("jit: no naive form of primitive %d", p.Kind)
	}
	out := p.outShape()
	k := &Kernel{Name: "map", Kind: p.Kind, Space: append([]int(nil), out...), Heads: p.Facts.Heads}
	coords := make([]int, len(out))
	for i := range coords {
		coords[i] = k.add(Node{Op: OpCoord, A: i, Type: ir.U32})
	}
	terms, c := coords, -1
	first := p.Kind != PrimMap && p.Start == StartFirst
	if p.Kind != PrimMap {
		k.Name = "reduce"
		K := p.Shape[len(p.Shape)-1]
		if first {
			K--
		}
		c = k.loop(K, -1)
		it := k.add(Node{Op: OpIter, At: c, Type: ir.U32})
		if first {
			it = k.bin(OpAdd, ir.U32, it, k.u32(1))
		}
		terms = append(append([]int(nil), coords...), it)
	}
	g := &generator{k: k, p: &p, flat: map[Operand]int{}, shaped: map[Operand]int{}}
	if r := p.Facts.Range; r != nil {
		pos := &Positions{Axis: r.Axis, Loop: -1, Align: 1, Period: r.Period, Blocks: r.Blocks}
		if p.Kind != PrimMap && r.Axis == len(p.Shape)-1 {
			pos.Axis, pos.Loop = -1, c
		}
		pos.First, pos.End = g.value(r.First, terms), g.value(r.End, terms)
		g.pos = pos
		k.Positions = pos
	}
	if len(p.Facts.Rows) > 0 {
		k.Rows = g.value(p.Facts.Rows, terms) + 1
	}
	k.RowsAt, k.JamMost = p.Facts.RowsAt, p.Facts.Jam
	k.Least, k.Pick = p.Facts.Least, p.Facts.Pick
	vals := g.values(p.Expr, terms)
	if q := p.Facts.Quarter; q != nil {
		k.Quarter = &Quarter{Sum: vals[q.Sum], Rest: vals[q.Rest], Turn: vals[q.Turn], Part: vals[q.Part], Bound: q.Bound}
	}
	if p.Kind == PrimMap {
		if len(p.Stores) == 0 {
			b := k.buf(Buf{Kind: BufOut, Elem: elemOf(p.Out.Elem), Operand: p.Out, Shape: append([]int(nil), out...)})
			k.Stores = append(k.Stores, Store{Buf: b, Val: vals[len(vals)-1], At: -1, Ax: append([]int(nil), coords...)})
		}
		// Stores to one table by index share its buffer.
		flat := map[Operand]int{}
		for _, s := range p.Stores {
			b, ok := flat[s.Out]
			if !ok || s.Ax != nil || k.Bufs[b].Extent != s.Extent {
				b = k.buf(Buf{Kind: BufOut, Elem: elemOf(s.Out.Elem), Operand: s.Out, Shape: append([]int(nil), s.Ext...)})
				if s.Ax == nil {
					k.Bufs[b].Extent = s.Extent
					flat[s.Out] = b
				}
			}
			st := Store{Buf: b, Val: vals[s.Value], At: -1}
			if s.Ax != nil {
				for _, a := range s.Ax {
					st.Ax = append(st.Ax, vals[a])
				}
			} else {
				st.Ix = vals[s.Index]
			}
			k.Stores = append(k.Stores, st)
		}
		return k, nil
	}
	t := elemOf(p.Type)
	init := k.add(Node{Op: OpConst, Type: t, Imm: p.Init})
	if first {
		init = g.value(p.Expr, append(append([]int(nil), coords...), k.u32(0)))
	}
	acc := k.add(Node{Op: OpFold, At: c, Type: t, B: init})
	term := vals[len(vals)-1]
	if p.Kind == PrimContract {
		m := k.Nodes[term]
		if m.Op != OpMul {
			return nil, fmt.Errorf("jit: a contraction's term is not a product")
		}
		k.Nodes[acc].A = k.add(Node{Op: OpFma, Type: t, A: m.A, B: m.B, C: acc})
	} else if len(p.Carry) > 0 {
		k.Nodes[acc].A = k.bin(p.Combine, t, term, acc)
	} else {
		k.Nodes[acc].A = k.bin(p.Combine, t, acc, term)
	}
	if len(p.Carry) > 0 {
		ct := elemOf(p.CarryOut.Elem)
		first := g.value(p.Carry, append(append([]int(nil), coords...), k.u32(0)))
		carried := k.add(Node{Op: OpFold, At: c, Type: ct, B: first})
		won := k.add(Node{Op: OpLess, Type: ir.Pred, A: acc, B: term})
		k.Nodes[carried].A = k.add(Node{Op: OpSelect, Type: ct, A: won, B: g.value(p.Carry, terms), C: carried})
		b := k.buf(Buf{Kind: BufOut, Elem: ct, Operand: p.CarryOut, Shape: append([]int(nil), out...)})
		k.Stores = append(k.Stores, Store{Buf: b, Val: carried, At: -1, Ax: append([]int(nil), coords...)})
	}
	if len(p.Index) > 0 {
		b := k.buf(Buf{Kind: BufOut, Elem: elemOf(p.Out.Elem), Operand: p.Out, Extent: p.Facts.OutExtent})
		k.Stores = append(k.Stores, Store{Buf: b, Ix: g.value(p.Index, coords), Val: acc, At: -1})
		return k, nil
	}
	b := k.buf(Buf{Kind: BufOut, Elem: elemOf(p.Out.Elem), Operand: p.Out, Shape: append([]int(nil), out...)})
	k.Stores = append(k.Stores, Store{Buf: b, Val: acc, At: -1, Ax: append([]int(nil), coords...)})
	return k, nil
}

// generateIterate is an iteration's naive IR: an element of its input's
// space each, its values the folds of one serial loop of its trips, each
// of its first node's type, stored after the loop at its place in the
// element's row of values, or at the element in its own output where the
// primitive stores each. A run the element owns is a loop in each trip,
// a sum over it that loop's fold.
func generateIterate(p Prim) (*Kernel, error) {
	it := p.Iterate
	if it == nil || it.Trips < 1 || len(it.Init) == 0 || len(it.Init) != len(it.Next) || len(p.Shape) != 2 ||
		len(p.Stores) != 0 && len(p.Stores) != len(it.Init) {
		return nil, fmt.Errorf("jit: an iteration with no loop")
	}
	n := len(it.Init)
	k := &Kernel{Name: "iterate", Kind: PrimIterate, Space: append([]int(nil), p.Shape...)}
	coords := []int{k.add(Node{Op: OpCoord, A: 0, Type: ir.U32}), k.add(Node{Op: OpCoord, A: 1, Type: ir.U32})}
	c := k.loop(it.Trips, -1)
	k.Loops[c].Serial = true
	g := &generator{k: k, p: &p, flat: map[Operand]int{}, shaped: map[Operand]int{}, state: make([]int, n), run: -1}
	for j := range g.state {
		g.state[j] = k.add(Node{Op: OpFold, At: c, Type: elemOf(p.Expr[it.Init[j]].Type)})
	}
	if it.Run > 1 {
		g.run = k.loop(it.Run, c)
		coords = append(coords, k.add(Node{Op: OpIter, At: g.run, Type: ir.U32}))
	}
	vals := g.values(p.Expr, coords)
	if len(p.Stores) == 0 {
		b := k.buf(Buf{Kind: BufOut, Elem: elemOf(p.Out.Elem), Operand: p.Out, Shape: []int{p.Shape[0], p.Shape[1] * n}})
		for j, f := range g.state {
			k.Nodes[f].B, k.Nodes[f].A = vals[it.Init[j]], vals[it.Next[j]]
			col := k.bin(OpAdd, ir.U32, k.bin(OpMul, ir.U32, coords[1], k.u32(n)), k.u32(j))
			k.Stores = append(k.Stores, Store{Buf: b, Val: f, At: -1, Ax: []int{coords[0], col}})
		}
		return k, nil
	}
	for j, f := range g.state {
		k.Nodes[f].B, k.Nodes[f].A = vals[it.Init[j]], vals[it.Next[j]]
		s := p.Stores[j]
		b := k.buf(Buf{Kind: BufOut, Elem: elemOf(s.Out.Elem), Operand: s.Out, Shape: append([]int(nil), p.Shape...)})
		k.Stores = append(k.Stores, Store{Buf: b, Val: f, At: -1, Ax: []int{coords[0], coords[1]}})
	}
	return k, nil
}

// generator instances a primitive's expressions as IR nodes, each operand
// one buffer: one read by flat index, one read at coordinates of its shape.
// state is an iteration's carried values, its loop's folds; run the loop
// over the run an element owns, -1 where it owns one element.
type generator struct {
	k            *Kernel
	p            *Prim
	flat, shaped map[Operand]int
	pos          *Positions
	state        []int
	run          int
}

func (g *generator) value(es []Expr, coords []int) int {
	vals := g.values(es, coords)
	return vals[len(vals)-1]
}

func (g *generator) values(es []Expr, coords []int) []int {
	k := g.k
	vals := make([]int, len(es))
	for i, e := range es {
		switch e.Op {
		case ExprCoord:
			vals[i] = coords[e.A]
		case ExprState:
			vals[i] = g.state[e.In]
		case ExprRunSum:
			vals[i] = vals[e.A]
			if g.run >= 0 {
				f := k.add(Node{Op: OpFold, At: g.run, Type: ir.F32, B: k.add(Node{Op: OpConst, Type: ir.F32})})
				k.Nodes[f].A = k.bin(OpAdd, ir.F32, f, vals[e.A])
				vals[i] = f
			}
		case ExprLoad:
			vals[i] = k.load(g.buffer(g.flat, e.In, nil), vals[e.A])
		case ExprAt:
			ax := make([]int, len(e.Ax))
			for j, a := range e.Ax {
				ax[j] = vals[a]
			}
			b := g.buffer(g.shaped, e.In, e.Ext)
			vals[i] = k.add(Node{Op: OpLoad, Type: k.Bufs[b].Elem, Buf: b, Ax: ax})
			if o := k.Bufs[b].Operand; o.Kind == OperandWeight && o.Format == jlm.TypeF32 {
				vals[i] = k.add(Node{Op: OpBitcast, Type: ir.F32, A: vals[i]})
			}
		case ExprPos:
			r := g.p.Facts.Range
			if r == nil {
				vals[i] = k.u32(0)
				continue
			}
			vals[i] = k.bin(OpAdd, ir.U32, g.value(r.First, coords), coords[r.Axis])
			if g.pos != nil {
				g.pos.Pos = append(g.pos.Pos, vals[i])
			}
		case ExprLive:
			if g.p.Facts.Range == nil {
				vals[i] = k.u32(0)
				continue
			}
			vals[i] = g.value(g.p.Facts.Range.End, coords)
			if g.pos != nil {
				g.pos.Live = append(g.pos.Live, vals[i])
			}
		case OpConst:
			vals[i] = k.add(Node{Op: OpConst, Type: e.Type, Imm: e.Imm})
		case OpSpanSum:
			vals[i] = k.add(Node{Op: OpSpanSum, Type: e.Type, A: vals[e.A], Imm: e.Imm})
		case OpBytes:
			vals[i] = k.add(Node{Op: OpBytes, Type: ir.U32, A: vals[e.A], Buf: g.buffer(g.flat, e.In, nil)})
		default:
			vals[i] = k.add(Node{Op: e.Op, Type: e.Type, A: vals[e.A], B: vals[e.B], C: vals[e.C]})
		}
	}
	return vals
}

func (g *generator) buffer(m map[Operand]int, in int, ext []int) int {
	o := g.p.In[in]
	if b, ok := m[o]; ok {
		return b
	}
	b := g.k.buf(Buf{Kind: BufIn, Elem: storageElem(o), Operand: o, Shape: append([]int(nil), ext...), Words: g.p.Facts.Words[in]})
	if ext == nil {
		g.k.Bufs[b].Extent = g.p.Facts.Extents[in]
	}
	m[o] = b
	return b
}

// storageElem is the word type an operand's storage holds: a weight's
// payload is words, whatever its format.
func storageElem(o Operand) ir.Type {
	if o.Kind == OperandWeight {
		return ir.U32
	}
	return elemOf(o.Elem)
}

func elemOf(t ir.Type) ir.Type {
	if t == ir.Void {
		return ir.F32
	}
	return t
}

// load is buffer b's element at ix as the value it stores: a word of a
// verbatim f32 weight is its float.
func (k *Kernel) load(b, ix int) int {
	bf := k.Bufs[b]
	v := k.add(Node{Op: OpLoad, Type: bf.Elem, Buf: b, A: ix})
	if bf.Elem == ir.U32 && bf.Operand.Kind == OperandWeight && bf.Operand.Format == jlm.TypeF32 {
		v = k.add(Node{Op: OpBitcast, Type: ir.F32, A: v})
	}
	return v
}
