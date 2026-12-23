package graph

import (
	"strconv"

	"github.com/jitllm/jitllm/format/jlm"
)

// MatVec is the graph y = W x: one OpMatVec of a rows x k weight, the
// request stating its format under role.
func MatVec(role jlm.Role, rows, k int) *Graph {
	b := New()
	b.Out(b.MatVec(b.In("x", k), role, rows))
	return b.G
}

// Builder builds a graph op by op: its inputs, the ops over them, and the
// values it hands back. Every op is a generic one with its numbers; nothing
// in it names a model.
type Builder struct {
	G *Graph
}

// New is a model-wide graph (the head's, the input rows', a lone op's) in
// this build's op language.
func New() *Builder { return &Builder{G: &Graph{Version: Version, Block: -1}} }

// In is an input row of width elements.
func (s *Builder) In(name string, width int) ValueID {
	v := s.G.value(name, width)
	s.G.In = append(s.G.In, v)
	return v
}

// Out marks the values the graph hands back.
func (s *Builder) Out(vs ...ValueID) { s.G.Out = append(s.G.Out, vs...) }

func (s *Builder) width(v ValueID) int { return s.G.Values[v].Width }

// value is a new value named apart from every other: the composer names its
// own buffers after a value's name.
func (s *Builder) value(name string, width int) ValueID {
	return s.G.value(name+"."+strconv.Itoa(len(s.G.Values)), width)
}

// MatVec is W x for role's rows x width(x) weight, plus each bias role's
// vector.
func (s *Builder) MatVec(x ValueID, role jlm.Role, rows int, bias ...jlm.Role) ValueID {
	k := s.width(x)
	w := []Binding{{Role: role, K: k, Rows: rows}}
	for _, b := range bias {
		w = append(w, Binding{Role: b, K: rows})
	}
	y := s.value(role.String(), rows)
	s.G.op(Op{Kind: OpMatVec, In: []ValueID{x}, Out: []ValueID{y}, Weight: w})
	return y
}

// Pad is x widened with zeros to width elements.
func (s *Builder) Pad(x ValueID, width int) ValueID {
	y := s.value("pad", width)
	s.G.op(Op{Kind: OpPad, In: []ValueID{x}, Out: []ValueID{y}})
	return y
}

// Norm is RMSNorm of x with role's scale.
func (s *Builder) Norm(x ValueID, role jlm.Role, eps float64) ValueID {
	y := s.value(role.String(), s.width(x))
	s.G.op(Op{Kind: OpNorm, In: []ValueID{x}, Out: []ValueID{y}, Weight: []Binding{{Role: role, K: s.width(x)}}, Attr: Attrs{Eps: eps}})
	return y
}

// LayerNorm is the mean-centred norm of x with role's scale and each bias
// role's vector.
func (s *Builder) LayerNorm(x ValueID, role jlm.Role, eps float64, bias ...jlm.Role) ValueID {
	k := s.width(x)
	w := []Binding{{Role: role, K: k}}
	for _, b := range bias {
		w = append(w, Binding{Role: b, K: k})
	}
	y := s.value(role.String(), k)
	s.G.op(Op{Kind: OpLayerNorm, In: []ValueID{x}, Out: []ValueID{y}, Weight: w, Attr: Attrs{Eps: eps}})
	return y
}

// Add is x + y.
func (s *Builder) Add(x, y ValueID) ValueID {
	z := s.value("sum", s.width(x))
	s.G.op(Op{Kind: OpAdd, In: []ValueID{x, y}, Out: []ValueID{z}})
	return z
}

// Expr is the elementwise function terms states over in and the bound
// vectors w, into a row of width.
func (s *Builder) Expr(name string, width int, terms []Term, w []Binding, in ...ValueID) ValueID {
	z := s.value(name, width)
	s.G.op(Op{Kind: OpExpr, In: in, Out: []ValueID{z}, Weight: w, Attr: Attrs{Expr: terms}})
	return z
}

// HeadNorm is RMSNorm over each head of headDim within x, role's scale of
// headDim shared by every head.
func (s *Builder) HeadNorm(x ValueID, role jlm.Role, headDim int, eps float64) ValueID {
	y := s.value(role.String(), s.width(x))
	s.G.op(Op{Kind: OpHeadNorm, In: []ValueID{x}, Out: []ValueID{y}, Weight: []Binding{{Role: role, K: headDim}},
		Attr: Attrs{Eps: eps, HeadDim: headDim}})
	return y
}

// KVAppend writes k and v as the step's rows of the block's history: it
// reads the history's version n and writes n+1, which it returns.
func (s *Builder) KVAppend(k, v ValueID, n int) int { return s.KVAppendTo(0, k, v, n) }

// KVAppendTo is KVAppend to the block's history h.
func (s *Builder) KVAppendTo(h uint8, k, v ValueID, n int) int { return s.KVAppendEvery(h, k, v, n, 0) }

// KVAppendEvery is KVAppendTo of one entry each span positions, the row
// closing a window of them writing it (OpKVAppend's Span).
func (s *Builder) KVAppendEvery(h uint8, k, v ValueID, n, span int) int {
	s.G.op(Op{Kind: OpKVAppend, In: []ValueID{k, v}, Reads: []StateRef{{State: StateKV, Version: n, Hist: h}},
		Writes: []StateRef{{State: StateKV, Version: n + 1, Hist: h}}, Attr: Attrs{Span: span}})
	return n + 1
}

// HistoryRows is OpHistoryRows: of the history h (rows of a's Width), each
// row's window of a's Span positions, a's Local windows back, width elements
// of each position's row from a's Offset, a's Const where it holds none.
func (s *Builder) HistoryRows(h StateRef, a Attrs, width int) ValueID {
	y := s.value("hist.rows", a.Span*width)
	s.G.op(Op{Kind: OpHistoryRows, Out: []ValueID{y}, Reads: []StateRef{h}, Attr: Attrs{Span: a.Span, Width: a.Width, Offset: a.Offset,
		Local: a.Local, Const: a.Const}})
	return y
}

// ColumnSoftmaxSum is, of the segments scores[i] and values[i], each n rows
// of width, each column's values weighted by the softmax of its scores over
// every segment's rows and summed: width elements. Each segment is read
// where it is, with no copy of the segments side by side: the softmax's
// maximum is the larger of theirs, its sums the sum of theirs.
func (s *Builder) ColumnSoftmaxSum(scores, values []ValueID, n, width int) ValueID {
	emit := func(k OpKind, name string, w int, in []ValueID, at Attrs) ValueID {
		return s.Emit(k, in, []Result{{Name: name, Width: w}}, nil, at, nil, nil)[0]
	}
	column := func(name string, fn MapFn, x ValueID) ValueID {
		return emit(OpReduce, name, width, []ValueID{x}, Attrs{Fn: fn, Span: n, HeadDim: width})
	}
	across := func(name string, fn MapFn, xs []ValueID) ValueID {
		y := xs[0]
		for _, x := range xs[1:] {
			y = emit(OpMap, name, width, []ValueID{y, x}, Attrs{Fn: fn})
		}
		return y
	}
	var bests []ValueID
	for _, sc := range scores {
		bests = append(bests, column("pool.best", MapMax, sc))
	}
	m := emit(OpTile, "pool.max", n*width, []ValueID{across("pool.best", MapMax, bests)}, Attrs{Span: width})
	var nums, sums []ValueID
	for i, sc := range scores {
		e := emit(OpMap, "pool.exp", n*width, []ValueID{emit(OpMap, "pool.shift", n*width, []ValueID{sc, m}, Attrs{Fn: MapSub})}, Attrs{Fn: MapExp})
		nums = append(nums, column("pool.num", MapAdd, emit(OpMap, "pool.weighted", n*width, []ValueID{e, values[i]}, Attrs{Fn: MapMul})))
		sums = append(sums, column("pool.sum", MapAdd, e))
	}
	return emit(OpMap, "pool", width, []ValueID{across("pool.num", MapAdd, nums), across("pool.sum", MapAdd, sums)}, Attrs{Fn: MapDiv})
}

// AttendBoth is AttendOf over the histories rows and entries in one softmax
// (OpAttend's two Reads), an entry each span positions and width wide.
func (s *Builder) AttendBoth(q ValueID, rows, entries StateRef, span, width int, a Attrs, sinks ...jlm.Role) ValueID {
	a.Span, a.Words = span, []uint64{uint64(width)}
	y := s.AttendOf(q, rows, a, sinks...)
	o := &s.G.Ops[len(s.G.Ops)-1]
	o.Reads = append(o.Reads, entries)
	return y
}

// AttendBothSelected is AttendBoth with the entries the selection sel keeps.
func (s *Builder) AttendBothSelected(q ValueID, rows, entries StateRef, span, width int, sel ValueID, a Attrs, sinks ...jlm.Role) ValueID {
	y := s.AttendBoth(q, rows, entries, span, width, a, sinks...)
	o := &s.G.Ops[len(s.G.Ops)-1]
	o.In = append(o.In, sel)
	return y
}

// Attend is q's attention over the history's version n, of a's heads,
// scale, window and softcap, with the per-head sinks of sinks where given.
func (s *Builder) Attend(q ValueID, n int, a Attrs, sinks ...jlm.Role) ValueID {
	return s.AttendOf(q, StateRef{State: StateKV, Version: n}, a, sinks...)
}

// AttendOf is Attend over the history h: the block's own ("kv"), or block
// N's as that block left it (SharedHistory), which a block writing no
// history of its own reads.
func (s *Builder) AttendOf(q ValueID, h StateRef, a Attrs, sinks ...jlm.Role) ValueID {
	var w []Binding
	for _, r := range sinks {
		w = append(w, Binding{Role: r, K: a.NHead})
	}
	y := s.value("attend", s.width(q))
	s.G.op(Op{Kind: OpAttend, In: []ValueID{q}, Out: []ValueID{y}, Weight: w, Reads: []StateRef{h}, Attr: a})
	return y
}

// Select is OpSelect's selection over the history h, of q's heads and
// a's groups, block, budget and key, scaling each head's score by w's
// element where w is given.
func (s *Builder) Select(q ValueID, h StateRef, a Attrs, w ...ValueID) ValueID {
	y := s.value("select", a.NKVHead)
	s.G.op(Op{Kind: OpSelect, In: append([]ValueID{q}, w...), Out: []ValueID{y}, Reads: []StateRef{h}, Attr: a})
	return y
}

// SelectPooled is Select over h's blocks by their pooled keys
// (Attrs.Pooled), the entries of the history keys (PoolKeys).
func (s *Builder) SelectPooled(q ValueID, h, keys StateRef, a Attrs) ValueID {
	a.Pooled = true
	y := s.value("select", a.NKVHead)
	s.G.op(Op{Kind: OpSelect, In: []ValueID{q}, Out: []ValueID{y}, Reads: []StateRef{h, keys}, Attr: a})
	return y
}

// PoolKeys appends each window of a's Span positions of the history h as
// one entry of the block's history at, from its version n: the HeadDim
// elements at a's Offset of the window's rows (a's Width wide) averaged,
// RMS-normed by role norm's scale at a's Eps and turned at the window's
// first position by the rotary a's NRot, Base, Layout, Freqs and Mscale
// name (not where NRot is 0), the row closing the window writing it. It
// returns that history.
func (s *Builder) PoolKeys(h StateRef, at uint8, n int, a Attrs, norm jlm.Role) StateRef {
	B, D := a.Span, a.HeadDim
	rows := s.HistoryRows(h, Attrs{Span: B, Width: a.Width, Offset: a.Offset}, D)
	sum := s.Emit(OpReduce, []ValueID{rows}, []Result{{Name: "pool.sum", Width: D}}, nil, Attrs{Fn: MapAdd, Span: B, HeadDim: D}, nil, nil)[0]
	k := s.Norm(s.Map("pool.mean", Attrs{Fn: MapMul, Const: 1 / float64(B)}, nil, D, sum), norm, a.Eps)
	if a.NRot > 0 {
		t := s.RopeTableAt(a, B)
		k = s.Emit(OpRope, []ValueID{k, t}, []Result{{Name: "pool.rope", Width: D}}, nil,
			Attrs{HeadDim: D, NRot: a.NRot, Base: a.Base, Layout: a.Layout, Freqs: a.Freqs, Mscale: a.Mscale}, nil, nil)[0]
	}
	return StateRef{State: StateKV, Hist: at, Version: s.KVAppendEvery(at, k, k, n, B)}
}

// AttendWith is AttendOf with in the inputs past the query, in
// AttendInputs' order: a selection, a score bias (a.Extent), row sinks
// (a.RowSinks).
func (s *Builder) AttendWith(q ValueID, h StateRef, a Attrs, in []ValueID, sinks ...jlm.Role) ValueID {
	y := s.AttendOf(q, h, a, sinks...)
	o := &s.G.Ops[len(s.G.Ops)-1]
	o.In = append(o.In, in...)
	return y
}

// AttendSelected is AttendOf over the positions selection sel keeps.
func (s *Builder) AttendSelected(q ValueID, h StateRef, sel ValueID, a Attrs, sinks ...jlm.Role) ValueID {
	y := s.AttendOf(q, h, a, sinks...)
	o := &s.G.Ops[len(s.G.Ops)-1]
	o.In = append(o.In, sel)
	return y
}

// CrossAttend is q's cross-attention over history h as other rows left
// it, h a version this graph does not append to: each row attends, both
// ways, the span of h its row's descriptor names (a resampler's learned
// queries over a picture's patches).
func (s *Builder) CrossAttend(q ValueID, h StateRef, a Attrs) ValueID {
	a.Bidir = true
	return s.AttendOf(q, h, a)
}

// SharedHistory is block n's history as another block reads it.
func SharedHistory(n int) StateRef { return StateRef{State: StateKV, From: n + 1} }

// NewBlock is block li's graph in this build's op language.
func NewBlock(li int) *Builder { return &Builder{G: &Graph{Version: Version, Block: li}} }

// Result is one output an op writes: a new value of Width elements of Elem,
// named after Name and apart from every other.
type Result struct {
	Name  string
	Width int
	Elem  Elem
	// Rows is Value.Rows.
	Rows int
	// Extent is Value.Extent: Rows as an expression in the grid, for a graph
	// stored once and bound per class.
	Extent RowExpr
}

// Emit is one op of kind over in, binding w, with attributes a, reading and
// writing the state versions given: any op of the language, its outputs new
// values as outs state them.
func (s *Builder) Emit(kind OpKind, in []ValueID, outs []Result, w []Binding, a Attrs, reads, writes []StateRef) []ValueID {
	ids := make([]ValueID, len(outs))
	for i, r := range outs {
		ids[i] = s.value(r.Name, r.Width)
		v := &s.G.Values[ids[i]]
		v.Elem, v.Rows, v.Extent = r.Elem, r.Rows, r.Extent
	}
	s.G.op(Op{Kind: kind, In: in, Out: ids, Weight: w, Attr: a, Reads: reads, Writes: writes})
	return ids
}

// Map is one OpMap of in by a into a row of width named name, binding w.
func (s *Builder) Map(name string, a Attrs, w []Binding, width int, in ...ValueID) ValueID {
	return s.Emit(OpMap, in, []Result{{Name: name, Width: width}}, w, a, nil, nil)[0]
}

// Int8Codes is x quantized to int8 per row by its largest magnitude: the
// row's amax over 127 is its scale d, and each element times 1/d (0 where d
// is 0) rounded half away from zero and clamped to int8's range is its code.
// A matrix product over the codes, times d, is the product over x's int8
// form. Its divisions are exact: the codes are the reference's only where d
// and 1/d are correctly rounded.
func (s *Builder) Int8Codes(x ValueID) (codes, scale ValueID) {
	w := s.width(x)
	m := func(name string, fn MapFn, k float64, width int, in ...ValueID) ValueID {
		return s.Emit(OpMap, in, []Result{{Name: name, Width: width}}, nil, Attrs{Fn: fn, Const: k, Exact: true}, nil, nil)[0]
	}
	amax := s.Emit(OpReduce, []ValueID{m("q8.abs", MapAbs, 0, w, x)}, []Result{{Name: "q8.amax", Width: 1}}, nil,
		Attrs{Fn: MapMax}, nil, nil)[0]
	scale = m("q8.scale", MapDiv, 127, 1, amax)
	inv := m("q8.inv", MapWhere, 0, 1, scale, m("q8.recip", MapRecip, 0, 1, scale))
	r := m("q8.round", MapRound, 0, w, m("q8.t", MapMul, 0, w, x, inv))
	hi := m("q8.hi", MapMin, 127, w, r)
	codes = s.Emit(OpMap, []ValueID{hi}, []Result{{Name: "q8.codes", Width: w, Elem: ElemI8}}, nil,
		Attrs{Fn: MapMax, Const: -128}, nil, nil)[0]
	return codes, scale
}

// RopeTableAt is OpRopeTable's value of the rotary a turns by (its
// rotation, base and frequencies), at each row's position floored to a
// multiple of span: what OpRope's In[1] turns by.
func (s *Builder) RopeTableAt(a Attrs, span int) ValueID {
	t := Attrs{NRot: a.NRot, Base: a.Base, Freqs: a.Freqs, Layout: a.Layout, Span: span}
	w := a.NRot
	if a.Layout == RopeSplit {
		w *= 2
	}
	return s.Emit(OpRopeTable, nil, []Result{{Name: "rope.at", Width: w}}, nil, t, nil, nil)[0]
}

// RowGroupPool is OpRowGroupPool: the rows of x its groups' bounds hold
// summed into groups rows, over each group's size where mean, reading at
// most span rows a group (0: as many as x has).
func (s *Builder) RowGroupPool(x, bounds ValueID, groups, span int, mean bool) ValueID {
	a := Attrs{Span: span}
	if mean {
		a.Pooling = uint8(jlm.PoolMean)
	}
	return s.Emit(OpRowGroupPool, []ValueID{x, bounds}, []Result{{Name: "group.pool", Width: s.width(x), Rows: groups}},
		nil, a, nil, nil)[0]
}

// RowGroupSpread is OpRowGroupSpread: each of rows fine rows the row of x
// for the group the same bounds put it in. The count is stated, since an
// output stating none takes its first input's rows (Graph.op) -- x's coarse
// ones.
func (s *Builder) RowGroupSpread(x, bounds ValueID, rows int) ValueID {
	return s.Emit(OpRowGroupSpread, []ValueID{x, bounds}, []Result{{Name: "group.spread", Width: s.width(x), Rows: rows}},
		nil, Attrs{Width: rows}, nil, nil)[0]
}
