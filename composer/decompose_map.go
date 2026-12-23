package composer

import (
	"fmt"
	"math"
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// softplus is log(1 + e^z) as main composes it, no logarithm among the
// primitives: max(z, 0) + 2w(1 + w^2/3 + ... + w^8/9), w = e^-|z|/(2 + e^-|z|).
func (x *exprs) softplus(z int) int {
	F := ir.F32
	az := x.op(OpMax, F, z, x.neg(z))
	e := x.un(OpExp, F, x.neg(az))
	w := x.op(OpDiv, F, e, x.op(OpAdd, F, x.f(2), e))
	w2 := x.op(OpMul, F, w, w)
	s := x.f(1.0 / 9)
	for _, k := range []float32{1.0 / 7, 1.0 / 5, 1.0 / 3, 1} {
		s = x.fma(s, w2, x.f(k))
	}
	return x.op(OpAdd, F, x.op(OpMax, F, z, x.f(0)), x.op(OpMul, F, x.f(2), x.op(OpMul, F, w, s)))
}

// log is the natural logarithm of a: a's exponent e and its mantissa m
// within [sqrt(1/2), sqrt(2)), ln m as 2 atanh(s), s = (m-1)/(m+1), its odd
// series to s^11 (|s| < 0.172, the next term under 1e-9 of the sum), and
// e ln 2 in two parts so the product is exact. A subnormal is scaled by
// 2^24 first; zero is -Inf, +Inf itself, a negative or NaN NaN.
func (x *exprs) log(a int) int {
	F, U, P := ir.F32, ir.U32, ir.Pred
	small := x.op(OpLess, P, a, x.f(0x1p-126))
	v := x.sel(F, small, x.op(OpMul, F, a, x.f(0x1p24)), a)
	b := x.un(OpBitcast, U, v)
	m := x.un(OpBitcast, F, x.op(OpAdd, U, x.op(OpAnd, U, b, x.u(0x7fffff)), x.u(0x3f800000)))
	e := x.op(OpSub, F, x.un(OpCvtF32, F, x.op(OpShr, U, b, x.u(23))), x.sel(F, small, x.f(127+24), x.f(127)))
	up := x.op(OpLess, P, x.f(math.Sqrt2), m)
	m = x.sel(F, up, x.op(OpMul, F, m, x.f(0.5)), m)
	e = x.sel(F, up, x.op(OpAdd, F, e, x.f(1)), e)
	s := x.op(OpDiv, F, x.op(OpSub, F, m, x.f(1)), x.op(OpAdd, F, m, x.f(1)))
	s2 := x.op(OpMul, F, s, s)
	p := x.f(1.0 / 11)
	for _, k := range []float32{1.0 / 9, 1.0 / 7, 1.0 / 5, 1.0 / 3, 1} {
		p = x.fma(p, s2, x.f(k))
	}
	const ln2Hi, ln2Lo = 0.693145751953125, 1.4286068203094172e-06
	r := x.fma(e, x.f(ln2Hi), x.fma(e, x.f(ln2Lo), x.op(OpMul, F, x.op(OpMul, F, x.f(2), s), p)))
	r = x.sel(F, x.op(OpLess, P, a, x.f(float32(math.Inf(1)))), r, a)
	zero := x.op(OpLess, P, x.f(0.5), x.equal(a, x.f(0), false))
	bad := x.sel(F, zero, x.f(float32(math.Inf(-1))), x.f(float32(math.NaN())))
	return x.sel(F, x.op(OpLess, P, x.f(0), a), r, bad)
}

// expm1 is e^a - 1. Within |a| < 1/2 it is the Taylor sum a + a^2(1/2 + a/6 +
// ... + a^6/8!), where exp(a) - 1 would cancel every digit of exp(a) against
// the one; the next term is under 1e-8 of the sum at the edge. Past it
// exp(a) - 1 loses nothing.
func (x *exprs) expm1(a int) int {
	F := ir.F32
	p := x.f(1.0 / 40320)
	for _, k := range []float32{1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5} {
		p = x.fma(p, a, x.f(k))
	}
	small := x.op(OpAdd, F, a, x.op(OpMul, F, x.op(OpMul, F, p, a), a))
	big := x.op(OpSub, F, x.un(OpExp, F, a), x.f(1))
	return x.sel(F, x.op(OpLess, ir.Pred, x.op(OpMax, F, a, x.neg(a)), x.f(0.5)), small, big)
}

// equal is 1 where a == b, else 0: two floats neither less than the other
// and neither NaN, or two words of the same bits where both are integers.
func (x *exprs) equal(a, b int, ints bool) int {
	F, U := ir.F32, ir.U32
	if ints {
		// No integer compare: the words' difference in bits, at most one.
		d := x.op(OpMin, U, x.op(OpXor, U, a, b), x.u(1))
		return x.op(OpSub, F, x.f(1), x.un(OpCvtF32, F, x.un(OpBitcast, ir.I32, d)))
	}
	same := x.sel(F, x.op(OpLess, ir.Pred, a, b), x.f(0), x.sel(F, x.op(OpLess, ir.Pred, b, a), x.f(0), x.f(1)))
	nan := func(v int) int {
		return x.op(OpLess, ir.Pred, x.u(0x7f800000), x.op(OpAnd, U, x.un(OpBitcast, U, v), x.u(0x7fffffff)))
	}
	return x.sel(F, nan(a), x.f(0), x.sel(F, nan(b), x.f(0), same))
}

// mapFn is f over operands a. A division is the device's own where exact
// says that suffices (the device's is correctly rounded, or the op asks for
// no more: graph.Attrs.Exact), else correctly rounded in integers.
func (x *exprs) mapFn(f graph.MapFn, a []int, exact bool) (int, error) {
	F := ir.F32
	switch f {
	case graph.MapAbs:
		return x.abs(a[0]), nil
	case graph.MapRound:
		return x.round(a[0]), nil
	case graph.MapRecip:
		if exact {
			return x.op(OpDiv, F, x.f(1), a[0]), nil
		}
		return x.recip(a[0]), nil
	case graph.MapAdd:
		return x.op(OpAdd, F, a[0], a[1]), nil
	case graph.MapSub:
		return x.op(OpSub, F, a[0], a[1]), nil
	case graph.MapMul:
		return x.op(OpMul, F, a[0], a[1]), nil
	case graph.MapDiv:
		if exact {
			return x.op(OpDiv, F, a[0], a[1]), nil
		}
		return x.div(a[0], a[1]), nil
	case graph.MapMax:
		return x.op(OpMax, F, a[0], a[1]), nil
	case graph.MapMin:
		return x.op(OpMin, F, a[0], a[1]), nil
	case graph.MapExp:
		return x.un(OpExp, F, a[0]), nil
	case graph.MapSigmoid:
		return x.sigmoid(a[0]), nil
	case graph.MapSoftplus:
		return x.softplus(a[0]), nil
	case graph.MapSqrt:
		return x.un(OpSqrt, F, a[0]), nil
	case graph.MapWhere:
		return x.sel(F, x.op(OpLess, ir.Pred, x.f(0), a[0]), a[1], a[2]), nil
	case graph.MapLess:
		return x.sel(F, x.op(OpLess, ir.Pred, a[0], a[1]), x.f(1), x.f(0)), nil
	case graph.MapFma:
		return x.fma(a[0], a[1], a[2]), nil
	case graph.MapExpm1:
		return x.expm1(a[0]), nil
	case graph.MapTanh:
		return x.tanh(a[0]), nil
	case graph.MapErf:
		return x.erf(a[0]), nil
	case graph.MapEqual:
		return x.equal(a[0], a[1], false), nil
	case graph.MapLog:
		return x.log(a[0]), nil
	case graph.MapFloor:
		return x.floor(a[0]), nil
	case graph.MapCeil:
		return x.neg(x.floor(x.neg(a[0]))), nil
	case graph.MapTrunc:
		return x.trunc(a[0]), nil
	case graph.MapRoundEven:
		return x.roundEven(a[0]), nil
	case graph.MapF32:
		// The device's arithmetic is binary32.
		return a[0], nil
	case graph.MapSin:
		return x.sinCos(a[0], false), nil
	case graph.MapCos:
		return x.sinCos(a[0], true), nil
	case graph.MapAtan2:
		return x.atan2(a[0], a[1], exact), nil
	}
	return 0, fmt.Errorf("no formula for the map %v", f)
}

// wordFn is f over words a, as an expression into words states it: sums,
// differences and products modulo 2^32, a comparison 1 or 0, a choice by a
// nonzero word. Equality is the xor's bits, a choice a product by them;
// less is the one compare, a predicate selecting 1 or 0.
func (x *exprs) wordFn(f graph.MapFn, a []int) (int, error) {
	U := ir.U32
	switch f {
	case graph.MapAdd:
		return x.op(OpAdd, U, a[0], a[1]), nil
	case graph.MapSub:
		return x.op(OpSub, U, a[0], a[1]), nil
	case graph.MapMul:
		return x.op(OpMul, U, a[0], a[1]), nil
	case graph.MapMax:
		return x.op(OpMax, U, a[0], a[1]), nil
	case graph.MapMin:
		return x.op(OpMin, U, a[0], a[1]), nil
	case graph.MapRem:
		return x.op(OpRem, U, a[0], a[1]), nil
	case graph.MapAnd:
		return x.op(OpAnd, U, a[0], a[1]), nil
	case graph.MapOr:
		return x.op(OpOr, U, a[0], a[1]), nil
	case graph.MapXor:
		return x.op(OpXor, U, a[0], a[1]), nil
	case graph.MapShl:
		return x.op(OpShl, U, a[0], a[1]), nil
	case graph.MapShr:
		return x.op(OpShr, U, a[0], a[1]), nil
	case graph.MapEqual:
		return x.op(OpSub, U, x.u(1), x.op(OpMin, U, x.op(OpXor, U, a[0], a[1]), x.u(1))), nil
	case graph.MapLess:
		return x.sel(U, x.op(OpLess, ir.Pred, a[0], a[1]), x.u(1), x.u(0)), nil
	case graph.MapWhere:
		p := x.op(OpMin, U, a[0], x.u(1))
		return x.op(OpAdd, U, a[2], x.op(OpMul, U, p, x.op(OpSub, U, a[1], a[2]))), nil
	}
	return 0, fmt.Errorf("no formula for the map %v over words", f)
}

// decomposeMap is an elementwise function of its operands -- its inputs,
// then its bound vector, then its constant -- an operand narrower than the
// output read at element i/(w/n), an index row read as its float. The bound
// vector (a stored table of several rows its elements in order) is its
// Width elements from Offset where Width is set, and one such element is a
// scalar read at a fixed place.
func decomposeMap(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.Out) != 1 || len(o.Weight) > 1 {
		return nil, fmt.Errorf("a map of %d outputs, %d weights", len(o.Out), len(o.Weight))
	}
	if e := c.Graph.Values[o.Out[0]].Elem; e != graph.ElemF32 && e != graph.ElemI8 {
		return nil, fmt.Errorf("a map to %s values", c.Graph.Values[o.Out[0]].Name)
	}
	sh := c.rows(o.Out[0])
	R, W := sh[0], sh[1]
	var x exprs
	r, i := x.coord(0), x.coord(1)
	at := func(j, n int) (int, error) {
		if n <= 0 || W%n != 0 {
			return 0, fmt.Errorf("an operand of %d elements under a map of %d", n, W)
		}
		e := i
		switch {
		case n == 1:
			e = x.u(0)
		case n != W:
			e = x.op(OpDiv, ir.U32, i, x.u(uint32(W/n)))
		}
		return x.at(j, []int{R, n}, r, e), nil
	}
	// Two index rows compared are compared as their integers.
	ints := o.Attr.Fn == graph.MapEqual && len(o.In) == 2 && len(o.Weight) == 0
	for _, v := range o.In {
		ints = ints && c.Graph.Values[v].Elem == graph.ElemU32
	}
	var in []Operand
	var args []int
	for _, v := range o.In {
		a, err := at(len(in), c.width(v))
		if err != nil {
			return nil, err
		}
		if c.Graph.Values[v].Elem == graph.ElemU32 && !ints {
			// An index row reads as its float, as main's map takes it.
			a = x.un(OpCvtF32, ir.F32, x.un(OpBitcast, ir.I32, a))
		}
		in, args = append(in, c.value(v)), append(args, a)
	}
	for _, w := range o.Weight {
		// A stored table of several rows is read as its elements in order.
		K := w.K * max(w.Rows, 1)
		n, off, window := K, 0, o.Attr.Width > 0
		if window {
			n, off = o.Attr.Width, o.Attr.Offset
			if off < 0 || off+n > K {
				return nil, fmt.Errorf("a window of %d from %d on a vector of %d", n, off, K)
			}
		}
		var e int
		if window && n == 1 {
			e = x.u(uint32(off))
		} else {
			e = i
			if n != W {
				if n <= 0 || W%n != 0 {
					return nil, fmt.Errorf("a vector of %d under a map of %d", n, W)
				}
				e = x.op(OpDiv, ir.U32, i, x.u(uint32(W/n)))
			}
			if off > 0 {
				e = x.op(OpAdd, ir.U32, e, x.u(uint32(off)))
			}
		}
		args = append(args, x.at(len(in), []int{K}, e))
		in = append(in, Operand{Kind: OperandVector, Role: w.Role, Name: w.Role.String()})
	}
	n := o.Attr.Fn.Arity()
	byConst := len(args) < n
	if byConst {
		args = append(args, x.f(float32(o.Attr.Const)))
	}
	if len(args) != n {
		return nil, fmt.Errorf("a %v of %d operands", o.Attr.Fn, len(args))
	}
	if o.Attr.Fn == graph.MapDiv && byConst && o.Attr.Const == 127 && !c.exactDiv {
		// A division by 127 is correctly rounded in integers: |a|'s, with
		// a's sign.
		U := ir.U32
		q := x.un(OpBitcast, U, x.scale(x.abs(args[0])))
		x.un(OpBitcast, ir.F32, x.op(OpAdd, U, q, x.op(OpAnd, U, x.un(OpBitcast, U, args[0]), x.u(0x80000000))))
	} else if ints {
		x.equal(args[0], args[1], true)
	} else if _, err := x.mapFn(o.Attr.Fn, args, c.exactDiv || !o.Attr.Exact); err != nil {
		return nil, err
	}
	return []Prim{{Kind: PrimMap, Shape: sh, In: in, Out: c.value(o.Out[0]), Expr: x.e}}, nil
}

// decomposeLayerNorm is a LayerNorm over each row: the row's mean, its
// variance about the mean, then each element's deviation over the root of
// the variance plus Eps, times the weight, plus the bias where there is one.
func decomposeLayerNorm(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) < 1 || len(o.Weight) > 2 {
		return nil, fmt.Errorf("a layer norm of %d weights", len(o.Weight))
	}
	F := ir.F32
	sh := c.rows(o.In[0])
	R, W := sh[0], sh[1]
	name := c.Graph.Values[o.Out[0]].Name
	sum := Operand{Kind: OperandScratch, Name: name + ".sum"}
	dev := Operand{Kind: OperandScratch, Name: name + ".devsq"}
	x := c.value(o.In[0])
	vec := func(w graph.Binding) Operand {
		return Operand{Kind: OperandVector, Role: w.Role, Name: w.Role.String()}
	}

	var s exprs
	s.at(0, sh, s.coord(0), s.coord(1))

	var v exprs
	vr := v.coord(0)
	d := v.op(OpSub, F, v.at(0, sh, vr, v.coord(1)), v.op(OpMul, F, v.at(1, []int{R}, vr), v.f(1/float32(W))))
	v.op(OpMul, F, d, d)

	var m exprs
	r, i := m.coord(0), m.coord(1)
	y := m.op(OpSub, F, m.at(0, sh, r, i), m.op(OpMul, F, m.at(1, []int{R}, r), m.f(1/float32(W))))
	vv := m.op(OpMul, F, m.at(2, []int{R}, r), m.f(1/float32(W)))
	y = m.op(OpMul, F, y, m.op(OpDiv, F, m.f(1), m.un(OpSqrt, F, m.op(OpAdd, F, vv, m.f(float32(o.Attr.Eps))))))
	y = m.op(OpMul, F, y, m.at(3, []int{W}, i))
	in := []Operand{x, sum, dev, vec(o.Weight[0])}
	if len(o.Weight) == 2 {
		m.op(OpAdd, F, y, m.at(4, []int{W}, i))
		in = append(in, vec(o.Weight[1]))
	}
	return []Prim{
		{Kind: PrimReduce, Shape: sh, In: []Operand{x}, Out: sum, Combine: OpAdd, Expr: s.e},
		{Kind: PrimReduce, Shape: sh, In: []Operand{x, sum}, Out: dev, Combine: OpAdd, Expr: v.e},
		{Kind: PrimMap, Shape: sh, In: in, Out: c.value(o.Out[0]), Expr: m.e},
	}, nil
}

// decomposeScale is the row times the stored scalar.
func decomposeScale(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 1 {
		return nil, fmt.Errorf("a scale of %d operands, %d weights", len(o.In), len(o.Weight))
	}
	sh := c.rows(o.Out[0])
	var x exprs
	x.op(OpMul, ir.F32, x.at(0, sh, x.coord(0), x.coord(1)), x.at(1, []int{1}, x.u(0)))
	return []Prim{{Kind: PrimMap, Shape: sh, In: []Operand{c.value(o.In[0]),
		{Kind: OperandVector, Role: o.Weight[0].Role, Name: o.Weight[0].Role.String()}}, Out: c.value(o.Out[0]), Expr: x.e}}, nil
}

// decomposeSlice copies Width elements from Offset: of each row, of each
// head of HeadDim where it is set, or of the bound vector where the op has
// no input.
func decomposeSlice(o graph.Op, c *Context) ([]Prim, error) {
	a := o.Attr
	if len(o.Out) != 1 || a.Width < 1 || len(o.In) > 1 || (len(o.In) == 0) != (len(o.Weight) == 1) {
		return nil, fmt.Errorf("a slice of %d operands, %d weights", len(o.In), len(o.Weight))
	}
	U := ir.U32
	sh := c.rows(o.Out[0])
	var x exprs
	r, e := x.coord(0), x.coord(1)
	if len(o.In) == 0 {
		w := o.Weight[0]
		n := w.K * max(1, w.Rows)
		if a.HeadDim > 0 {
			// Each head of HeadDim of the table.
			if n%a.HeadDim != 0 || a.Offset < 0 || a.Offset+a.Width > a.HeadDim || sh[1] != n/a.HeadDim*a.Width {
				return nil, fmt.Errorf("a slice of %d from %d of each head of %d of a table of %d into %d", a.Width, a.Offset, a.HeadDim, n, sh[1])
			}
			var hx exprs
			h, e := hx.op(OpDiv, U, hx.coord(1), hx.u(uint32(a.Width))), hx.op(OpRem, U, hx.coord(1), hx.u(uint32(a.Width)))
			hx.load(0, hx.op(OpAdd, U, hx.op(OpMul, U, h, hx.u(uint32(a.HeadDim))), hx.op(OpAdd, U, hx.u(uint32(a.Offset)), e)))
			return []Prim{{Kind: PrimMap, Shape: []int{sh[0], n / a.HeadDim * a.Width}, In: []Operand{{Kind: OperandVector, Role: w.Role, Name: w.Role.String()}},
				Out: c.value(o.Out[0]), Expr: hx.e, Facts: Facts{Extents: map[int]int{0: n}}}}, nil
		}
		if sh[1] != a.Width {
			return nil, fmt.Errorf("a slice of %d from a table into %d", a.Width, sh[1])
		}
		if a.Offset+a.Width > n {
			return nil, fmt.Errorf("a slice of %d from %d of a table of %d", a.Width, a.Offset, n)
		}
		x.load(0, x.op(OpAdd, U, x.u(uint32(a.Offset)), e))
		return []Prim{{Kind: PrimMap, Shape: sh, In: []Operand{{Kind: OperandVector, Role: w.Role, Name: w.Role.String()}},
			Out: c.value(o.Out[0]), Expr: x.e, Facts: Facts{Extents: map[int]int{0: n}}}}, nil
	}
	if a.HeadDim > 0 {
		return decomposeHeadSlice(o, c)
	}
	in := c.rows(o.In[0])
	switch {
	case a.Offset+a.Width > in[1]:
		return nil, fmt.Errorf("a slice of %d from %d of %d", a.Width, a.Offset, in[1])
	case sh[1] != a.Width:
		return nil, fmt.Errorf("a slice of %d into %d", a.Width, sh[1])
	}
	x.at(0, in, r, x.op(OpAdd, U, x.u(uint32(a.Offset)), e))
	return []Prim{{Kind: PrimMap, Shape: sh, In: []Operand{c.value(o.In[0])}, Out: c.value(o.Out[0]), Expr: x.e}}, nil
}

// decomposeHeadSlice copies Width elements from Offset of each head of
// HeadDim in a row. Its space is the row, the head and the element, so no head
// is found by dividing: a head of any width forms on a device with no integer
// division by a constant.
func decomposeHeadSlice(o graph.Op, c *Context) ([]Prim, error) {
	a := o.Attr
	in, out := c.rows(o.In[0]), c.rows(o.Out[0])
	if in[1]%a.HeadDim != 0 || a.Offset < 0 || a.Offset+a.Width > a.HeadDim {
		return nil, fmt.Errorf("a slice of %d from %d in heads of %d", a.Width, a.Offset, a.HeadDim)
	}
	heads := in[1] / a.HeadDim
	if out[1] != heads*a.Width {
		return nil, fmt.Errorf("a slice of %d into %d", heads*a.Width, out[1])
	}
	U := ir.U32
	var x exprs
	r, h, e := x.coord(0), x.coord(1), x.coord(2)
	x.at(0, in, r, x.op(OpAdd, U, x.op(OpMul, U, h, x.u(uint32(a.HeadDim))), x.op(OpAdd, U, x.u(uint32(a.Offset)), e)))
	return []Prim{{Kind: PrimMap, Shape: []int{out[0], heads, a.Width}, In: []Operand{c.value(o.In[0])}, Out: c.value(o.Out[0]), Expr: x.e}}, nil
}

// decomposeTile is the row repeated: element i of the output its input's
// element i mod Span (the whole row where Span is 0).
func decomposeTile(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 0 {
		return nil, fmt.Errorf("a tile of %d operands", len(o.In))
	}
	in, sh := c.rows(o.In[0]), c.rows(o.Out[0])
	span := o.Attr.Span
	if span == 0 {
		span = in[1]
	}
	if span < 1 || span > in[1] || sh[1]%span != 0 {
		return nil, fmt.Errorf("a tile of %d over a row of %d into %d", span, in[1], sh[1])
	}
	var x exprs
	x.at(0, in, x.coord(0), x.op(OpRem, ir.U32, x.coord(1), x.u(uint32(span))))
	return []Prim{{Kind: PrimMap, Shape: sh, In: []Operand{c.value(o.In[0])}, Out: c.value(o.Out[0]), Expr: x.e}}, nil
}

// decomposePad is the row widened with zeros: element i of the output its
// input's element i below the input's width, zero past it.
func decomposePad(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 0 || c.width(o.Out[0]) < c.width(o.In[0]) {
		return nil, fmt.Errorf("a pad of %d operands into %d", len(o.In), c.width(o.Out[0]))
	}
	in, sh := c.rows(o.In[0]), c.rows(o.Out[0])
	U := ir.U32
	var x exprs
	r, e := x.coord(0), x.coord(1)
	inside := x.op(OpLess, ir.Pred, e, x.u(uint32(in[1])))
	v := x.at(0, in, r, x.sel(U, inside, e, x.u(0)))
	x.sel(ir.F32, inside, v, x.f(0))
	return []Prim{{Kind: PrimMap, Shape: sh, In: []Operand{c.value(o.In[0])}, Out: c.value(o.Out[0]), Expr: x.e}}, nil
}

// decomposeConcat is its inputs end to end: each input's elements at its
// offset, one store a input; joined head by head, each input's head at its
// offset within the output's head.
func decomposeConcat(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.Out) == 1 {
		if _, ok := c.concatPieces(o.Out[0]); ok {
			return nil, nil
		}
	}
	return decomposeConcatMade(o, c)
}

// decomposeConcatMade is decomposeConcat where the join is always made.
func decomposeConcatMade(o graph.Op, c *Context) ([]Prim, error) {
	H := max(1, o.Attr.NHead)
	if len(o.In) < 1 || len(o.Out) != 1 || len(o.Weight) != 0 || c.width(o.Out[0])%H != 0 {
		return nil, fmt.Errorf("a concatenation of %d operands in %d heads", len(o.In), H)
	}
	U := ir.U32
	out := c.value(o.Out[0])
	osh := c.rows(o.Out[0])
	ohd := osh[1] / H
	var prims []Prim
	off := 0
	for _, v := range o.In {
		sh := c.rows(v)
		if sh[1]%H != 0 {
			return nil, fmt.Errorf("a concatenation of a row of %d in %d heads", sh[1], H)
		}
		hd := sh[1] / H
		var x exprs
		var p Prim
		if H == 1 {
			r, i := x.coord(0), x.coord(1)
			val := x.at(0, sh, r, i)
			at := x.op(OpAdd, U, x.u(uint32(off)), i)
			p = Prim{Kind: PrimMap, Shape: sh, In: []Operand{c.value(v)}, Expr: x.e,
				Stores: []PrimStore{{Out: out, Ax: []int{r, at}, Ext: osh, Value: val}}}
		} else {
			r, h, i := x.coord(0), x.coord(1), x.coord(2)
			val := x.at(0, sh, r, x.op(OpAdd, U, x.op(OpMul, U, h, x.u(uint32(hd))), i))
			at := x.op(OpAdd, U, x.op(OpMul, U, h, x.u(uint32(ohd))), x.op(OpAdd, U, x.u(uint32(off)), i))
			p = Prim{Kind: PrimMap, Shape: []int{sh[0], H, hd}, In: []Operand{c.value(v)}, Expr: x.e,
				Stores: []PrimStore{{Out: out, Ax: []int{r, at}, Ext: osh, Value: val}}}
		}
		prims = append(prims, p)
		off += hd
	}
	if off != ohd {
		return nil, fmt.Errorf("a concatenation of %d into heads of %d", off, ohd)
	}
	return prims, nil
}

// concatPieces is the inputs of the concatenation that makes v, where it is
// never made: every op reading v is a head norm whose heads are whole inputs
// (decomposeConcatHeadNorm), and the graph does not hand v on. A head norm
// reads one head at a time, so each of its heads is its inputs' rows.
func (c *Context) concatPieces(v graph.ValueID) ([]graph.ValueID, bool) {
	if slices.Contains(c.Graph.Out, v) {
		return nil, false
	}
	var cat *graph.Op
	for i := range c.Graph.Ops {
		if o := &c.Graph.Ops[i]; slices.Contains(o.Out, v) {
			cat = o
			break
		}
	}
	if cat == nil || cat.Kind != graph.OpConcat || len(cat.In) < 2 || len(cat.Weight) != 0 || max(1, cat.Attr.NHead) != 1 {
		return nil, false
	}
	w, rows := c.width(cat.In[0]), c.rows(cat.In[0])[0]
	for _, in := range cat.In {
		if c.width(in) != w || c.rows(in)[0] != rows {
			return nil, false
		}
	}
	readers := 0
	for i := range c.Graph.Ops {
		o := &c.Graph.Ops[i]
		if !slices.Contains(o.In, v) {
			continue
		}
		if o.Kind != graph.OpHeadNorm || len(o.In) != 1 || len(o.Weight) != 0 || o.Attr.HeadDim%w != 0 || len(cat.In)%(o.Attr.HeadDim/w) != 0 {
			return nil, false
		}
		readers++
	}
	return cat.In, readers > 0
}

// decomposeConcatHeadNorm is a head norm over a row of whole inputs joined
// (concatPieces): each input's row summed in squares by a reduction of its
// own, the reductions apart for Siblings to join in one launch of a workgroup
// each, and the normalised heads stored to the output's by one map reading
// the inputs, so the joined row is never made.
func decomposeConcatHeadNorm(o graph.Op, c *Context, ins []graph.ValueID) []Prim {
	F, U := ir.F32, ir.U32
	H, D := len(ins), o.Attr.HeadDim
	sh := c.rows(ins[0])
	R, w := sh[0], sh[1]
	g := D / w
	osh := c.rows(o.Out[0])
	name := c.Graph.Values[o.Out[0]].Name
	sums := make([]Operand, H/g)
	var prims []Prim
	for h := range sums {
		sums[h] = Operand{Kind: OperandScratch, Name: fmt.Sprintf("%s.sumsq.%d", name, h)}
		var s exprs
		var in []Operand
		acc := -1
		for j := range g {
			in = append(in, c.value(ins[h*g+j]))
			xs := s.at(j, sh, s.coord(0), s.coord(1))
			sq := s.op(OpMul, F, xs, xs)
			if acc < 0 {
				acc = sq
			} else {
				acc = s.op(OpAdd, F, acc, sq)
			}
		}
		prims = append(prims, Prim{Kind: PrimReduce, Shape: sh, In: in, Out: sums[h], Combine: OpAdd, Expr: s.e})
	}
	var m exprs
	r, i := m.coord(0), m.coord(1)
	var in []Operand
	for _, v := range ins {
		in = append(in, c.value(v))
	}
	in = append(in, sums...)
	out := c.value(o.Out[0])
	var stores []PrimStore
	for j := range ins {
		ms := m.op(OpMul, F, m.at(H+j/g, []int{R}, r), m.f(1/float32(D)))
		inv := m.op(OpDiv, F, m.f(1), m.un(OpSqrt, F, m.op(OpAdd, F, ms, m.f(float32(o.Attr.Eps)))))
		y := m.op(OpMul, F, m.at(j, sh, r, i), inv)
		at := m.op(OpAdd, U, m.u(uint32(j*w)), i)
		stores = append(stores, PrimStore{Out: out, Ax: []int{r, at}, Ext: osh, Value: y})
	}
	return append(prims, Prim{Kind: PrimMap, Shape: sh, In: in, Expr: m.e, Stores: stores})
}

// decomposePool is the step's live rows pooled into every row: the first
// row's, the last live one's, or their mean -- their sum in order over the
// live count. The live count is the positions table's first word.
func decomposePool(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || c.width(o.In[0]) != c.width(o.Out[0]) {
		return nil, fmt.Errorf("a pool of %d operands", len(o.In))
	}
	U, F := ir.U32, ir.F32
	sh := c.rows(o.Out[0])
	R, W := sh[0], sh[1]
	in := []Operand{c.value(o.In[0]), TablePos.op()}
	facts := Facts{Extents: map[int]int{1: R + 1}}
	live := func(x *exprs) int { return x.op(OpMax, U, x.load(1, x.u(0)), x.u(1)) }
	if p := jlm.Pooling(o.Attr.Pooling); p == jlm.PoolCLS || p == jlm.PoolLast {
		var x exprs
		row := x.u(0)
		if p == jlm.PoolLast {
			row = x.op(OpSub, U, live(&x), x.u(1))
		}
		x.at(0, sh, row, x.coord(1))
		return []Prim{{Kind: PrimMap, Shape: sh, In: in, Out: c.value(o.Out[0]), Expr: x.e, Facts: facts}}, nil
	}
	sum := Operand{Kind: OperandScratch, Name: c.value(o.Out[0]).Name + ".sum", Temp: true}
	from := uint32(max(o.Attr.Offset, 0))
	var s exprs
	u := s.coord(2)
	v := s.at(0, sh, s.op(OpMin, U, u, s.u(uint32(R-1))), s.coord(1))
	if from > 0 {
		v = s.sel(F, s.op(OpLess, ir.Pred, u, s.u(from)), s.f(0), v)
	}
	s.sel(F, s.op(OpLess, ir.Pred, u, live(&s)), v, s.f(0))
	var m exprs
	cnt := live(&m)
	if from > 0 {
		cnt = m.op(OpMax, U, m.op(OpSub, U, cnt, m.op(OpMin, U, cnt, m.u(from))), m.u(1))
	}
	n := m.un(OpCvtF32, F, m.un(OpBitcast, ir.I32, cnt))
	m.op(OpDiv, F, m.at(0, []int{R, W}, m.coord(0), m.coord(1)), n)
	return []Prim{
		{Kind: PrimReduce, Shape: []int{R, W, R}, In: in, Out: sum, Combine: OpAdd, Expr: s.e, Facts: facts},
		{Kind: PrimMap, Shape: sh, In: []Operand{sum, TablePos.op()}, Out: c.value(o.Out[0]), Expr: m.e, Facts: facts},
	}, nil
}
