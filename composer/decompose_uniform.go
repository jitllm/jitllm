package composer

import (
	"fmt"
	"math"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// Philox2x32-10's round multiplier and key increment (Salmon et al.,
// "Parallel random numbers: as easy as 1, 2, 3", SC 2011).
const (
	philoxM = 0xD256D193
	philoxW = 0x9E3779B9
)

// decomposeUniform is OpUniform in words of 32 bits: Philox2x32-10 over the
// counter (the key, the position) keyed by the seed (philox), then the first
// word's top 24 bits over 2^24 -- exact in a float, so every device draws the
// same value.
func decomposeUniform(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 2 || len(o.Out) != 1 {
		return nil, fmt.Errorf("a uniform of %d inputs into %d outputs", len(o.In), len(o.Out))
	}
	W := c.width(o.In[0])
	if c.width(o.In[1]) != 2 || c.width(o.Out[0]) != W {
		return nil, fmt.Errorf("a uniform of %d keys under a counter of %d", W, c.width(o.In[1]))
	}
	U, R := ir.U32, c.Step.Rows
	keys, ctr, out := c.value(o.In[0]), c.value(o.In[1]), c.value(o.Out[0])
	keys.Elem, ctr.Elem = U, U
	state := Operand{Kind: OperandScratch, Name: out.Name + ".philox", Elem: U}
	prims := philox(R, W, ctr, &keys, state, func(x *exprs, r, w int) int { return x.at(0, []int{R, 2}, r, x.u(uint32(w))) })
	var x exprs
	ext := []int{R, 2 * W}
	x.uniform(x.at(0, ext, x.coord(0), x.coord(1)))
	return append(prims, Prim{Kind: PrimMap, Shape: []int{R, W}, In: []Operand{state}, Out: out, Expr: x.e}), nil
}

// decomposeGaussian is OpGaussian: Philox2x32-10 over each element's
// counter (its index in the result, the draw) keyed by the seed (philox),
// both words' uniforms through Box-Muller.
func decomposeGaussian(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 1 || len(o.Out) != 1 || c.width(o.In[0]) != 2 {
		return nil, fmt.Errorf("normals of %d inputs into %d outputs", len(o.In), len(o.Out))
	}
	U, F := ir.U32, ir.F32
	W, R := c.width(o.Out[0]), c.rows(o.Out[0])[0]
	ctr, out := c.value(o.In[0]), c.value(o.Out[0])
	ctr.Elem = U
	state := Operand{Kind: OperandScratch, Name: out.Name + ".philox", Elem: U}
	prims := philox(R, W, ctr, nil, state, func(x *exprs, _, w int) int { return x.at(0, []int{1, 2}, x.u(0), x.u(uint32(w))) })
	var x exprs
	r, e := x.coord(0), x.coord(1)
	ext := []int{R, 2 * W}
	u1 := x.uniform(x.at(0, ext, r, e))
	u2 := x.uniform(x.at(0, ext, r, x.op(OpAdd, U, e, x.u(uint32(W)))))
	rad := x.un(OpSqrt, F, x.op(OpMul, F, x.f(-2), x.log(x.op(OpSub, F, x.f(1), u1))))
	x.op(OpMul, F, rad, x.sinCos(x.op(OpMul, F, u2, x.f(2*math.Pi)), true))
	return append(prims, Prim{Kind: PrimMap, Shape: []int{R, W}, In: []Operand{state}, Out: out, Expr: x.e}), nil
}

// uniform is word w's top 24 bits over 2^24.
func (x *exprs) uniform(w int) int {
	F := ir.F32
	top := x.op(OpShr, ir.U32, w, x.u(8))
	return x.op(OpMul, F, x.un(OpCvtF32, F, x.un(OpBitcast, ir.I32, top)), x.f(1.0/(1<<24)))
}

// philox is Philox2x32-10 over R rows of W counters into state, two words a
// counter (its first words, then its second): a map a round small enough for
// a CPU's registers, each round's 32x32 product as four limbs of 16 bits
// (limbProduct) and its two words kept in state for the next. The counter's
// first word is keys' element where keys is set, the element's index in the
// rows where not; its second word and the key are ctr's words 1 and 0, read
// by word(x, r, w) from operand 0. An element's index is a constant where
// the rows are one element, so its first round runs in the second's map,
// which then stores no word the constants alone make.
func philox(R, W int, ctr Operand, keys *Operand, state Operand, word func(x *exprs, r, w int) int) []Prim {
	U := ir.U32
	ext := []int{R, 2 * W}
	round := func(x *exprs, r, x0, x1, n int) (int, int) {
		k := x.op(OpAdd, U, word(x, r, 0), x.u(uint32(n*philoxW)))
		p := limbProduct(x, x0, philoxM)
		hi := x.op(OpAdd, U, p[2], x.op(OpShl, U, p[3], x.u(16)))
		lo := x.op(OpAdd, U, p[0], x.op(OpShl, U, p[1], x.u(16)))
		return x.op(OpXor, U, x.op(OpXor, U, hi, k), x1), lo
	}
	var prims []Prim
	for n := range 10 {
		if n == 0 && keys == nil {
			continue
		}
		var x exprs
		r, e := x.coord(0), x.coord(1)
		e1 := x.op(OpAdd, U, e, x.u(uint32(W)))
		in := []Operand{ctr}
		var x0, x1 int
		switch {
		case n == 0:
			in = append(in, *keys)
			x0, x1 = x.at(1, []int{R, W}, r, e), word(&x, r, 1)
		case n == 1 && keys == nil:
			x0, x1 = round(&x, r, x.op(OpAdd, U, x.op(OpMul, U, r, x.u(uint32(W))), e), word(&x, r, 1), 0)
		default:
			in = append(in, state)
			x0, x1 = x.at(1, ext, r, e), x.at(1, ext, r, e1)
		}
		y0, lo := round(&x, r, x0, x1, n)
		prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, W}, In: in, Expr: x.e, Stores: []PrimStore{
			{Out: state, Ax: []int{r, e}, Ext: ext, Value: y0},
			{Out: state, Ax: []int{r, e1}, Ext: ext, Value: lo},
		}})
	}
	return prims
}

const limb16 = 0xFFFF

// limbProduct is id times m modulo 2^64, as four limbs of 16 bits, a
// column at a time: each product of the id's halves by m's limbs is formed
// where its column reads it, so few words are live at once.
func limbProduct(x *exprs, id int, m uint64) [4]int {
	U := ir.U32
	half := func(i int) int {
		if i == 0 {
			return x.op(OpAnd, U, id, x.u(limb16))
		}
		return x.op(OpShr, U, id, x.u(16))
	}
	term := func(i, k int) int { return x.op(OpMul, U, half(i), x.u(uint32(m>>(16*k)&limb16))) }
	var limbs [4]int
	carry := x.u(0)
	for q := range limbs {
		sum := carry
		for i := range 2 {
			if k := q - i; k >= 0 && m>>(16*k)&limb16 != 0 {
				sum = x.op(OpAdd, U, sum, x.op(OpAnd, U, term(i, k), x.u(limb16)))
			}
			if k := q - 1 - i; k >= 0 && m>>(16*k)&limb16 != 0 {
				sum = x.op(OpAdd, U, sum, x.op(OpShr, U, term(i, k), x.u(16)))
			}
		}
		limbs[q], carry = x.op(OpAnd, U, sum, x.u(limb16)), x.op(OpShr, U, sum, x.u(16))
	}
	return limbs
}
