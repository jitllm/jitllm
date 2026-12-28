package composer

import (
	"fmt"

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
// counter (the key, the position) keyed by the seed, a map a round small
// enough for a CPU's registers, each round's 32x32 product as four limbs of
// 16 bits (limbProduct) and its two words kept in a scratch for the next,
// which writes the other of two: a kernel's surplus threads repeat its last
// key, so a round that wrote what it read could run that key's round twice.
// Then the first word's top 24 bits over 2^24 -- exact in a float, so every
// device draws the same value.
func decomposeUniform(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 2 || len(o.Out) != 1 {
		return nil, fmt.Errorf("a uniform of %d inputs into %d outputs", len(o.In), len(o.Out))
	}
	W := c.width(o.In[0])
	if c.width(o.In[1]) != 2 || c.width(o.Out[0]) != W {
		return nil, fmt.Errorf("a uniform of %d keys under a counter of %d", W, c.width(o.In[1]))
	}
	U, F, R := ir.U32, ir.F32, c.Step.Rows
	keys, ctr, out := c.value(o.In[0]), c.value(o.In[1]), c.value(o.Out[0])
	keys.Elem, ctr.Elem = U, U
	states := [2]Operand{
		{Kind: OperandScratch, Name: out.Name + ".philox0", Elem: U},
		{Kind: OperandScratch, Name: out.Name + ".philox1", Elem: U},
	}
	ext := []int{R, 2 * W}
	var prims []Prim
	for round := range 10 {
		var x exprs
		r, e := x.coord(0), x.coord(1)
		e1 := x.op(OpAdd, U, e, x.u(uint32(W)))
		var x0, x1 int
		state, next := states[(round+1)%2], states[round%2]
		in := []Operand{ctr}
		if round == 0 {
			in = append(in, keys)
			x0, x1 = x.at(1, []int{R, W}, r, e), x.at(0, []int{R, 2}, r, x.u(1))
		} else {
			in = append(in, state)
			x0, x1 = x.at(1, ext, r, e), x.at(1, ext, r, e1)
		}
		k := x.op(OpAdd, U, x.at(0, []int{R, 2}, r, x.u(0)), x.u(uint32(round*philoxW)))
		p := limbProduct(&x, x0, philoxM)
		hi := x.op(OpAdd, U, p[2], x.op(OpShl, U, p[3], x.u(16)))
		lo := x.op(OpAdd, U, p[0], x.op(OpShl, U, p[1], x.u(16)))
		y0 := x.op(OpXor, U, x.op(OpXor, U, hi, k), x1)
		prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, W}, In: in, Expr: x.e, Stores: []PrimStore{
			{Out: next, Ax: []int{r, e}, Ext: ext, Value: y0},
			{Out: next, Ax: []int{r, e1}, Ext: ext, Value: lo},
		}})
	}
	var x exprs
	r, e := x.coord(0), x.coord(1)
	top := x.op(OpShr, U, x.at(0, ext, r, e), x.u(8))
	x.op(OpMul, F, x.un(OpCvtF32, F, x.un(OpBitcast, ir.I32, top)), x.f(1.0/(1<<24)))
	return append(prims, Prim{Kind: PrimMap, Shape: []int{R, W}, In: []Operand{states[1]}, Out: out, Expr: x.e}), nil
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
