package composer

import (
	"math"

	"github.com/jitllm/jitllm/composer/ir"
)

// The parts of pi/2 a reduction subtracts in turn: the first two short
// enough that their products by a quadrant below 2^15 are exact, the third
// the rest (Cephes' DP1 to DP3 doubled).
const (
	halfPi1 = 1.5703125
	halfPi2 = 4.837512969970703125e-4
	halfPi3 = 7.54978995489188216e-8
)

// quadrant is a reduced to r = a - j*pi/2 within [-pi/4, pi/4], j the
// nearest integer to a*2/pi, and j's two low bits. The reduction is within
// 2^-24 of r for |a| below 2^14.
func (x *exprs) quadrant(a int) (r, q int) {
	F, U := ir.F32, ir.U32
	j := x.round(x.op(OpMul, F, a, x.f(float32(2/math.Pi))))
	r = x.fma(x.neg(j), x.f(halfPi1), a)
	r = x.fma(x.neg(j), x.f(halfPi2), r)
	r = x.fma(x.neg(j), x.f(halfPi3), r)
	jc := x.op(OpMax, F, x.op(OpMin, F, j, x.f(1<<24)), x.f(-1<<24))
	q = x.op(OpAnd, U, x.un(OpBitcast, U, x.un(OpCvtI32, ir.I32, jc)), x.u(3))
	return r, q
}

// sinCosR is sin r and cos r on [-pi/4, pi/4]: Cephes' sinf and cosf
// polynomials.
func (x *exprs) sinCosR(r int) (s, c int) {
	F := ir.F32
	z := x.op(OpMul, F, r, r)
	ps := x.fma(x.fma(x.f(-1.9515295891e-4), z, x.f(8.3321608736e-3)), z, x.f(-1.6666654611e-1))
	s = x.fma(x.op(OpMul, F, ps, z), r, r)
	pc := x.fma(x.fma(x.f(2.443315711809948e-5), z, x.f(-1.388731625493765e-3)), z, x.f(4.166664568298827e-2))
	c = x.fma(x.op(OpMul, F, pc, z), z, x.fma(x.f(-0.5), z, x.f(1)))
	return s, c
}

// sinCos is sin a, or cos a where cos: the quadrant's function of r, its
// sign the quadrant's. cos a is sin a a quadrant on.
func (x *exprs) sinCos(a int, cos bool) int {
	F, U := ir.F32, ir.U32
	r, q := x.quadrant(a)
	if cos {
		q = x.op(OpAnd, U, x.op(OpAdd, U, q, x.u(1)), x.u(3))
	}
	s, c := x.sinCosR(r)
	odd := x.op(OpLess, ir.Pred, x.u(0), x.op(OpAnd, U, q, x.u(1)))
	v := x.sel(F, odd, c, s)
	sign := x.op(OpShl, U, x.op(OpShr, U, q, x.u(1)), x.u(31))
	return x.un(OpBitcast, F, x.op(OpXor, U, x.un(OpBitcast, U, v), sign))
}

// atan2 is the angle of the point (b, a) from the x axis, in [-pi, pi]:
// t = min/max of |a| and |b| in [0, 1], past tan(pi/8) taken to (t-1)/(t+1)
// about pi/4, Cephes' atanf polynomial over it, then the octant's
// reflections. Both zero is 0 (pi where b is negative), both infinite t = 1;
// a's sign bit is the result's, so -0 keeps it; a NaN operand is NaN.
func (x *exprs) atan2(a, b int, exact bool) int {
	F, U, P := ir.F32, ir.U32, ir.Pred
	aa, ab := x.abs(a), x.abs(b)
	mn, mx := x.op(OpMin, F, aa, ab), x.op(OpMax, F, aa, ab)
	var t int
	if exact {
		t = x.op(OpDiv, F, mn, mx)
	} else {
		t = x.div(mn, mx)
	}
	inf := x.f(float32(math.Inf(1)))
	t = x.sel(F, x.op(OpLess, P, x.f(0), mx), t, x.f(0))
	t = x.sel(F, x.op(OpLess, P, mn, inf), t, x.f(1))
	far := x.op(OpLess, P, x.f(0.41421356237309503), t)
	u := x.sel(F, far, x.op(OpDiv, F, x.op(OpSub, F, t, x.f(1)), x.op(OpAdd, F, t, x.f(1))), t)
	z := x.op(OpMul, F, u, u)
	p := x.fma(x.fma(x.fma(x.f(8.05374449538e-2), z, x.f(-1.38776856032e-1)), z, x.f(1.99777106478e-1)), z, x.f(-3.33329491539e-1))
	v := x.fma(x.op(OpMul, F, p, z), u, u)
	v = x.sel(F, far, x.op(OpAdd, F, v, x.f(math.Pi/4)), v)
	v = x.sel(F, x.op(OpLess, P, ab, aa), x.op(OpSub, F, x.f(math.Pi/2), v), v)
	neg := x.op(OpLess, P, x.u(0), x.op(OpAnd, U, x.un(OpBitcast, U, b), x.u(0x80000000)))
	v = x.sel(F, neg, x.op(OpSub, F, x.f(math.Pi), v), v)
	v = x.un(OpBitcast, F, x.op(OpOr, U, x.un(OpBitcast, U, v), x.op(OpAnd, U, x.un(OpBitcast, U, a), x.u(0x80000000))))
	nan := func(w int) int {
		return x.op(OpLess, P, x.u(0x7f800000), x.op(OpAnd, U, x.un(OpBitcast, U, w), x.u(0x7fffffff)))
	}
	q := x.f(float32(math.NaN()))
	return x.sel(F, nan(a), q, x.sel(F, nan(b), q, v))
}
