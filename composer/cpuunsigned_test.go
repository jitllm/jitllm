package composer

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// compareWords are the words on both sides of 2^31 a compare is held at:
// zero, one, the largest and least words a signed compare orders the other
// way, the all-ones word a table states "none" by, and two words of each
// half.
func compareWords() []uint32 {
	return []uint32{0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 11, 0x90000000}
}

// comparePairs is every ordered pair of compareWords, the pairs a signed
// and an unsigned order disagree on first, so a few vectors of them part.
func comparePairs() [][2]uint32 {
	ws := compareWords()
	var across, same [][2]uint32
	for _, a := range ws {
		for _, b := range ws {
			if (a < b) != (int32(a) < int32(b)) {
				across = append(across, [2]uint32{a, b})
			} else {
				same = append(same, [2]uint32{a, b})
			}
		}
	}
	return append(across, same...)
}

// lessBits is the three compares' bits compareLess states, ordered as typ
// orders words: a < b, then a < 0xFFFFFFFF, then 0x80000000 < a.
func lessBits(typ ir.Type, a, b uint32) uint32 {
	less := func(x, y uint32) bool { return x < y }
	if typ == ir.I32 {
		less = func(x, y uint32) bool { return int32(x) < int32(y) }
	}
	var w uint32
	if less(a, b) {
		w |= 1
	}
	if less(a, 0xFFFFFFFF) {
		w |= 2
	}
	if less(0x80000000, a) {
		w |= 4
	}
	return w
}

// compareLess is the expression of x's words a and b, read as typ: a < b,
// a against the all-ones word and the top bit against a, each a bit of the
// word stored.
func compareLess(x *exprs, typ ir.Type, a, b int) int {
	U := ir.U32
	word := func(v uint32) int { return x.u(v) }
	if typ == ir.I32 {
		a, b = x.un(OpBitcast, typ, a), x.un(OpBitcast, typ, b)
		word = func(v uint32) int { return x.i(int32(v)) }
	}
	bit := func(c, v int) int { return x.sel(U, c, x.u(uint32(v)), x.u(0)) }
	return x.op(OpOr, U, x.op(OpOr, U, bit(x.op(OpLess, ir.Pred, a, b), 1),
		bit(x.op(OpLess, ir.Pred, a, word(0xFFFFFFFF)), 2)),
		bit(x.op(OpLess, ir.Pred, word(0x80000000), a), 4))
}

// TestCPUCompareFollowsItsType holds the CPU device's compare of two words
// to the order their IR type states, as the cards' lowerings compare them:
// a u32 unsigned, an i32 signed. It runs in a row map, where a row's words
// sit in general registers, and in a map over a row's elements, where they
// are vector lanes, at ragged widths from one pair to several vectors of
// them, each word against another, the all-ones word and the top bit, with
// guard words after the output. A u32 compared signed, or an i32 unsigned,
// orders every pair across 2^31 the other way.
func TestCPUCompareFollowsItsType(t *testing.T) { gateCPUCompareFollowsItsType(t, hostArm()) }
func gateCPUCompareFollowsItsType(t *testing.T, cpuOn cpuArm) {
	const guard = 16
	pairs := comparePairs()
	ran, parted := 0, 0
	for _, typ := range []ir.Type{ir.U32, ir.I32} {
		other := ir.I32
		if typ == ir.I32 {
			other = ir.U32
		}
		for _, n := range []int{1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 33, len(pairs)} {
			as, bs := make([]uint32, n), make([]uint32, n)
			for i, p := range pairs[:n] {
				as[i], bs[i] = p[0], p[1]
			}
			U := ir.U32
			g := &graph.Graph{Values: []graph.Value{{Name: "a", Width: n, Elem: graph.ElemU32}, {Name: "b", Width: n, Elem: graph.ElemU32}, {Name: "o", Width: n, Elem: graph.ElemU32}}}
			in := []Operand{{Kind: OperandValue, Value: 0, Name: "a", Elem: U}, {Kind: OperandValue, Value: 1, Name: "b", Elem: U}}
			out := Operand{Kind: OperandValue, Value: 2, Name: "o", Elem: U, Out: true}
			for _, c := range []struct {
				name  string
				shape []int
			}{
				{"a word a row", []int{n, 1}},
				{"a row's lanes", []int{1, n}},
			} {
				name := fmt.Sprintf("%v, %s, %d pairs", typ, c.name, n)
				var x exprs
				r, e := x.coord(0), x.coord(1)
				a, b := x.at(0, c.shape, r, e), x.at(1, c.shape, r, e)
				v := compareLess(&x, typ, a, b)
				p := Prim{Kind: PrimMap, Shape: c.shape, Expr: x.e, In: in,
					Stores: []PrimStore{{Out: out, Ax: []int{r, e}, Ext: c.shape, Value: v}}}
				got := make([]uint32, n+guard)
				for i := range got {
					got[i] = 0xdeadbeef
				}
				runCPUPrim(t, cpuOn, p, g, map[string][]uint32{"a": as, "b": bs, "o": got})
				bad := 0
				for i, pr := range pairs[:n] {
					want := lessBits(typ, pr[0], pr[1])
					if got[i] != want {
						bad++
						if bad <= 4 {
							t.Errorf("%s: %#x against %#x: bits %03b, want %03b", name, pr[0], pr[1], got[i], want)
						}
					}
					if want != lessBits(other, pr[0], pr[1]) {
						parted++
					}
				}
				for i, w := range got[n:] {
					if w != 0xdeadbeef {
						t.Errorf("%s: guard word %d past the output is %#x", name, i, w)
						break
					}
				}
				if bad > 0 {
					t.Errorf("%s: %d of %d pairs out of order", name, bad, n)
				}
				ran++
			}
		}
	}
	if parted == 0 {
		t.Fatal("the other type's order agrees with every pair: the gate cannot see a compare of the wrong sign")
	}
	t.Logf("%d forms held to their type's order; %d pair-bits part from the other type's", ran, parted)
}
