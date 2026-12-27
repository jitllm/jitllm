package composer

import (
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
)

// TestAffineTakesAnOffsetOnlyWhereTheSumCannotWrap states the loads
// immediates sees, each a load at x+1 over a buffer the loads' words
// index, and whether x's sum may take the 1 as its offset: where x cannot
// wrap -- counts, swizzles, a count's minimum with anything, differences
// whose subtrahend is bounded by the minuend's floor, a select's guarded
// arm, a difference the loops it is read in run no trip below, a fold of
// counts -- and not where it can.
func TestAffineTakesAnOffsetOnlyWhereTheSumCannotWrap(t *testing.T) {
	U := ir.U32
	cases := []struct {
		name string
		take bool
		x    func(k *Kernel, e, w int) int
	}{
		{"a coordinate", true, func(k *Kernel, e, w int) int { return e }},
		{"a word times four plus the coordinate", true, func(k *Kernel, e, w int) int { return k.bin(OpAdd, U, k.bin(OpMul, U, w, k.u32(4)), e) }},
		{"0 - min(word, 1)", false, func(k *Kernel, e, w int) int {
			return k.bin(OpSub, U, k.u32(0), k.bin(OpMin, U, w, k.u32(1)))
		}},
		{"1 - min(word, 1)", true, func(k *Kernel, e, w int) int {
			return k.bin(OpSub, U, k.u32(1), k.bin(OpMin, U, w, k.u32(1)))
		}},
		{"1 - min(word, 2)", false, func(k *Kernel, e, w int) int {
			return k.bin(OpSub, U, k.u32(1), k.bin(OpMin, U, w, k.u32(2)))
		}},
		{"1 - min(1, word - coordinate)", true, func(k *Kernel, e, w int) int {
			return k.bin(OpSub, U, k.u32(1), k.bin(OpMin, U, k.u32(1), k.bin(OpSub, U, w, e)))
		}},
		{"max(coordinate, word - 8)", false, func(k *Kernel, e, w int) int {
			return k.bin(OpMax, U, e, k.bin(OpSub, U, w, k.u32(8)))
		}},
		{"a word's swizzle, (word & 7) ^ coordinate", true, func(k *Kernel, e, w int) int {
			return k.bin(OpXor, U, k.bin(OpAnd, U, w, k.u32(7)), e)
		}},
		{"max(word, 1) - 1", true, func(k *Kernel, e, w int) int { return k.bin(OpSub, U, k.bin(OpMax, U, w, k.u32(1)), k.u32(1)) }},
		{"max(word, coordinate + 3) - 3", true, func(k *Kernel, e, w int) int {
			return k.bin(OpSub, U, k.bin(OpMax, U, w, k.bin(OpAdd, U, e, k.u32(3))), k.u32(3))
		}},
		{"max(word, coordinate + 3) - 4", false, func(k *Kernel, e, w int) int {
			return k.bin(OpSub, U, k.bin(OpMax, U, w, k.bin(OpAdd, U, e, k.u32(3))), k.u32(4))
		}},
		{"max(word, 1) - 2", false, func(k *Kernel, e, w int) int { return k.bin(OpSub, U, k.bin(OpMax, U, w, k.u32(1)), k.u32(2)) }},
		{"word - coordinate", false, func(k *Kernel, e, w int) int { return k.bin(OpSub, U, w, e) }},
		{"word < 8 ? word : word - 8", true, func(k *Kernel, e, w int) int {
			return k.add(Node{Op: OpSelect, Type: U, A: k.add(Node{Op: OpLess, Type: ir.Pred, A: w, B: k.u32(8)}), B: w, C: k.bin(OpSub, U, w, k.u32(8))})
		}},
		{"word < 4 ? word : word - 8", false, func(k *Kernel, e, w int) int {
			return k.add(Node{Op: OpSelect, Type: U, A: k.add(Node{Op: OpLess, Type: ir.Pred, A: w, B: k.u32(4)}), B: w, C: k.bin(OpSub, U, w, k.u32(8))})
		}},
		{"coordinate - 40 in a loop that runs no trip below 40", true, func(k *Kernel, e, w int) int {
			return k.bin(OpAdd, U, k.bin(OpSub, U, e, k.u32(40)), k.add(Node{Op: OpIter, Type: U, At: guarded(k, e, 40)}))
		}},
		{"coordinate - 40 in a loop that runs no trip below 32", false, func(k *Kernel, e, w int) int {
			return k.bin(OpAdd, U, k.bin(OpSub, U, e, k.u32(40)), k.add(Node{Op: OpIter, Type: U, At: guarded(k, e, 32)}))
		}},
		{"coordinate - 40 beside a loop's iteration it does not guard", false, func(k *Kernel, e, w int) int {
			guarded(k, e, 40)
			free := k.loop(4, -1)
			return k.bin(OpAdd, U, k.bin(OpSub, U, e, k.u32(40)), k.add(Node{Op: OpIter, Type: U, At: free}))
		}},
		{"a fold of words, read after its loop", true, func(k *Kernel, e, w int) int {
			f := k.add(Node{Op: OpFold, Type: U, At: k.loop(4, -1)})
			k.Nodes[f].A, k.Nodes[f].B = k.bin(OpAdd, U, f, w), e
			return k.bin(OpAdd, U, k.bin(OpMul, U, w, k.u32(4)), f)
		}},
		{"a fold stepping down by one", false, func(k *Kernel, e, w int) int {
			f := k.add(Node{Op: OpFold, Type: U, At: k.loop(4, -1)})
			k.Nodes[f].A, k.Nodes[f].B = k.bin(OpSub, U, f, k.u32(1)), e
			return f
		}},
		{"coordinate - 40 after the loop, its fold", false, func(k *Kernel, e, w int) int {
			l := guarded(k, e, 40)
			f := k.add(Node{Op: OpFold, Type: U, At: l})
			k.Nodes[f].A, k.Nodes[f].B = k.bin(OpAdd, U, f, k.u32(1)), k.u32(0)
			return k.bin(OpAdd, U, k.bin(OpSub, U, e, k.u32(40)), f)
		}},
	}
	for _, c := range cases {
		k := &Kernel{Name: "wrap", Space: []int{64}}
		e := k.add(Node{Op: OpCoord, Type: U})
		words := k.buf(Buf{Kind: BufIn, Elem: U, Extent: 64})
		w := k.add(Node{Op: OpLoad, Type: U, Buf: words, A: e})
		in := k.buf(Buf{Kind: BufIn, Elem: ir.F32, Extent: 1 << 20})
		x := c.x(k, e, w)
		ld := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: in, A: k.bin(OpAdd, U, x, k.u32(1))})
		k.immediates()
		took := k.Nodes[ld].Imm == 1 && k.Nodes[ld].A == x
		if took != c.take {
			t.Errorf("%s: the load took the offset %v, want %v", c.name, took, c.take)
		}
	}
}

// guarded is a loop of four trips that runs none where e < lo: its count
// a select on e < lo taking zero, as Siblings counts a share's element.
func guarded(k *Kernel, e, lo int) int {
	l := k.loop(4, -1)
	zero := k.u32(0)
	below := k.add(Node{Op: OpLess, Type: ir.Pred, A: e, B: k.u32(lo)})
	k.Loops[l].Count = k.add(Node{Op: OpSelect, Type: ir.U32, A: below, B: zero, C: k.u32(4)}) + 1
	return l
}
