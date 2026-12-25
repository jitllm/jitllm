package composer

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
)

// Reads, operand and mapOperands are what Operands was, without a slice of
// pointers a call: they state the same operands in the same order, and a
// load's axes are copied before the first one changes, because a node copied
// from another shares its axes' backing array with it.

// TestOperandReadersAgree is Reads, operandLen and operand stating one list
// for every shape of node: no operands, one, two, three, an exchange with and
// without a start, and a load or an MMA with axes.
func TestOperandReadersAgree(t *testing.T) {
	k := &Kernel{}
	nodes := []Node{
		{Op: OpConst, Type: ir.U32},
		{Op: OpSqrt, A: 4},
		{Op: OpAdd, A: 4, B: 5},
		{Op: OpFma, A: 4, B: 5, C: 6},
		{Op: OpExchange, A: 4, B: 5, C: -1},
		{Op: OpExchange, A: 4, B: 5, C: 6},
		{Op: OpLoad, A: 4},
		{Op: OpLoad, Ax: []int{4, 5, 6, 7, 8}},
		{Op: OpMMA, Ax: []int{4, 5, 6, 7}},
	}
	want := [][]int{nil, {4}, {4, 5}, {4, 5, 6}, {4, 5}, {4, 5, 6}, {4}, {4, 5, 6, 7, 8}, {4, 5, 6, 7}}
	for i := range nodes {
		nd := &nodes[i]
		var got []int
		for x := range k.Reads(nd) {
			got = append(got, x)
		}
		if !slices.Equal(got, want[i]) {
			t.Errorf("%v: Reads gives %v, want %v", nd.Op, got, want[i])
		}
		if operandLen(nd) != len(want[i]) {
			t.Errorf("%v: operandLen %d, want %d", nd.Op, operandLen(nd), len(want[i]))
		}
		for j, w := range want[i] {
			if operand(nd, j) != w {
				t.Errorf("%v: operand %d is %d, want %d", nd.Op, j, operand(nd, j), w)
			}
		}
		if len(want[i]) > 0 {
			setOperand(nd, len(want[i])-1, 99)
			if operand(nd, len(want[i])-1) != 99 {
				t.Errorf("%v: setOperand left the last operand at %d", nd.Op, operand(nd, len(want[i])-1))
			}
		}
	}
}

// TestMapOperandsKeepsACopiedNodesAxes is the reason mapOperands copies axes:
// a node copied from another reads the same array, and renumbering the copy
// must leave the original as it was. A mapping that changes nothing leaves the
// array where it was, with no copy made.
func TestMapOperandsKeepsACopiedNodesAxes(t *testing.T) {
	k := &Kernel{}
	orig := Node{Op: OpLoad, Ax: []int{1, 2, 3}}
	c := orig
	k.mapOperands(&c, func(x int) int { return x })
	if &c.Ax[0] != &orig.Ax[0] {
		t.Error("a mapping that changes nothing copied the axes")
	}
	k.mapOperands(&c, func(x int) int { return x + 10 })
	if !slices.Equal(c.Ax, []int{11, 12, 13}) {
		t.Errorf("the copy's axes are %v, want [11 12 13]", c.Ax)
	}
	if !slices.Equal(orig.Ax, []int{1, 2, 3}) {
		t.Errorf("mapping a copy rewrote the original's axes to %v", orig.Ax)
	}

	d := orig
	setOperand(&d, 1, 7)
	if !slices.Equal(orig.Ax, []int{1, 2, 3}) || !slices.Equal(d.Ax, []int{1, 7, 3}) {
		t.Errorf("setOperand on a copy: original %v, copy %v", orig.Ax, d.Ax)
	}
}

// TestCSEMergesEveryDuplicate is cse over enough nodes that its table
// probes: a thousand values each made twice, and a sum of each pair. The
// second of each is merged into the first, so the sums add a value to itself.
func TestCSEMergesEveryDuplicate(t *testing.T) {
	const n = 1000
	k := &Kernel{}
	out := k.buf(Buf{Operand: Operand{Kind: OperandScratch, Name: "out"}, Elem: ir.U32})
	var sums []int
	for v := range n {
		a, b := k.u32(v), k.u32(v)
		sums = append(sums, k.bin(OpAdd, ir.U32, a, b))
	}
	for _, s := range sums {
		k.Stores = append(k.Stores, Store{Buf: out, Ix: s, Val: s, At: -1})
	}
	if !k.cse(false) {
		t.Fatal("cse merged nothing")
	}
	k.compact()
	if want := 2 * n; len(k.Nodes) != want {
		t.Errorf("%d nodes left, want %d: a constant and a sum of it for each value", len(k.Nodes), want)
	}
	seen := map[int64]bool{}
	for _, nd := range k.Nodes {
		if nd.Op == OpConst {
			if seen[nd.Imm] {
				t.Errorf("constant %d is still made twice", nd.Imm)
			}
			seen[nd.Imm] = true
		}
	}
}

// TestCSELeavesAStoredLoadAlone is the rule that a load is merged only where
// nothing stores its buffer: two loads of one stored buffer are two reads.
func TestCSELeavesAStoredLoadAlone(t *testing.T) {
	k := &Kernel{}
	buf := k.buf(Buf{Operand: Operand{Kind: OperandScratch, Name: "x"}, Elem: ir.F32})
	ix := k.u32(0)
	a := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: buf, A: ix})
	b := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: buf, A: ix})
	k.Stores = append(k.Stores, Store{Buf: buf, Ix: ix, Val: a, At: -1}, Store{Buf: buf, Ix: ix, Val: b, At: -1})
	k.cse(true)
	if k.Stores[0].Val == k.Stores[1].Val {
		t.Error("two loads of a buffer the kernel stores were merged")
	}
	k.Stores = k.Stores[:0]
	other := k.buf(Buf{Operand: Operand{Kind: OperandScratch, Name: "y"}, Elem: ir.F32})
	c := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: other, A: ix})
	d := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: other, A: ix})
	k.Stores = append(k.Stores, Store{Buf: buf, Ix: ix, Val: c, At: -1}, Store{Buf: buf, Ix: ix, Val: d, At: -1})
	k.cse(true)
	if k.Stores[0].Val != k.Stores[1].Val {
		t.Error("two loads of a buffer nothing stores were not merged")
	}
}
