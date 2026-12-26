package composer

import (
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
)

// TestRowSliceProvesEveryCorner: a producer making a row of 16 elements a
// workgroup, at a capacity of 64 rows, and a consumer whose workgroups take
// 8 rows each, 32 threads a row, reading a row's elements in a loop of
// taps. Where the loop's trip stops at the row's last element every read
// lies in the workgroup's rows and the pair slices; where its last trip
// reads one element past the row -- the next row's first, past the tile
// only from a tile's last row, by a few threads at one iteration of 17 --
// slicedRows refuses it.
//
// VIOLATION SIGNATURE. Check sampled points instead (slicedRows as it was:
// 64 points, each loop at a random iteration): the corner that reads the
// next tile is one point in 136, the sample misses it, and the pair is
// sliced.
func TestRowSliceProvesEveryCorner(t *testing.T) {
	const R, W, tile, group = 64, 16, 8, 256
	op := Operand{Kind: OperandValue, Value: 7, Name: "row", Elem: ir.F32}
	node := func(k *Kernel, nd Node) int {
		nd.Type = ir.U32
		k.Nodes = append(k.Nodes, nd)
		return len(k.Nodes) - 1
	}
	pr := &Kernel{Capacity: R, Work: true, Space: []int{R}, Group: W,
		Bufs: []Buf{{Kind: BufOut, Elem: ir.F32, Operand: op, Extent: R * W}}}
	{
		row := node(pr, Node{Op: OpCoord, A: 0})
		w := node(pr, Node{Op: OpConst, Imm: W})
		base := node(pr, Node{Op: OpMul, A: row, B: w})
		ix := node(pr, Node{Op: OpAdd, A: base, B: node(pr, Node{Op: OpThread})})
		pr.Stores = []Store{{Buf: 0, Ix: ix}}
	}
	consumer := func(trip int) *Kernel {
		c := &Kernel{Capacity: R, Work: true, Space: []int{R / tile, 4}, Group: group,
			Loops: []Loop{{Trip: trip, Parent: -1}},
			Bufs:  []Buf{{Kind: BufIn, Elem: ir.F32, Operand: op, Extent: R * W}}}
		first := node(c, Node{Op: OpMul, A: node(c, Node{Op: OpCoord, A: 0}), B: node(c, Node{Op: OpConst, Imm: tile})})
		within := node(c, Node{Op: OpDiv, A: node(c, Node{Op: OpThread}), B: node(c, Node{Op: OpConst, Imm: group / tile})})
		row := node(c, Node{Op: OpAdd, A: first, B: within})
		base := node(c, Node{Op: OpMul, A: row, B: node(c, Node{Op: OpConst, Imm: W})})
		ix := node(c, Node{Op: OpAdd, A: base, B: node(c, Node{Op: OpIter, At: 0})})
		node(c, Node{Op: OpLoad, Buf: 0, A: ix})
		return c
	}
	if !slicedRows(pr, consumer(W), tile) {
		t.Fatalf("a consumer reading only its own rows was not sliced: the proof refuses what it should take")
	}
	if slicedRows(pr, consumer(W+1), tile) {
		t.Fatalf("a consumer whose last trip reads the next tile's first row was sliced")
	}
}
