package composer

import (
	"fmt"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// decomposePicFloats is the step's picture table's words read as floats
// (graph.OpPicFloats): row r element e the word Offset + r*W + e -- read
// as words where the value is of words (a draw's counter).
func decomposePicFloats(o graph.Op, c *Context) ([]Prim, error) {
	if len(o.In) != 0 || len(o.Out) != 1 || o.Attr.Offset < 0 {
		return nil, fmt.Errorf("the picture's floats of %d operands from word %d", len(o.In), o.Attr.Offset)
	}
	U, F := ir.U32, ir.F32
	W, R := c.width(o.Out[0]), c.rows(o.Out[0])[0]
	var x exprs
	at := x.op(OpAdd, U, x.u(uint32(o.Attr.Offset)), x.op(OpAdd, U, x.op(OpMul, U, x.coord(0), x.u(uint32(W))), x.coord(1)))
	out := c.value(o.Out[0])
	if c.Graph.Values[o.Out[0]].Elem == graph.ElemU32 {
		out.Elem = U
		x.load(0, at)
	} else {
		x.un(OpBitcast, F, x.load(0, at))
	}
	return []Prim{{Kind: PrimMap, Shape: []int{R, W}, In: []Operand{TablePicture.op()}, Out: out, Expr: x.e,
		Facts: Facts{Extents: map[int]int{0: PictureWords}}}}, nil
}
