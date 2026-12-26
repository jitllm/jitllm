package graph

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
)

// Pool is the mean of each span-by-span block of a grid's rows: the block
// regrouped into one row, its slots summed and scaled by 1/span^2. rows and
// ex are what the regroup makes of the grid's rows -- a count where one is
// known, an extent where the graph is bound per class.
//
// gridW is the input grid's width in rows where the step states one, 0 where
// the request's grid is the grid.
func (s *Builder) Pool(in ValueID, span, gridW, rows int, ex RowExpr, f Facts) (ValueID, error) {
	if span < 1 {
		return 0, fmt.Errorf("pools blocks %d a side", span)
	}
	e := s.width(in)
	g := s.Emit(OpRegroup, []ValueID{in}, []Result{{Name: "pool.grouped", Width: span * span * e,
		Rows: rows, Extent: ex}}, nil, Attrs{Span: span, GridW: gridW}, nil, nil)[0]
	slot := func(k int) ValueID {
		return s.Emit(OpSlice, []ValueID{g}, []Result{{Name: "pool.slot", Width: e}}, nil,
			Attrs{Offset: k * e, Width: e}, nil, nil)[0]
	}
	acc := slot(0)
	for k := 1; k < span*span; k++ {
		acc = s.Add(acc, slot(k))
	}
	var x jlm.ExprBuilder
	x.Fn(jlm.FnMul, jlm.Operand(0), jlm.Num(1/float32(span*span)))
	mean := jlm.Expr{Terms: x.T}
	v, err := s.Stated("pooled", &mean, []ValueID{acc}, e, f)
	if err != nil {
		return 0, fmt.Errorf("the pool's mean: %w", err)
	}
	return v, nil
}
