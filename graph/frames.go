package graph

// Frames is rows frames of a clip's samples, width samples centred every
// stride, each sample less pre times the one before it (a preemphasis), zero
// past either end.
func Frames(b *Builder, clip ValueID, width, stride, rows int, pre float64) ValueID {
	in := []ValueID{clip}
	cur := b.Emit(OpGatherElems, in, []Result{{Name: "frames.cur", Width: width, Rows: rows}}, nil, FrameSamples(width, stride, 0), nil, nil)[0]
	prev := b.Emit(OpGatherElems, in, []Result{{Name: "frames.prev", Width: width, Rows: rows}}, nil, FrameSamples(width, stride, 1), nil, nil)[0]
	var x Index
	x.Sub(Arg{Kind: ArgIn, Index: 0}, x.Mul(Arg{Kind: ArgIn, Index: 1}, Arg{Kind: ArgConst, Const: pre}))
	return b.Emit(OpExpr, []ValueID{cur, prev}, []Result{{Name: "frames", Width: width, Rows: rows}}, nil, Attrs{Expr: x.Terms}, nil, nil)[0]
}
