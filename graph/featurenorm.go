package graph

// FeatureNorm is each column of x normalised over the step's first live-drop
// rows (at least one): (x - mean) / (std + eps), the variance over n-1, the
// rows after zero.
func FeatureNorm(b *Builder, name string, x ValueID, drop int, eps float64) ValueID {
	w, rows := b.G.Values[x].Width, b.G.Values[x].Rows
	in := func(i int) Arg { return Arg{Kind: ArgIn, Index: i} }
	expr := func(n string, f func(x *Index), vs ...ValueID) ValueID {
		var e Index
		f(&e)
		return b.Emit(OpExpr, vs, []Result{{Name: name + "." + n, Width: w, Rows: rows}}, nil, Attrs{Expr: e.Terms}, nil, nil)[0]
	}
	each := func(n string, v ValueID) ValueID {
		return b.Emit(OpGatherRows, []ValueID{v}, []Result{{Name: name + "." + n, Width: w, Rows: rows}}, nil, FirstRow(), nil, nil)[0]
	}
	live := func(n string, v ValueID) ValueID {
		return b.Emit(OpGatherRows, []ValueID{v}, []Result{{Name: name + "." + n, Width: w, Rows: rows}}, nil, KeepLiveRows(drop), nil, nil)[0]
	}
	mean := func(n string, v ValueID, short int) ValueID {
		a := LiveRows(drop)
		a.Const = float64(short)
		return b.Emit(OpMeanRows, []ValueID{v}, []Result{{Name: name + "." + n, Width: w, Rows: 1}}, nil, a, nil, nil)[0]
	}
	m := each("means", mean("mean", x, 0))
	d := expr("dev", func(e *Index) { e.Sub(in(0), in(1)) }, x, m)
	v := mean("var", expr("sq", func(e *Index) { e.Mul(in(0), in(0)) }, live("live", d)), 1)
	std := expr("std", func(e *Index) { e.term(MapSqrt, in(0)) }, each("vars", v))
	return live("norm", expr("normed", func(e *Index) {
		e.Div(in(0), e.Add(in(1), Arg{Kind: ArgConst, Const: eps}))
	}, d, std))
}
