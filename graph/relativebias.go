package graph

// RelativeBias is a relative-position attention's score bias over keys keys
// for rows rows: x's dots, head by head, with the positions' table t, each
// row q's over key j its dots with the table's row for the position q-j (row
// k the position (t.Rows+1)/2-1-k).
func RelativeBias(b *Builder, name string, x ValueID, t Binding, heads, keys, rows int) ValueID {
	a := RelRows((t.Rows + 1) / 2)
	a.NHead, a.HeadDim, a.Span = heads, b.G.Values[x].Width/heads, keys
	return b.Emit(OpHeadDots, []ValueID{x}, []Result{{Name: name + ".bias", Width: heads * keys, Rows: rows}},
		[]Binding{t}, a, nil, nil)[0]
}
