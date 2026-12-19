package graph

import (
	"fmt"
	"math"

	"github.com/jitllm/jitllm/format/jlm"
)

// The stated programs' lowering: a container states a tower's entry, block
// pieces and head, a block's stream reads and writes, and its recurrent
// statements as jlm programs, each op lowered here to the graph op of the
// same meaning.

// TowerTiles is the nested order the tower's patch rows are in: merge x
// merge merge windows (TOpPatchify's Width, 1 for none) in windows of window
// x window of them (TowerBlock.Window over the merge, 0 for none).
func TowerTiles(t *jlm.Tower) (merge, window int) {
	merge = 1
	if t == nil {
		return merge, 0
	}
	if ops := t.Entry.Ops; len(ops) > 0 && ops[0].Code == jlm.TOpPatchify && ops[0].Width > 1 {
		merge = int(ops[0].Width)
	}
	return merge, int(t.Block.Window) / merge
}

// resampleOf is a record's resample (jlm.ResampleAligned, jlm.TapsLinear) as
// OpPosResample states it.
func resampleOf(chain, filter uint8) (uint8, uint8, error) {
	var c, f uint8
	switch chain {
	case jlm.ResampleAligned:
		c = ChainAligned
	case jlm.ResampleHalfPixel:
		c = ChainHalfPixel
	}
	switch filter {
	case jlm.TapsBilinear:
		f = FilterBilinear
	case jlm.TapsLinear:
		f = FilterLinear
	case jlm.TapsCubic:
		f = FilterCubic
	case jlm.TapsAntialias:
		f = FilterAntialias
	}
	if c == 0 || f == 0 {
		return 0, 0, fmt.Errorf("a resample by chain %d and taps %d", chain, filter)
	}
	return c, f, nil
}

// LowerProgram adds p's ops to b over its inputs in, each op the graph's of
// the same meaning, and is p's result. A value's width is its op's: a
// matrix's rows, a regroup's input times its group, and a patch gather's the
// width the matrix reading it takes.
func LowerProgram(b *Builder, t *jlm.Tower, p *jlm.Program, in []ValueID, rows int, f Facts) (ValueID, error) {
	vals, err := lowerValuesOf(b, t, p, in, rows, f)
	if err != nil {
		return 0, err
	}
	return vals[p.Out], nil
}

// LowerClass is LowerProgram for a graph stored ONCE for every picture class:
// each step that reshapes rows takes the extent its statement carries in place
// of a count, so the result is a graph with no class in it, bound to a class's
// grid by whatever runs it (Graph.Bind).
//
// It is the same lowering and the same ops; only where a row COUNT would be
// computed does it differ, because a count cannot be derived from the count
// coming in: a strided step takes a ceiling on each side of the grid, and a
// count of rows has no sides.
func LowerClass(b *Builder, t *jlm.Tower, p *jlm.Program, in []ValueID, f Facts) (ValueID, error) {
	vals, err := LowerValues(b, t, p, in, 0, f, nil, true)
	if err != nil {
		return 0, err
	}
	return vals[p.Out], nil
}

// lowerValuesOf is LowerProgram's every value: the inputs, then each op's.
func lowerValuesOf(b *Builder, t *jlm.Tower, p *jlm.Program, in []ValueID, rows int, f Facts) ([]ValueID, error) {
	return LowerValues(b, t, p, in, rows, f, nil)
}

// LowerValues is lowerValuesOf where blockOps lowers the ops only a block
// has (the model's blockOps). A trailing true lowers for every class
// (LowerClass) rather than for one.
func LowerValues(b *Builder, t *jlm.Tower, p *jlm.Program, in []ValueID, rows int, f Facts,
	blockOps func([]ValueID, *jlm.TowerOp) (ValueID, error), forClass ...bool) ([]ValueID, error) {
	class := len(forClass) != 0 && forClass[0]
	_, window := TowerTiles(t)
	if len(in) != int(p.NIn) {
		return nil, fmt.Errorf("a program of %d inputs over %d", p.NIn, len(in))
	}
	vals := append([]ValueID(nil), in...)
	shape := func(r jlm.Role) (Shape, error) {
		s, ok := f.Inventory[r]
		if !ok {
			return s, fmt.Errorf("binds %v, which the container does not hold", r)
		}
		return s, nil
	}
	// The width a value is read at by the matrix that reads it.
	readAt := map[int]int{}
	for _, op := range p.Ops {
		if op.Code == jlm.TOpLinear && len(op.Bind) > 0 {
			if s, ok := f.Inventory[op.Bind[0]]; ok {
				readAt[int(op.In[0])] = s.K
			}
		}
	}
	// An elementwise op's inputs are read at the width its result is: a
	// video's frames' difference is read by the second plane, padded as
	// the first is.
	for i := len(p.Ops) - 1; i >= 0; i-- {
		op := &p.Ops[i]
		if k := readAt[len(in)+i]; k > 0 && (op.Code == jlm.TOpSub || op.Code == jlm.TOpAdd) {
			for _, v := range op.In {
				readAt[int(v)] = max(readAt[int(v)], k)
			}
		}
	}
	width := func(v ValueID) int { return b.G.Values[v].Width }
	// reshaped is the rows an op that CHANGES the count writes: the extent
	// its statement carries where one graph is stored for every class, and
	// the count n where the graph is built for one class.
	//
	// n is a thunk because in the parameterised form there is no count coming
	// in to compute it from: a strided step takes a ceiling on each side of
	// the grid, and a count of rows has no sides.
	// classRows is the rows a class carries, which a parameterised lowering
	// reads off what comes in: its grid and whatever the entry puts around it.
	var classRows RowExpr
	if class && len(in) > 0 {
		classRows = b.G.Values[in[0]].Extent
	}
	reshaped := func(i int, op *jlm.TowerOp, n func() int) (int, RowExpr, error) {
		if !class {
			return n(), RowExpr{}, nil
		}
		if !op.Extent.Set() {
			return 0, RowExpr{}, fmt.Errorf("op %d (code %d) reshapes a class's rows and its statement "+
				"carries no extent for them: convert the model again", i, op.Code)
		}
		return 0, RowExpr(op.Extent), nil
	}
	// rowsOf is a value's rows: its own, where an op that changes the count
	// made it, else the program's.
	rowsOf := func(v ValueID) int {
		if r := b.G.Values[v].Rows; r > 0 {
			return r
		}
		return rows
	}
	for i := range p.Ops {
		op := &p.Ops[i]
		ins := make([]ValueID, len(op.In))
		for j, v := range op.In {
			ins[j] = vals[v]
		}
		at := len(in) + i
		at0 := len(b.G.Ops)
		name := fmt.Sprintf("op%d", i)
		var out ValueID
		switch op.Code {
		case jlm.TOpPatchify:
			w := 3 * int(op.Span*op.Span)
			if k := readAt[at]; k > w {
				w = k
			}
			out = b.Emit(OpPatchify, ins, []Result{{Name: "patches", Width: w}}, nil,
				Attrs{Span: int(op.Span), Offset: int(op.Offset), Width: int(op.Width), Window: window}, nil, nil)[0]
		case jlm.TOpLinear:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			// A matrix stored wider than the row, its k padded to whole
			// blocks, reads the row widened with zeros.
			x := ins[0]
			if width(x) < s.K {
				x = b.Pad(x, s.K)
			}
			out = b.MatVec(x, op.Bind[0], s.Rows, op.Bind[1:]...)
		case jlm.TOpPosTable:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpEmbed, nil, []Result{{Name: "pos", Width: s.K}},
				[]Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}}, Attrs{Positional: true, Offset: int(op.Offset)}, nil, nil)[0]
		case jlm.TOpPosResample:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			if s.Rows != int(op.Span*op.Span) {
				return nil, fmt.Errorf("resamples a table %d a side from %d rows", op.Span, s.Rows)
			}
			chain, filter, err := resampleOf(op.Chain, op.Filter)
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpPosResample, nil, []Result{{Name: "pos", Width: s.K}},
				[]Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}},
				Attrs{Span: int(op.Span), Offset: int(op.Offset), Width: int(op.Width), Window: window, Chain: chain, Filter: filter}, nil, nil)[0]
		case jlm.TOpPosAxes:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			if s.Rows != int(2*op.Span) {
				return nil, fmt.Errorf("reads two tables of %d rows from %d rows", op.Span, s.Rows)
			}
			tab := []Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}}
			cols := b.Emit(OpGatherRows, nil, []Result{{Name: name + ".cols", Width: s.K}}, tab,
				PosAxis(int(op.Span), int(op.Offset), 0), nil, nil)[0]
			rows := b.Emit(OpGatherRows, nil, []Result{{Name: name + ".rows", Width: s.K}}, tab,
				PosAxis(int(op.Span), int(op.Offset), 1), nil, nil)[0]
			out = b.Add(cols, rows)
		case jlm.TOpAdd:
			out = b.Add(ins[0], ins[1])
		case jlm.TOpSub:
			out = b.Emit(OpMap, ins, []Result{{Name: "diff", Width: width(ins[0])}}, nil,
				Attrs{Fn: MapSub}, nil, nil)[0]
		case jlm.TOpLayerNorm:
			out = b.LayerNorm(ins[0], op.Bind[0], float64(op.Eps), op.Bind[1:]...)
		case jlm.TOpRMSNorm:
			if len(op.Bind) == 0 {
				w, hd := width(ins[0]), width(ins[0])
				if op.Span > 0 {
					hd = int(op.Span)
				}
				out = b.Emit(OpHeadNorm, ins, []Result{{Name: name, Width: w}}, nil,
					Attrs{Eps: float64(op.Eps), HeadDim: hd}, nil, nil)[0]
				break
			}
			if op.Span > 0 && int(op.Span) < width(ins[0]) {
				out = b.HeadNorm(ins[0], op.Bind[0], int(op.Span), float64(op.Eps))
				break
			}
			out = b.Norm(ins[0], op.Bind[0], float64(op.Eps))
		case jlm.TOpRope, jlm.TOpNGramRows, jlm.TOpTailConv:
			if blockOps == nil {
				return nil, fmt.Errorf("op %d is code %d, which only a block has", i, op.Code)
			}
			v, err := blockOps(ins, op)
			if err != nil {
				return nil, err
			}
			out = v
		case jlm.TOpScale, jlm.TOpShift:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			fn := MapMul
			if op.Code == jlm.TOpShift {
				fn = MapAdd
			}
			out = b.Map(name, Attrs{Fn: fn}, []Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}},
				width(ins[0]), ins[0])
		case jlm.TOpSum, jlm.TOpMax:
			fn := MapAdd
			if op.Code == jlm.TOpMax {
				fn = MapMax
			}
			w, a := 1, Attrs{Fn: fn}
			if op.Span > 0 {
				w, a.Span = width(ins[0])/int(op.Span), int(op.Span)
			}
			out = b.Emit(OpReduce, ins, []Result{{Name: name, Width: w}}, nil, a, nil, nil)[0]
		case jlm.TOpConcat:
			w := 0
			for _, v := range ins {
				w += width(v)
			}
			out = b.Emit(OpConcat, ins, []Result{{Name: name, Width: w}}, nil, Attrs{}, nil, nil)[0]
		case jlm.TOpSlice:
			out = b.Emit(OpSlice, ins, []Result{{Name: name, Width: int(op.Width)}}, nil,
				Attrs{Offset: int(op.Offset), Width: int(op.Width)}, nil, nil)[0]
		case jlm.TOpRegroup:
			S := int(op.Span)
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) / (S * S) })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpRegroup, ins, []Result{{Name: "grouped", Width: S * S * width(ins[0]),
				Rows: n, Extent: ex}}, nil, Attrs{Span: S}, nil, nil)[0]
		case jlm.TOpPool:
			// The mean of each block's S*S rows: the block regrouped into one
			// row, its slots summed and scaled by 1/S^2.
			S, E := int(op.Span), width(ins[0])
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) / (S * S) })
			if err != nil {
				return nil, err
			}
			g := b.Emit(OpRegroup, ins, []Result{{Name: "pool.grouped", Width: S * S * E,
				Rows: n, Extent: ex}}, nil, Attrs{Span: S, GridW: int(op.GridW)}, nil, nil)[0]
			slot := func(k int) ValueID {
				return b.Emit(OpSlice, []ValueID{g}, []Result{{Name: "pool.slot", Width: E}}, nil,
					Attrs{Offset: k * E, Width: E}, nil, nil)[0]
			}
			acc := slot(0)
			for k := 1; k < S*S; k++ {
				acc = b.Add(acc, slot(k))
			}
			var e jlm.ExprBuilder
			e.Fn(jlm.FnMul, jlm.Operand(0), jlm.Num(1/float32(S*S)))
			mean := jlm.Expr{Terms: e.T}
			if out, err = b.Stated("pooled", &mean, []ValueID{acc}, E, f); err != nil {
				return nil, fmt.Errorf("the pool's mean: %w", err)
			}
		case jlm.TOpRowGroupSum, jlm.TOpRowGroupMean:
			if e := b.G.Values[ins[1]].Elem; e != ElemU32 || width(ins[1]) < 2 {
				return nil, fmt.Errorf("pools row groups bounded by %d elements of %v, not by an index row of the groups and one past them",
					width(ins[1]), e)
			}
			out = b.RowGroupPool(ins[0], ins[1], width(ins[1])-1, int(op.Span), op.Code == jlm.TOpRowGroupMean)
		case jlm.TOpRowGroupSpread:
			if e := b.G.Values[ins[1]].Elem; e != ElemU32 || width(ins[1]) != rowsOf(ins[0])+1 {
				return nil, fmt.Errorf("spreads %d row groups bounded by %d elements of %v", rowsOf(ins[0]), width(ins[1]), e)
			}
			fine := int(op.Width)
			if fine == 0 {
				fine = rows
			}
			out = b.RowGroupSpread(ins[0], ins[1], fine)
		case jlm.TOpFold:
			S := int(op.Span)
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) / S })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpFold, ins, []Result{{Name: "folded", Width: S * width(ins[0]),
				Rows: n, Extent: ex}}, nil, Attrs{Span: S}, nil, nil)[0]
		case jlm.TOpGather:
			var bind []Binding
			for _, r := range op.Bind {
				s, err := shape(r)
				if err != nil {
					return nil, err
				}
				bind = append(bind, Binding{Role: r, K: s.K, Rows: s.Rows})
			}
			res := Result{Name: name}
			switch {
			case len(ins) > 0:
				res.Width = width(ins[0])
				if op.Width > 0 {
					n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) * int(op.Width) })
					if err != nil {
						return nil, err
					}
					res.Rows, res.Extent = n, ex
				}
			case op.Width > 0:
				return nil, fmt.Errorf("gathers %d rows a row of no input", op.Width)
			default:
				res.Width = bind[0].K
			}
			for _, t := range bind {
				if t.K != res.Width {
					return nil, fmt.Errorf("gathers rows %d wide with a table's %d wide", res.Width, t.K)
				}
			}
			out = b.Emit(OpGatherRows, ins, []Result{res}, bind, StatedGather(op.Expr, op.Span), nil, nil)[0]
		case jlm.TOpLeadRow:
			out = b.Emit(OpGatherRows, ins, []Result{{Name: "class", Width: width(ins[0])}},
				[]Binding{{Role: op.Bind[0], K: width(ins[0])}}, LeadRows(int(op.Offset)), nil, nil)[0]
		case jlm.TOpMarkRow:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			if s.K != width(ins[0]) || s.Rows < 1 {
				return nil, fmt.Errorf("marks rows %d wide from a table of %d rows %d wide", width(ins[0]), s.Rows, s.K)
			}
			if op.Span < 1 || op.Offset < 0 {
				return nil, fmt.Errorf("marks rows with runs of %d before and %d after", op.Span, op.Offset)
			}
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) + int(op.Span+op.Offset) })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpGatherRows, ins, []Result{{Name: "marked", Width: width(ins[0]),
				Rows: n, Extent: ex}},
				[]Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}},
				MarkRows(int(op.Width), int(op.Span), int(op.Offset), s.Rows), nil, nil)[0]
		case jlm.TOpPosBuckets:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			if s.Rows != int(op.Span*op.Span) {
				return nil, fmt.Errorf("buckets onto a table %d a side from %d rows", op.Span, s.Rows)
			}
			out = b.Emit(OpGatherRows, nil, []Result{{Name: "pos", Width: s.K}},
				[]Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}},
				PosBuckets(int(op.Span), int(op.Offset)), nil, nil)[0]
		case jlm.TOpTableRows:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpGatherRows, nil, []Result{{Name: "table", Width: s.K, Rows: max(s.Rows, 1)}},
				[]Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}}, TableRows(), nil, nil)[0]
		case jlm.TOpRowsAttend:
			w, h, g := width(ins[0]), int(op.Span), int(op.Width)
			if g == 0 {
				g = h
			}
			if w%h != 0 || width(ins[1]) != g*(w/h) || width(ins[2]) != g*(w/h) || len(ins) == 4 && width(ins[3]) != w {
				return nil, fmt.Errorf("attends rows %d, %d and %d wide in %d heads over %d", w, width(ins[1]), width(ins[2]), h, g)
			}
			// A relative-position attention's scores add the fourth input's
			// dots with its positions' table, shifted to each key's offset:
			// row q's over key j its dots' with the table's row for q-j.
			if len(ins) == 4 {
				s, err := shape(op.Bind[0])
				if err != nil {
					return nil, err
				}
				keys := rowsOf(ins[1])
				if g != h || s.K != w || keys < 1 || rowsOf(ins[0]) > keys || s.Rows < 2*keys-1 || s.Rows%2 == 0 {
					return nil, fmt.Errorf("a relative attention over %d keys by a %dx%d table over %d", keys, s.Rows, s.K, w)
				}
				ins[3] = RelativeBias(b, name, ins[3], Binding{Role: op.Bind[0], K: s.K, Rows: s.Rows}, h, keys, rowsOf(ins[0]))
			}
			out = b.Emit(OpRowsAttend, ins, []Result{{Name: "attended", Width: w, Rows: rowsOf(ins[0])}}, nil,
				Attrs{NHead: h, NKVHead: g, HeadDim: w / h, Scale: 1 / math.Sqrt(float64(w/h)), Offset: int(op.Offset)}, nil, nil)[0]
		case jlm.TOpGatherElems:
			out = b.Emit(OpGatherElems, ins, []Result{{Name: name, Width: int(op.Width), Rows: rowsOf(ins[0])}}, nil,
				StatedGather(op.Expr, 0), nil, nil)[0]
		case jlm.TOpPicFloats:
			out = b.Emit(OpPicFloats, nil, []Result{{Name: name, Width: int(op.Width), Rows: int(op.Span)}}, nil,
				Attrs{Offset: int(op.Offset)}, nil, nil)[0]
		case jlm.TOpFrames:
			if len(ins) != 1 {
				return nil, fmt.Errorf("frames of %d clips", len(ins))
			}
			out = Frames(b, ins[0], int(op.Width), int(op.Stride), rows, float64(op.Eps))
		case jlm.TOpFeatureNorm:
			out = FeatureNorm(b, name, ins[0], int(op.Offset), float64(op.Eps))
		case jlm.TOpSplitRows:
			w := int(op.Width)
			if width(ins[0])%w != 0 {
				return nil, fmt.Errorf("splits rows of %d into rows of %d", width(ins[0]), w)
			}
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) * (width(ins[0]) / w) })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpSplitRows, ins, []Result{{Name: name, Width: w, Rows: n, Extent: ex}}, nil,
				Attrs{Width: w}, nil, nil)[0]
		case jlm.TOpRowConv:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			if s.K != int(op.Span) || s.Rows != width(ins[0]) {
				return nil, fmt.Errorf("convolves %d channels by %d taps from a %dx%d table", width(ins[0]), op.Span, s.Rows, s.K)
			}
			out = b.Emit(OpRowConv, ins, []Result{{Name: name, Width: width(ins[0])}},
				[]Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}}, Attrs{Taps: int(op.Span)}, nil, nil)[0]
		case jlm.TOpUnfold, jlm.TOpConv:
			T, st, W := int(op.Span), int(op.Stride), int(op.GridW)
			R := rowsOf(ins[0])
			if R%W != 0 {
				return nil, fmt.Errorf("convolves %d rows as a grid %d wide", R, W)
			}
			res := Result{Name: name, Width: width(ins[0])}
			if st > 1 {
				res.Rows = ((R/W + st - 1) / st) * ((W + st - 1) / st)
			}
			kind := OpConv
			var bind []Binding
			if op.Code == jlm.TOpUnfold {
				kind, res.Width = OpUnfold, int(op.Width)
			} else {
				bind = []Binding{{Role: op.Bind[0], K: width(ins[0]), Rows: T * T}}
			}
			out = b.Emit(kind, ins, []Result{res}, bind, Attrs{Taps: T, Stride: st, GridW: W, Offset: int(op.Offset)}, nil, nil)[0]
		case jlm.TOpUpsample:
			S := int(op.Span)
			if S < 2 || op.GridW < 1 || rowsOf(ins[0])%int(op.GridW) != 0 {
				return nil, fmt.Errorf("upsamples %d rows %d wide by %d", rowsOf(ins[0]), op.GridW, S)
			}
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) * S * S })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpGatherRows, ins, []Result{{Name: name, Width: width(ins[0]), Rows: n, Extent: ex}}, nil,
				UpsampleRows(S, int(op.GridW)), nil, nil)[0]
		case jlm.TOpAppendRow:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			if s.K != width(ins[0]) || int(op.Offset) >= max(s.Rows, 1) {
				return nil, fmt.Errorf("appends row %d of a %dx%d table to rows %d wide", op.Offset, s.Rows, s.K, width(ins[0]))
			}
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) + 1 })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpGatherRows, ins, []Result{{Name: name, Width: width(ins[0]), Rows: n, Extent: ex}},
				[]Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}}, AppendRow(int(op.Offset)), nil, nil)[0]
		case jlm.TOpTailRow:
			out = b.Emit(OpGatherRows, ins, []Result{{Name: "class", Width: width(ins[0])}},
				[]Binding{{Role: op.Bind[0], K: width(ins[0])}}, TailRow(), nil, nil)[0]
		case jlm.TOpRowBreak:
			if op.Span < 1 {
				return nil, fmt.Errorf("breaks rows of a grid over %d", op.Span)
			}
			n, ex, err := reshaped(i, op, func() int { return 2 * rowsOf(ins[0]) })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpGatherRows, ins, []Result{{Name: "lines", Width: width(ins[0]), Rows: n, Extent: ex}},
				[]Binding{{Role: op.Bind[0], K: width(ins[0])}}, RowBreakRows(int(op.Span), int(op.Offset)), nil, nil)[0]
		case jlm.TOpWrapRows:
			line, _, _ := ProgramFrame(p)
			if op.Span < 1 {
				return nil, fmt.Errorf("wraps rows of a grid over %d", op.Span)
			}
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) + 2 })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpGatherRows, ins, []Result{{Name: "framed", Width: width(ins[0]), Rows: n, Extent: ex}},
				[]Binding{{Role: op.Bind[0], K: width(ins[0])}, {Role: op.Bind[1], K: width(ins[0])}},
				WrapRows(int(op.Span), line), nil, nil)[0]
		case jlm.TOpDropRows:
			if op.Offset < 1 {
				return nil, fmt.Errorf("drops %d rows", op.Offset)
			}
			n, ex, err := reshaped(i, op, func() int { return rowsOf(ins[0]) - int(op.Offset) })
			if err != nil {
				return nil, err
			}
			out = b.Emit(OpGatherRows, ins, []Result{{Name: "rows", Width: width(ins[0]),
				Rows: n, Extent: ex}}, nil, DropRows(int(op.Offset)), nil, nil)[0]
		case jlm.TOpStated:
			w := int(op.Width)
			if w == 0 {
				w = width(ins[0])
			}
			v, err := b.Stated(name, op.Expr, ins, w, f)
			if err != nil {
				return nil, err
			}
			out = v
		default:
			return nil, fmt.Errorf("op %d is code %d, which this engine does not lower", i, op.Code)
		}
		// A step that reads NO value writes one row per row of the step -- a
		// position table is the grid's own table, read per row -- and states
		// no count, meaning the step's rows. Nothing can pass an extent into
		// it, because it reads nothing, so it takes the class's: without that
		// the row it is added to carries an extent and it does not, and the
		// two are of different grids the moment a class is bound.
		//
		// Every op the step built, not only the value it left: an op may read
		// two tables and add them (a rotary's axes), and the add would take
		// the first table's unstated rows.
		if class {
			for k := at0; k < len(b.G.Ops); k++ {
				o := &b.G.Ops[k]
				// A step reading nothing takes the class's rows; one reading
				// something takes its first operand's, AGAIN -- the step may
				// have read a table whose rows were not known when it read
				// them, and a graph passes rows on as it is built.
				for _, id := range o.Out {
					v := &b.G.Values[id]
					if v.Rows != 0 || v.Extent.Set() {
						continue
					}
					if len(o.In) == 0 {
						v.Extent = classRows
						continue
					}
					in := &b.G.Values[o.In[0]]
					v.Rows, v.Extent = in.Rows, in.Extent
				}
			}
		}
		vals = append(vals, out)
	}
	return vals, nil
}

// ProgramFrame is the rows a program's TOpRowBreak adds after each row of
// the merged grid -- 1 where it has one, 0 where not -- the merge it counts
// that grid over, and the breaks it leaves off the last row.
func ProgramFrame(p *jlm.Program) (line, merge, trim int) {
	for _, op := range p.Ops {
		if op.Code == jlm.TOpRowBreak {
			return 1, int(op.Span), int(op.Offset)
		}
	}
	return 0, 0, 0
}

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

// TowerShapeOf is what a picture's rows are, read off a tower's ops: the only
// place that derivation lives, so the converter states it and a gate holds the
// stated value to it rather than two readers each scanning for themselves.
//
// It is the last reader of the ops, and goes with them: once every container
// states the shape, nothing derives it.
func TowerShapeOf(t *jlm.Tower) jlm.TowerShape {
	var sh jlm.TowerShape
	if t == nil {
		return sh
	}
	if ops := t.Entry.Ops; len(ops) > 0 && ops[0].Code == jlm.TOpPatchify {
		sh.Patch, sh.Lead = ops[0].Span, ops[0].Offset
	}
	for i := range t.Entry.Ops {
		if t.Entry.Ops[i].Code == jlm.TOpTailRow {
			sh.Tail = 1
		}
	}
	merge, window := TowerTiles(t)
	sh.Merge, sh.Window = int32(merge), int32(window)
	line, frame, trim := ProgramFrame(&t.Head)
	sh.Line, sh.Frame, sh.Trim = int32(line), int32(frame), int32(trim)
	for i := range t.Head.Ops {
		switch op := &t.Head.Ops[i]; op.Code {
		case jlm.TOpMarkRow:
			sh.Marks = op.Span + op.Offset
		case jlm.TOpRowsAttend:
			sh.RowsAttend = true
		case jlm.TOpWrapRows:
			// A head that wraps its rows ends them. Where no step breaks the
			// grid into lines, the wrap's own span is the merge the frame is
			// counted over -- there is no other statement of it.
			sh.Ends = 1
			if frame == 0 {
				sh.Frame = op.Span
			}
		}
	}
	return sh
}
