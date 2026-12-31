package graph

import (
	"errors"
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
)

// Shape is a stored tensor's shape: K its input width (a vector's length),
// Rows its output rows (0 for a vector), Sheets a bank's experts (0 for one
// matrix).
type Shape struct{ K, Rows, Sheets int }

// Facts is what the container stores for a block, independently of any graph
// built for it: its tensors by role. The verifier holds a graph to them.
type Facts struct {
	Inventory map[jlm.Role]Shape
}

// Verify checks g's structure before anything is formed, and returns every
// violation found, joined: the op language's version; that every value has
// one producer and is defined before it is read; that every state read sees
// the version in force and every write advances it by one; that every
// binding names a tensor the container stores at the shape the op binds; that
// a matrix product's widths are its weight's and a norm's scale its row's; and
// that the outputs are produced. What a graph computes is held elsewhere, by
// running it against a reference; this checks what can be checked without.
func Verify(g *Graph, f Facts) error {
	if g == nil {
		return errors.New("graph: no graph")
	}
	if g.Version != Version {
		return fmt.Errorf("graph: block %d is op language v%d; this build reads v%d", g.Block, g.Version, Version)
	}
	// A graph is bound before it is verified: an extent is a statement about
	// a class, and every pass past this point reads concrete rows. Verifying
	// one that still states an extent would pass a graph nothing can allocate.
	for i := range g.Values {
		if g.Values[i].Extent.Set() {
			return fmt.Errorf("graph: block %d's %q states an extent and was not bound to a class: "+
				"a graph is bound before it is verified", g.Block, g.Values[i].Name)
		}
	}
	var errs []error
	bad := func(format string, a ...any) { errs = append(errs, fmt.Errorf(format, a...)) }
	n := len(g.Values)
	defined := make([]bool, n)
	valid := func(id ValueID) bool { return id >= 0 && int(id) < n }
	width := func(id ValueID) int {
		if valid(id) {
			return g.Values[id].Width
		}
		return -1
	}
	// A block reads the residual; a model-wide graph (the input rows) may
	// read nothing but its step.
	if len(g.In) == 0 && g.Block >= 0 {
		bad("graph: block %d has no input", g.Block)
	}
	for _, id := range g.In {
		if !valid(id) {
			bad("graph: block %d's input %d is not a value", g.Block, id)
			continue
		}
		defined[id] = true
	}
	state := map[StateRef]int{}
	for i, o := range g.Ops {
		at := fmt.Sprintf("graph: block %d op %d (%s)", g.Block, i, o.Kind)
		if o.Kind <= OpInvalid || o.Kind >= numOps {
			bad("%s: unknown op", at)
			continue
		}
		for _, id := range o.In {
			switch {
			case !valid(id):
				bad("%s: input %d is not a value", at, id)
			case !defined[id]:
				bad("%s: reads %%%s before anything writes it", at, g.Values[id].Name)
			}
		}
		for _, id := range o.Out {
			switch {
			case !valid(id):
				bad("%s: output %d is not a value", at, id)
			case defined[id]:
				bad("%s: writes %%%s, which already has a producer", at, g.Values[id].Name)
			default:
				defined[id] = true
			}
		}
		// An op's values are rows of one grid; an op that makes a grid -- a
		// strided convolution, a regroup of S*S rows into one, a fold of Span
		// consecutive rows, a row drop, a clip's frames -- states its output's
		// rows, and a regroup's, a fold's and a drop's follow their input's
		// where those are the input's own.
		rows := func(id ValueID) int {
			if valid(id) {
				return g.Values[id].Rows
			}
			return 0
		}
		strided := (o.Kind == OpConv || o.Kind == OpUnfold) && o.Attr.Stride > 1
		grid := strided || o.Kind == OpRegroup || o.Kind == OpFold || o.Kind == OpSplitRows ||
			o.Kind == OpRowsAttend || o.Kind == OpMeanRows
		// A gather reads its input's rows by index and writes its own, the
		// step's where it states none.
		gather := o.Kind == OpGatherRows || o.Kind == OpGatherElems
		// A row grouping reads one geometry's rows and writes the other's,
		// the bounds between them a row of their own: its values are of
		// three grids, and its own case holds each to its shape.
		groups := o.Kind == OpRowGroupPool || o.Kind == OpRowGroupSpread
		// Attention over the call's own rows takes the call's rows.
		if o.Kind == OpRowsAttend && len(o.In) > 0 && rows(o.In[0]) == 0 {
			grid = false
		}
		for j, id := range o.Out {
			if r := rows(id); grid && j == 0 && r < 1 {
				bad("%s: a %s's %%%s states no rows", at, o.Kind, g.Values[id].Name)
			}
		}
		if grid && len(o.In) > 0 && len(o.Out) > 0 && rows(o.In[0]) > 0 {
			in, out, want := rows(o.In[0]), rows(o.Out[0]), -1
			switch o.Kind {
			case OpRegroup:
				want = in / max(o.Attr.Span*o.Attr.Span, 1)
			case OpFold:
				want = in / max(o.Attr.Span, 1)
			case OpSplitRows:
				if w := o.Attr.Width; w > 0 && len(o.In) > 0 {
					want = in * (g.Values[o.In[0]].Width / w)
				}
			case OpRowsAttend:
				want = in
			}
			if want >= 0 && out != want {
				bad("%s: a %s of %d rows writes %d, not %d", at, o.Kind, in, out, want)
			}
		}
		for _, id := range append(slices.Clone(o.In), o.Out...) {
			if !grid && !gather && !groups && len(o.In) > 0 && rows(id) != rows(o.In[0]) {
				bad("%s: %%%s is of %d rows, %%%s of %d", at, g.Values[id].Name, rows(id), g.Values[o.In[0]].Name, rows(o.In[0]))
			}
		}
		for _, r := range o.Reads {
			if state[r.key()] != r.Version {
				bad("%s: reads %s@%d where %s@%d is in force", at, r, r.Version, r, state[r.key()])
			}
		}
		for _, w := range o.Writes {
			if w.Version != state[w.key()]+1 {
				bad("%s: writes %s@%d over %s@%d", at, w, w.Version, w, state[w.key()])
			}
			state[w.key()] = w.Version
		}
		for _, w := range o.Weight {
			s, ok := f.Inventory[w.Role]
			switch {
			case !ok:
				bad("%s: binds %v, which the container does not store for the block", at, w.Role)
			case w.From < 0 || w.From > 0 && (o.Kind != OpEmbed || w.Sheets != 0):
				bad("%s: binds %v from row %d, which only an embedding of one matrix reads", at, w.Role, w.From)
			case o.Kind == OpEmbed && w.Sheets == 0:
				// An embedding reads rows From to From+Rows of its table.
				if s.K != w.K || s.Sheets != 0 || w.From+w.Rows > s.Rows {
					bad("%s: binds rows %d to %d of %v, stored %dx%dx%d", at, w.From, w.From+w.Rows, w.Role, s.K, s.Rows, s.Sheets)
				}
			case s != (Shape{w.K, w.Rows, w.Sheets}):
				bad("%s: binds %v as %dx%dx%d, stored %dx%dx%d", at, w.Role, w.K, w.Rows, w.Sheets, s.K, s.Rows, s.Sheets)
			}
		}
		switch o.Kind {
		case OpMatVec:
			if len(o.In) == 2 && len(o.Out) == 1 && (len(o.Weight) == 1 || len(o.Weight) == 2) {
				if w := o.Weight[0]; w.K != width(o.In[0]) || width(o.In[1]) != width(o.Out[0]) || g.Values[o.In[1]].Elem != ElemU32 {
					bad("%s: %v of rows of %d selected by %d ids over a row of %d into %d", at, w.Role, w.K, width(o.In[1]), width(o.In[0]), width(o.Out[0]))
				}
				if len(o.Weight) == 2 && (o.Weight[1].Rows != 0 || o.Weight[1].K != o.Weight[0].Rows) {
					bad("%s: bias %v of %d on a selection of %d rows", at, o.Weight[1].Role, o.Weight[1].K, o.Weight[0].Rows)
				}
				break
			}
			if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) == 0 || len(o.Weight) > 2 {
				bad("%s: wants one input, one output, a matrix and at most a bias", at)
				break
			}
			if w := o.Weight[0]; w.K != width(o.In[0]) || w.Rows != width(o.Out[0]) {
				bad("%s: %v is %dx%d between widths %d and %d", at, w.Role, w.K, w.Rows, width(o.In[0]), width(o.Out[0]))
			}
			if len(o.Weight) == 2 && (o.Weight[1].Rows != 0 || o.Weight[1].K != width(o.Out[0])) {
				bad("%s: bias %v of %d on a row of %d", at, o.Weight[1].Role, o.Weight[1].K, width(o.Out[0]))
			}
		case OpNorm, OpLayerNorm:
			if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) == 0 {
				bad("%s: wants one input, one output and a scale", at)
				break
			}
			if o.Weight[0].K != width(o.In[0]) || width(o.Out[0]) != width(o.In[0]) {
				bad("%s: a scale of %d over a row of %d into %d", at, o.Weight[0].K, width(o.In[0]), width(o.Out[0]))
			}
			if o.Kind == OpLayerNorm && (len(o.Weight) > 2 || len(o.Weight) == 2 && (o.Weight[1].Rows != 0 || o.Weight[1].K != width(o.In[0]))) {
				bad("%s: %d weights where a scale and a bias of the row's %d are", at, len(o.Weight), width(o.In[0]))
			}
		case OpHeadNorm:
			if len(o.In) != 1 || len(o.Out) != 1 || o.Attr.HeadDim <= 0 || width(o.In[0])%o.Attr.HeadDim != 0 {
				bad("%s: heads of %d over a row of %d", at, o.Attr.HeadDim, width(o.In[0]))
				break
			}
			if len(o.Weight) > 0 && o.Weight[0].K != o.Attr.HeadDim {
				bad("%s: a scale of %d over heads of %d", at, o.Weight[0].K, o.Attr.HeadDim)
			}
		case OpRope:
			// A rotary that turns nothing is not a rotary. It runs, it costs
			// what turning costs, and it leaves every row as it found it: no
			// shape is wrong, no weight is missing, and the only evidence is
			// the answer. A statement saying "rope" over a run that states no
			// rotary builds exactly that, so a graph refuses it here rather
			// than leaving the arithmetic to say so.
			switch {
			case o.Attr.NRot <= 0:
				bad("%s: turns %d of a head's elements", at, o.Attr.NRot)
			case o.Attr.NRot%2 != 0:
				bad("%s: turns %d elements, which do not pair", at, o.Attr.NRot)
			case o.Attr.Layout == 0:
				bad("%s: turns %d elements and states no pairing", at, o.Attr.NRot)
			case o.Attr.Base <= 0:
				bad("%s: turns %d elements at a base of %v", at, o.Attr.NRot, o.Attr.Base)
			case o.Attr.HeadDim > 0 && o.Attr.NRot > o.Attr.HeadDim:
				bad("%s: turns %d elements of heads of %d", at, o.Attr.NRot, o.Attr.HeadDim)
			}
		case OpExpr:
			if len(o.Out) != 1 || len(o.Attr.Expr) == 0 {
				bad("%s: wants one output and a term", at)
				break
			}
			for _, id := range o.In {
				if w := width(id); w <= 0 || width(o.Out[0])%w != 0 {
					bad("%s: an operand of %d under a row of %d", at, w, width(o.Out[0]))
				}
			}
			for k, t := range o.Attr.Expr {
				n := t.Fn.Arity()
				if n == 0 {
					bad("%s: term %d has no function", at, k)
				}
				for j, a := range t.Args {
					ok := true
					switch {
					case j >= n:
						ok = a.Kind == ArgNone
					case a.Kind == ArgIn:
						ok = a.Index >= 0 && a.Index < len(o.In)
					case a.Kind == ArgWeight:
						ok = a.Index >= 0 && a.Index < len(o.Weight) && o.Weight[a.Index].Rows <= 1 && a.Elem >= 0 && a.Elem < o.Weight[a.Index].K
					case a.Kind == ArgTerm:
						ok = a.Index >= 0 && a.Index < k
					default:
						ok = a.Kind == ArgConst
					}
					if !ok {
						bad("%s: term %d's operand %d does not name one the op has", at, k, j)
					}
				}
			}
			if words := g.Values[o.Out[0]].Elem == ElemU32; words {
				for _, id := range o.In {
					if g.Values[id].Elem != ElemU32 {
						bad("%s: an expression into words over %%%s, not words", at, g.Values[id].Name)
					}
				}
				for k, t := range o.Attr.Expr {
					for j := range t.Fn.Arity() {
						if a := t.Args[j]; a.Kind == ArgWeight || a.Kind == ArgConst && (a.Const < 0 || a.Const >= 1<<32 || a.Const != float64(uint32(a.Const))) {
							bad("%s: term %d's operand %d is no word", at, k, j)
						}
					}
					if !t.Fn.Words() && !slices.Contains([]MapFn{MapAdd, MapSub, MapMul, MapMax, MapMin, MapWhere, MapLess, MapEqual}, t.Fn) {
						bad("%s: term %d's %v over words", at, k, t.Fn)
					}
				}
			} else {
				for k, t := range o.Attr.Expr {
					if t.Fn.Words() {
						bad("%s: term %d's %v over floats", at, k, t.Fn)
					}
				}
			}
		case OpHeadDots:
			a := o.Attr
			per := 0
			if len(o.Weight) == 1 {
				per = max(o.Weight[0].Rows, 1)
			}
			if len(a.Expr) > 0 {
				per = a.Span
				indexTerms(a.Expr, GatherOperands, func(k, j int) { bad("%s: term %d's operand %d does not name one an index has", at, k, j) },
					func(k int) { bad("%s: term %d's function is not an index's", at, k) })
			}
			if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 1 || a.NHead < 1 || a.HeadDim < 1 || per < 1 ||
				width(o.In[0]) != a.NHead*a.HeadDim || o.Weight[0].K != width(o.In[0]) || width(o.Out[0]) != a.NHead*per {
				bad("%s: head dots of %d heads of %d against %d weights into %d", at, a.NHead, a.HeadDim, len(o.Weight), width(o.Out[0]))
			}
		case OpGatherElems:
			if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 0 || len(o.Attr.Expr) == 0 {
				bad("%s: an element gather of %d inputs and %d terms", at, len(o.In), len(o.Attr.Expr))
				break
			}
			indexTerms(o.Attr.Expr, GatherOperands, func(k, j int) { bad("%s: term %d's operand %d does not name one an index has", at, k, j) },
				func(k int) { bad("%s: term %d's function is not an index's", at, k) })
		case OpGatherRows:
			a := o.Attr
			if len(o.Out) != 1 || len(a.Expr) == 0 || a.Span < 0 || a.Span > len(a.Expr) {
				bad("%s: a row gather of %d inputs and %d terms bounded at %d", at, len(o.In), len(a.Expr), a.Span)
				break
			}
			for _, w := range o.Weight {
				if w.K != width(o.Out[0]) {
					bad("%s: gathers rows %d wide from a table %d wide", at, width(o.Out[0]), w.K)
				}
			}
			for _, v := range o.In {
				if width(v) != width(o.Out[0]) {
					bad("%s: gathers rows %d wide from rows %d wide", at, width(o.Out[0]), width(v))
				}
			}
			indexTerms(a.Expr, GatherOperands, func(k, j int) { bad("%s: term %d's operand %d does not name one a row index has", at, k, j) },
				func(k int) { bad("%s: term %d's function is not an index's", at, k) })
			for k, t := range a.Expr {
				for j, x := range t.Args {
					if j < t.Fn.Arity() && x.Kind == ArgIn && x.Index == GatherCol {
						bad("%s: term %d reads the column, which a row index has none of", at, k)
					}
				}
			}
			if in, tables := 0, 0; !slices.ContainsFunc(o.In, func(v ValueID) bool { return rows(v) == 0 }) {
				for _, v := range o.In {
					in += rows(v)
				}
				for _, w := range o.Weight {
					tables += max(w.Rows, 1)
				}
				if err := GatherReads(a, rows(o.Out[0]), in, tables); err != nil {
					bad("%s: a row gather %v", at, err)
				}
			}
		case OpSound:
			a := o.Attr
			if len(o.In) != 0 || len(o.Out) != 1 || len(o.Weight) != 0 || a.Sound < SoundU8 || a.Sound >= SoundFormats ||
				a.Taps < 1 || g.Values[o.Out[0]].Width < 1 {
				bad("%s: a sound of sample format %d and %d taps into %%%s", at, a.Sound, a.Taps, g.Values[o.Out[0]].Name)
			}
		case OpPicFloats:
			if len(o.In) != 0 || len(o.Out) != 1 || len(o.Weight) != 0 || o.Attr.Offset < 0 || width(o.Out[0]) < 1 {
				bad("%s: the picture's floats from word %d into %%%s", at, o.Attr.Offset, g.Values[o.Out[0]].Name)
			}
		case OpIterate:
			n := o.Attr.Taps
			named := len(o.Attr.Words) == n && !slices.ContainsFunc(o.Attr.Words, func(w uint64) bool { return w < uint64(n) || w >= uint64(len(o.Attr.Expr)) })
			shaped := len(o.In) >= 1 && len(o.Out) == 1 && width(o.Out[0]) == n*width(o.In[0])
			if len(o.In) >= 1 && len(o.Out) == n && n > 1 {
				shaped = !slices.ContainsFunc(o.Out, func(v ValueID) bool { return width(v) != width(o.In[0]) })
			}
			if !shaped || len(o.Weight) != 0 || n < 1 || o.Attr.Span < 1 || len(o.Attr.Expr) < 2*n ||
				len(o.Attr.Words) != 0 && !named {
				bad("%s: %d values carried through %d trips by %d terms from %d operands into %d outputs", at, n, o.Attr.Span,
					len(o.Attr.Expr), len(o.In), len(o.Out))
				break
			}
			if w := o.Attr.Width; w != 0 && (w < 1 || w&(w-1) != 0) {
				bad("%s: runs of %d, no power of two", at, w)
				break
			}
			if w := o.Attr.Width; w != 0 && width(o.In[0])%w != 0 {
				bad("%s: runs of %d in a row of %d", at, w, width(o.In[0]))
				break
			}
			if _, err := IterateElems(g, o); err != nil {
				bad("%s: %v", at, err)
			}
		case OpMeanRows:
			if len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 0 || len(o.Attr.Expr) == 0 || rows(o.Out[0]) != 1 ||
				width(o.In[0]) != width(o.Out[0]) {
				bad("%s: a mean over rows of %d operands and %d terms into %d rows", at, len(o.In), len(o.Attr.Expr), rows(o.Out[0]))
				break
			}
			indexTerms(o.Attr.Expr, GatherCol, func(k, j int) { bad("%s: term %d's operand %d does not name one a count has", at, k, j) },
				func(k int) { bad("%s: term %d's function is not an index's", at, k) })
		case OpRowGroupPool, OpRowGroupSpread:
			pool := o.Kind == OpRowGroupPool
			if len(o.In) != 2 || len(o.Out) != 1 || len(o.Weight) != 0 || o.Attr.Span < 0 ||
				width(o.In[0]) != width(o.Out[0]) {
				bad("%s: a row grouping of %d operands into %d rows %d wide, groups of at most %d", at, len(o.In),
					len(o.Out), width(o.Out[0]), o.Attr.Span)
				break
			}
			// The bounds are one index row of the groups and one past them,
			// so a group is a run of rows: a table naming a group a row at a
			// time states a grouping this op does not have.
			coarse := rows(o.Out[0])
			if !pool {
				coarse = rows(o.In[0])
			}
			switch b := o.In[1]; {
			case g.Values[b].Elem != ElemU32 || rows(b) != 1:
				bad("%s: groups bounded by %%%s, %d rows of %v", at, g.Values[b].Name, rows(b), g.Values[b].Elem)
			case coarse < 1:
				bad("%s: a row grouping whose coarse rows are the step's, which state no group count", at)
			case width(b) != coarse+1:
				bad("%s: %d groups bounded by %d elements, not %d", at, coarse, width(b), coarse+1)
			}
			switch w := o.Attr.Width; {
			case pool && w != 0:
				bad("%s: a row group pool into %d stated rows, a count only a spread states", at, w)
			case !pool && (w < 1 || rows(o.Out[0]) != w):
				bad("%s: a row group spread of %d stated rows into %%%s's %d", at, w, g.Values[o.Out[0]].Name, rows(o.Out[0]))
			}
			if g.Values[o.In[0]].Elem != ElemF32 || g.Values[o.Out[0]].Elem != ElemF32 {
				bad("%s: a row grouping of %v into %v, not of floats", at, g.Values[o.In[0]].Elem, g.Values[o.Out[0]].Elem)
			}
			switch p := jlm.Pooling(o.Attr.Pooling); {
			case pool && p != jlm.PoolNone && p != jlm.PoolMean:
				bad("%s: a row group pool normalised by %v, which it does not state", at, p)
			case !pool && p != jlm.PoolNone:
				bad("%s: a row group spread normalised by %v, which only a pool states", at, p)
			case !pool && o.Attr.Span != 0:
				bad("%s: a row group spread bounded at %d, a bound only a pool reads", at, o.Attr.Span)
			}
		case OpRowsIn, OpWrite:
			bad("%s: a program's statement of its input or output, which it runs without (Stripped)", at)
		case OpPicture:
			a := o.Attr
			switch {
			case a.statesInput():
				bad("%s: a program's statement of its input, which it runs without (Stripped)", at)
			case len(o.In) != 0 || len(o.Out) != 1 || len(o.Weight) != 0:
				bad("%s: a picture reads the step's and writes one value", at)
			case a.Pixels < PixRGBA8 || a.Pixels >= PixFormats:
				bad("%s: a picture of sample format %d", at, a.Pixels)
			case a.PicW < 1 || a.PicH < 1:
				bad("%s: a picture resampled to %dx%d", at, a.PicW, a.PicH)
			case a.PicArea < 0 || a.PicArea > a.PicW*a.PicH || a.PicArea > 0 && !a.PicLive:
				bad("%s: a picture of at most %d pixels resampled to %dx%d, its size %v", at, a.PicArea, a.PicW, a.PicH, a.PicLive)
			case a.PicCanvas && !a.PicLive || !a.PicCanvas && a.PicFill != [3]uint8{}:
				bad("%s: a picture on a canvas %v (filled %v), its size %v", at, a.PicCanvas, a.PicFill, a.PicLive)
			case !(a.Chain == ChainHalfPixel && a.Filter == FilterLinear) &&
				!(a.Chain == ChainPIL && PILFilter(a.Filter) && a.Taps > 0 && a.PicSide > 0):
				bad("%s: a picture resampled by chain %d and filter %d (%d taps)", at, a.Chain, a.Filter, a.Taps)
			case a.Std[0] == 0 || a.Std[1] == 0 || a.Std[2] == 0:
				bad("%s: a picture normalised by a std of 0", at)
			case a.PicPass > PicCols || a.PicPass != PicWhole && a.Chain != ChainPIL:
				bad("%s: a picture's pass %d by chain %d", at, a.PicPass, a.Chain)
			case a.PicColumns && a.PicPass != PicBand:
				bad("%s: a picture's pass %d reading its column bands' sums", at, a.PicPass)
			case a.PicRaw && (a.Chain != ChainPIL || !a.PicLive || a.PicTorch):
				bad("%s: a picture's raw passes by chain %d, its size %v, torch %v", at, a.Chain, a.PicLive, a.PicTorch)
			case a.PicBytes && (a.Chain != ChainPIL || a.PicCanvas || g.Values[o.Out[0]].Elem != ElemU32):
				bad("%s: a picture's bytes by chain %d (on a canvas %v) into words %v", at, a.Chain, a.PicCanvas, g.Values[o.Out[0]].Elem == ElemU32)
			}
		case OpAdd:
			if len(o.In) != 2 || len(o.Out) != 1 || width(o.In[0]) != width(o.In[1]) || width(o.Out[0]) != width(o.In[0]) {
				bad("%s: widths %d and %d into %d", at, width(o.In[0]), width(o.In[1]), width(o.Out[0]))
			}
		case OpUnfold:
			if t := o.Attr.Taps; len(o.In) != 1 || len(o.Out) != 1 || len(o.Weight) != 0 || o.Attr.GridW < 1 || t < 1 || t%2 == 0 ||
				width(o.Out[0]) < t*t*width(o.In[0]) {
				bad("%s: a %dx%d window over a grid %d wide of rows of %d into %d", at, t, t, o.Attr.GridW, width(o.In[0]), width(o.Out[0]))
			}
		case OpUniform:
			switch {
			case len(o.In) != 2 || len(o.Out) != 1 || len(o.Weight) != 0:
				bad("%s: %d inputs into %d outputs", at, len(o.In), len(o.Out))
			case width(o.In[1]) != 2 || width(o.Out[0]) != width(o.In[0]):
				bad("%s: %d keys and a counter of %d into %d uniforms", at, width(o.In[0]), width(o.In[1]), width(o.Out[0]))
			case g.Values[o.In[0]].Elem != ElemU32 || g.Values[o.In[1]].Elem != ElemU32 || g.Values[o.Out[0]].Elem != ElemF32:
				bad("%s: keys and a counter not of words, or uniforms not of floats", at)
			}
		case OpPut:
			switch {
			case len(o.In) != 3 || len(o.Out) != 1 || len(o.Weight) != 0:
				bad("%s: %d inputs into %d outputs", at, len(o.In), len(o.Out))
			case width(o.In[1]) != width(o.In[2]) || width(o.Out[0]) != width(o.In[0]):
				bad("%s: %d indices and %d values into a row of %d, out %d", at, width(o.In[1]), width(o.In[2]), width(o.In[0]), width(o.Out[0]))
			case g.Values[o.In[1]].Elem != ElemU32 || g.Values[o.In[2]].Elem != g.Values[o.In[0]].Elem:
				bad("%s: indices not of words, or values not of the row's elements", at)
			}
		case OpPosition:
			if len(o.In) != 0 || len(o.Out) != 1 || width(o.Out[0]) != 1 || o.Attr.Offset < 0 || o.Attr.Span < 0 {
				bad("%s: %d inputs into %d outputs, offset %d and span %d", at, len(o.In), len(o.Out), o.Attr.Offset, o.Attr.Span)
			}
		case OpTokenWindow:
			a := o.Attr
			switch {
			case len(o.In) != 1 || len(o.Out) != 1 || width(o.In[0]) != 1 || width(o.Out[0]) != a.Taps || a.Taps < 2:
				bad("%s: %d inputs into %d outputs, a window of %d", at, len(o.In), len(o.Out), a.Taps)
			case g.Values[o.In[0]].Elem != ElemU32 || g.Values[o.Out[0]].Elem != ElemU32 || len(a.Words) != 1:
				bad("%s: a token and window not of indices, or %d constants", at, len(a.Words))
			case len(o.Reads) != 1 || len(o.Writes) != 1 || o.Reads[0].State != StateRecState || o.Writes[0].State != StateRecState:
				bad("%s: a window reads and writes the recurrent state", at)
			case a.Offset < 0 || a.Span < a.Offset+a.Taps-1:
				bad("%s: %d predecessors at %d of a slot of %d", at, a.Taps-1, a.Offset, a.Span)
			}
		case OpToken:
			if len(o.In) != 0 || len(o.Out) != 1 || width(o.Out[0]) != 1 || g.Values[o.Out[0]].Elem != ElemU32 {
				bad("%s: %d inputs into %d outputs, not one index a row", at, len(o.In), len(o.Out))
			}
		case OpHalves, OpWidenHalves:
			var words, floats ValueID
			if len(o.In) == 1 && len(o.Out) == 1 {
				words, floats = o.Out[0], o.In[0]
				if o.Kind == OpWidenHalves {
					words, floats = o.In[0], o.Out[0]
				}
			}
			if len(o.In) != 1 || len(o.Out) != 1 || g.Values[words].Elem != ElemU32 || g.Values[floats].Elem == ElemU32 ||
				width(floats) != 2*width(words) || width(words) < 1 {
				bad("%s: %d inputs into %d outputs, not floats and their halves two a word", at, len(o.In), len(o.Out))
			}
		case OpBlockRows, OpWidenBlockRows:
			var words, floats ValueID
			if len(o.In) == 1 && len(o.Out) == 1 {
				words, floats = o.Out[0], o.In[0]
				if o.Kind == OpWidenBlockRows {
					words, floats = o.In[0], o.Out[0]
				}
			}
			if len(o.In) != 1 || len(o.Out) != 1 || o.Attr.Block.Bytes() == 0 || g.Values[words].Elem != ElemU32 ||
				g.Values[floats].Elem == ElemU32 || width(floats) < 1 || width(words) != BlockRowWords(o.Attr.Block, width(floats)) {
				bad("%s: %d inputs into %d outputs, not rows of floats and their %v blocks", at, len(o.In), len(o.Out), o.Attr.Block)
			}
		case OpQ8Rows, OpWidenQ8Rows:
			var words, floats ValueID
			if len(o.In) == 1 && len(o.Out) == 1 {
				words, floats = o.Out[0], o.In[0]
				if o.Kind == OpWidenQ8Rows {
					words, floats = o.In[0], o.Out[0]
				}
			}
			if len(o.In) != 1 || len(o.Out) != 1 || g.Values[words].Elem != ElemU32 || g.Values[floats].Elem == ElemU32 ||
				width(floats) < 1 || width(words) != Q8RowWords(width(floats)) {
				bad("%s: %d inputs into %d outputs, not rows of floats and their q8 rows", at, len(o.In), len(o.Out))
			}
		case OpKVAppend:
			if o.Attr.Span < 0 {
				bad("%s: an entry each %d positions", at, o.Attr.Span)
			}
		case OpSelect:
			a := o.Attr
			switch {
			case len(o.In) < 1 || len(o.In) > 2 || len(o.Out) != 1 || len(o.Reads) != 1 && !(a.Pooled && len(o.Reads) == 2):
				bad("%s: %d inputs, %d outputs and %d histories", at, len(o.In), len(o.Out), len(o.Reads))
			case a.NHead < 1 || a.NKVHead < 1 || a.NHead%a.NKVHead != 0 || a.HeadDim < 1 || a.Span < 1 || a.TopK < 1 || a.Local < 0:
				bad("%s: %d heads in %d groups of %d, blocks of %d, %d kept, %d local", at, a.NHead, a.NKVHead, a.HeadDim, a.Span, a.TopK, a.Local)
			case a.Offset < 0 || a.Offset+a.HeadDim > a.Width:
				bad("%s: a key of %d at %d in a row of %d", at, a.HeadDim, a.Offset, a.Width)
			case width(o.In[0]) != a.NHead*a.HeadDim || len(o.In) == 2 && width(o.In[1]) != a.NHead:
				bad("%s: a query of %d and %d weights over %d heads of %d", at, width(o.In[0]), len(o.In)-1, a.NHead, a.HeadDim)
			case width(o.Out[0]) != a.NKVHead || g.Values[o.Out[0]].Elem != ElemF32:
				bad("%s: a selection of %d over %d groups", at, width(o.Out[0]), a.NKVHead)
			case len(o.Weight) != 0:
				bad("%s: %d weights on a selection", at, len(o.Weight))
			case a.Pooled && (a.Local != 0 || len(o.Reads) != 2 || o.Reads[1].State != StateKV || o.Reads[1].Hist == o.Reads[0].Hist ||
				!slices.ContainsFunc(g.Ops, func(p Op) bool {
					return p.Kind == OpKVAppend && p.Attr.Span == a.Span && len(p.Writes) == 1 && p.Writes[0].Hist == o.Reads[1].Hist &&
						width(p.In[0]) == a.HeadDim
				})):
				bad("%s: pooled blocks of %d with %d local over keys of %d not appended an entry each block", at, a.Span, a.Local, a.HeadDim)
			case a.Pooled && a.Firsts:
				bad("%s: pooled blocks scored by their first positions", at)
			}
		case OpAttend:
			sel, bias, sinks, ok := AttendInputs(o)
			a := o.Attr
			switch {
			case !ok || a.Extent < 0:
				bad("%s: %d inputs past the query beside a bias of %d and sinks a row %v", at, len(o.In)-1, a.Extent, a.RowSinks)
			case bias >= 0 && width(bias) != a.NHead*a.Extent:
				bad("%s: a score bias of %d over %d heads of %d distances", at, width(bias), a.NHead, a.Extent)
			case sinks >= 0 && (width(sinks) != a.NHead || len(o.Weight) != 0):
				bad("%s: sinks of %d a row over %d heads beside %d weights", at, width(sinks), a.NHead, len(o.Weight))
			}
			if sel >= 0 {
				if p := producer(g, sel); p == nil || p.Kind != OpSelect || o.Attr.NHead%p.Attr.NKVHead != 0 || len(p.Reads) != selectReads(p.Attr) || len(o.Reads) < 1 || p.Reads[0] != o.Reads[len(o.Reads)-1] {
					bad("%s: a selection that is not one of its own history's groups", at)
				}
			}
			if a := o.Attr; a.Width != 0 && a.Width < a.NKVHead*a.HeadDim {
				bad("%s: a history row of %d under %d heads of %d", at, a.Width, a.NKVHead, a.HeadDim)
			}
			if a := o.Attr; len(o.Reads) == 2 && (a.Span < 1 || len(a.Words) != 1 || int(a.Words[0]) < a.NKVHead*a.HeadDim ||
				o.Reads[0].Hist == o.Reads[1].Hist) || len(o.Reads) > 2 {
				bad("%s: %d histories, the second an entry each %d positions of %d words", at, len(o.Reads), a.Span, len(a.Words))
			}
		case OpReduce:
			if a := o.Attr; a.HeadDim > 0 && (len(o.In) != 1 || len(o.Out) != 1 || a.Span < 1 ||
				width(o.In[0])%(a.Span*a.HeadDim) != 0 || width(o.Out[0]) != width(o.In[0])/a.Span) {
				bad("%s: columns of %d rows of %d over %d operands into %d outputs", at, a.Span, a.HeadDim, len(o.In), len(o.Out))
			}
		case OpHistoryRows:
			a := o.Attr
			switch {
			case len(o.In) != 0 || len(o.Out) != 1 || len(o.Reads) != 1 || len(o.Weight) != 0:
				bad("%s: %d inputs, %d outputs, %d histories and %d weights", at, len(o.In), len(o.Out), len(o.Reads), len(o.Weight))
			case a.Span < 1 || a.Local < 0 || width(o.Out[0])%a.Span != 0 || a.Offset < 0 || a.Offset+width(o.Out[0])/a.Span > a.Width:
				bad("%s: %d positions %d windows back, %d wide from %d of a row of %d", at, a.Span, a.Local, width(o.Out[0]), a.Offset, a.Width)
			}
		case OpStateScan:
			a := o.Attr
			if len(o.Out) != 1 || len(o.In) == 0 || len(a.Words) != len(o.In) || len(a.Expr) < 2 ||
				a.Update < 0 || a.Update >= len(a.Expr)-1 || len(o.Reads) != 1 || o.Reads[0].State != StateRecState {
				bad("%s: %d inputs of %d axes into %d outputs, %d terms the state term %d", at, len(o.In), len(a.Words), len(o.Out), len(a.Expr), a.Update)
				break
			}
			if a.NHead < 1 || a.NKVHead < 1 || a.HeadDim < 1 || a.NHead%a.NKVHead != 0 || width(o.Out[0])%a.NHead != 0 {
				bad("%s: %d heads over %d groups of %d into %d", at, a.NHead, a.NKVHead, a.HeadDim, width(o.Out[0]))
				break
			}
			if n := width(o.Out[0]) * a.HeadDim; a.Span != 0 && a.Span < n {
				bad("%s: a state of %d floats a sequence, under its %d", at, a.Span, n)
			}
			for k, m := range a.Words {
				if w, ok := ScanWidth(ScanAxis(m), a.NHead, a.NKVHead, width(o.Out[0])/a.NHead, a.HeadDim); !ok || w != width(o.In[k]) {
					bad("%s: operand %d of %d along axes %#x", at, k, width(o.In[k]), m)
				}
			}
			for k, t := range a.Expr {
				n := t.Fn.Arity()
				if n == 0 {
					bad("%s: term %d has no function", at, k)
				}
				for j, g := range t.Args {
					ok := true
					switch {
					case j >= n:
						ok = g.Kind == ArgNone
					case g.Kind == ArgIn:
						ok = g.Index >= 0 && g.Index < len(o.In)
					case g.Kind == ArgTerm || g.Kind == ArgSum:
						ok = g.Index >= 0 && g.Index < k
					default:
						ok = g.Kind == ArgConst || g.Kind == ArgState
					}
					if !ok {
						bad("%s: term %d's operand %d does not name one the op has", at, k, j)
					}
				}
			}
		case OpMap:
			if a := o.Attr; a.Width != 0 {
				switch {
				case len(o.Weight) != 1:
					bad("%s: a window of %d on %d bound vectors", at, a.Width, len(o.Weight))
				case a.Width < 0 || a.Offset < 0 || a.Offset+a.Width > o.Weight[0].K*max(o.Weight[0].Rows, 1):
					// A stored table of several rows is its elements in order.
					bad("%s: a window of %d from %d on a vector of %d", at, a.Width, a.Offset, o.Weight[0].K*max(o.Weight[0].Rows, 1))
				}
			}
		}
	}
	for _, id := range g.Out {
		if !valid(id) || !defined[id] {
			bad("graph: block %d's output %d is never written", g.Block, id)
		}
	}
	return errors.Join(errs...)
}

// producer is the op that writes v, nil for none.
func producer(g *Graph, v ValueID) *Op {
	for i := range g.Ops {
		if slices.Contains(g.Ops[i].Out, v) {
			return &g.Ops[i]
		}
	}
	return nil
}

// Unbound is every tensor role f's inventory stores that no op of g binds,
// in role order: a stored tensor no op reads is a graph that dropped part of
// the block.
func Unbound(g *Graph, f Facts) []jlm.Role {
	bound := map[jlm.Role]bool{}
	for _, o := range g.Ops {
		for _, w := range o.Weight {
			bound[w.Role] = true
		}
	}
	var out []jlm.Role
	for r := range f.Inventory {
		if !bound[r] {
			out = append(out, r)
		}
	}
	slices.Sort(out)
	return out
}

// indexTerms checks an integer expression's terms: each an index's function
// over operands below n, earlier terms and constants a u32 holds, naming each
// one that is not.
func indexTerms(terms []Term, n int, badArg func(k, j int), badFn func(k int)) {
	for k, t := range terms {
		switch t.Fn {
		case MapAdd, MapSub, MapMul, MapDiv, MapMax, MapMin, MapLess, MapWhere:
		default:
			badFn(k)
		}
		for j, x := range t.Args {
			ok := true
			switch {
			case j >= t.Fn.Arity():
				ok = x.Kind == ArgNone
			case x.Kind == ArgIn:
				ok = x.Index >= 0 && x.Index < n
			case x.Kind == ArgTerm:
				ok = x.Index >= 0 && x.Index < k
			default:
				ok = x.Kind == ArgConst && x.Const >= 0 && x.Const == float64(uint32(x.Const))
			}
			if !ok {
				badArg(k, j)
			}
		}
	}
}

// selectReads is how many histories a selection of attributes a reads: its
// own, and a pooled one's pooled keys.
func selectReads(a Attrs) int {
	if a.Pooled {
		return 2
	}
	return 1
}

// StepRowsRead is the most of the step's rows an op making a grid of them
// reads -- a regroup's Span*Span to a row, a fold's Span, a split's rows
// over the parts of a row -- and the grid that op makes; 0 where no op
// states what it reads of the step's rows.
func StepRowsRead(g *Graph) (int, ValueID) {
	most, at := 0, ValueID(0)
	for _, o := range g.Ops {
		if len(o.In) == 0 || len(o.Out) == 0 || g.Values[o.In[0]].Rows > 0 {
			continue
		}
		out, n := g.Values[o.Out[0]].Rows, 0
		if out <= 0 {
			continue
		}
		switch o.Kind {
		case OpRegroup:
			n = out * max(o.Attr.Span*o.Attr.Span, 1)
		case OpFold:
			n = out * max(o.Attr.Span, 1)
		case OpSplitRows:
			if w, in := o.Attr.Width, g.Values[o.In[0]].Width; w > 0 && in >= w {
				n = (out + in/w - 1) / (in / w)
			}
		}
		if n > most {
			most, at = n, o.Out[0]
		}
	}
	return most, at
}
