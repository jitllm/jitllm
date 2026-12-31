package jlm

import "fmt"

// Asks is a request's room: the value a request takes when it names none,
// and the bound past which it is refused. A reader holds a request to these
// without knowing what the blocks compute.
type Asks struct {
	// Steps is the most steps a request may ask for and DefaultSteps what it
	// takes when it names none.
	Steps, DefaultSteps uint32
	// Guidance is the two scales a guided step reads.
	Guidance [2]float32
	// Windows is the windows a request's rows are read in, and FreeWindows
	// the windows a request that names none takes.
	Windows, FreeWindows uint32
}

// RowShape is what a picture's rows are: the patch a row covers, the rows
// the entry puts before and after the grid, the merge windows the entry lays
// the rows out in (1 where it writes them in the grid's raster order, whatever
// the head groups them by) and the window a block attends over in merged
// rows, the marker rows the head
// adds, whether it attends across its own rows, and how it breaks the grid's
// rows into lines (a line after each row of the grid, the grid's width in
// merged rows, the rows trimmed from the end, and a row at each end).
type RowShape struct {
	Patch, Lead, Tail int32
	Merge, Window     int32
	Marks             int32
	Line, Frame, Trim int32
	Ends              int32
	RowsAttend        bool
}

// PreKind is one preprocessing step: an algorithm with its parameters, never
// a family.
type PreKind uint16

const (
	// PreResize resamples the whole picture, aspect not kept, to Ints[0] x
	// Ints[1] pixels with filter Ints[2] (a Filter) in arithmetic Ints[3]
	// (a Precision).
	PreResize PreKind = 1
	// PreNormalize turns each channel c of a sample read as [0, 1] into
	// (v - Floats[c]) / Floats[3+c]: the mean, then the std.
	PreNormalize PreKind = 2
	// PreNormalizeBF16 is PreNormalize in bfloat16: the sample times 1/255,
	// less the mean, over the std, each result and the mean and std rounded
	// to bfloat16 as torch's arithmetic on a bfloat16 tensor rounds them.
	PreNormalizeBF16 PreKind = 14
	// PreResizeLive resamples the picture to each square's own size, which
	// the picture's geometry states (PictureGeometry), with filter Ints[0]
	// in arithmetic Ints[1].
	PreResizeLive PreKind = 17
	// PreCanvas lays the resized picture on the canvas each square states,
	// at the corner it states, every cell outside the picture the colour
	// Ints[0..2] (bytes, before normalising); the canvas at most Ints[3] x
	// Ints[4] pixels, or, where those are 0, the class's.
	PreCanvas PreKind = 18
)

// Filter is a resampling filter.
type Filter uint16

const (
	// FilterTwoTap is bilinear between the two source samples around each
	// output's centre ((i+0.5)*src/n - 0.5), clamped at the edges, with no
	// antialiasing on a reduction.
	FilterTwoTap Filter = 1
	// FilterPILBilinear and FilterPILBicubic are Pillow's antialiased
	// filters: the kernel widened by the reduction's scale.
	FilterPILBilinear Filter = 2
	FilterPILBicubic  Filter = 3
	// FilterPILLanczos is Pillow's LANCZOS, the sinc windowed by the sinc a
	// third as wide.
	FilterPILLanczos Filter = 4
	// FilterVipsLanczos3 is libvips' resize (vips_resize) at its defaults,
	// kernel lanczos3 and gap 2: on each shrinking axis a box shrink by the
	// whole part of the shrink over the gap, then lanczos3 at the residual
	// shrink, vertical first; then bicubic where an axis enlarges.
	FilterVipsLanczos3 Filter = 5
)

// Precision is the arithmetic a resample keeps its samples, taps and sums in.
type Precision uint16

const (
	// PrecFloat is float32 over the decoded samples at their own depth,
	// nothing rounded between the passes.
	PrecFloat Precision = 1
	// PrecPIL is Pillow's: 8-bit RGB in, fixed-point taps of the precision
	// Pillow picks for the filter, rounded to 8 bits after each pass.
	PrecPIL Precision = 2
	// PrecTorch is torchvision's antialiased resample of an 8-bit picture:
	// Pillow's passes and filters, the taps at the widest precision (to 21
	// bits) at which an axis's largest weight holds in an int16.
	PrecTorch Precision = 3
	// PrecVips is libvips' 8-bit resample: masks at 65 phases in 12-bit
	// fixed point, each pass rounded to 8 bits, its box its own rounding.
	PrecVips Precision = 4
)

// PreStep is one step of the picture's preprocessing.
type PreStep struct {
	Kind   PreKind
	Ints   []int32
	Floats []float32
}

// OpCode is a program's operation. The codes are the container's: the
// engine maps each to its own graph's op, and a code it does not know refuses
// the container.
type OpCode uint16

const (
	// TOpLinear is In[0] through the matrix Bind[0] (out width its rows),
	// plus the bias Bind[1] where bound.
	TOpLinear OpCode = 2
	// TOpAdd is In[0] plus In[1].
	TOpAdd OpCode = 4
	// TOpLayerNorm is In[0]'s LayerNorm, weight Bind[0], bias Bind[1]
	// where bound, epsilon Eps.
	TOpLayerNorm OpCode = 5
	// TOpRMSNorm is In[0]'s RMS norm, weight Bind[0] where bound, epsilon
	// Eps, each Span-wide head of it where Span is set.
	TOpRMSNorm OpCode = 6
	// TOpStated is the expression Expr over the In values, Width wide, or as
	// wide as In[0] where Width is zero.
	TOpStated OpCode = 10
	// TOpScale is In[0] times the stored vector Bind[0], element by
	// element.
	TOpScale OpCode = 15
	// TOpSum and TOpMax are In[0]'s elements summed, and their largest:
	// one wide, or one a Span-wide head where Span is set.
	TOpSum OpCode = 16
	TOpMax OpCode = 17
	// TOpConcat is the In values side by side, in order.
	TOpConcat OpCode = 18
	// TOpSlice is In[0]'s Width elements from Offset.
	TOpSlice OpCode = 19
	// TOpRope is In[0]'s Span-wide heads turned by the block's attention
	// rotary at the row's position, laid out as Chain says (RopeAsBlock,
	// RopeNormal, RopeNeox); a block with no rotary leaves them as they are.
	TOpRope OpCode = 20
	// TOpNGramRows is the row's n-gram table rows, Width wide: its token and
	// the Span-1 before it, held in the block's recurrent tail, hashed per
	// head (Hash) into a row of table Bind[0].
	TOpNGramRows OpCode = 21
	// TOpTailConv is In[0], Width channels, convolved depthwise by Bind[0]
	// over Span taps Offset positions apart, its history in the block's
	// recurrent tail.
	TOpTailConv OpCode = 22
	// TOpShift is In[0] plus the stored vector Bind[0], element by element.
	TOpShift OpCode = 23
	// TOpSub is In[0] less In[1].
	TOpSub OpCode = 41
)

// A stated rotary's layout (TOpRope's Chain).
const (
	// RopeAsBlock is the block's attention's own layout.
	RopeAsBlock uint8 = iota
	// RopeNormal turns adjacent pairs.
	RopeNormal
	// RopeNeox turns each element with the one half a head away.
	RopeNeox
)

// A position table's resample (TOpPosResample): where a cell of a side n
// cells long falls on the table's side, and the taps that read it.
const (
	// ResampleAligned is align_corners: cell i at i*(Span-1)/(n-1), the
	// points of torch.linspace(0, Span-1, n).
	ResampleAligned uint8 = 1 + iota
	// ResampleHalfPixel is (i+0.5)*Span/n - 0.5.
	ResampleHalfPixel
)

const (
	// TapsBilinear is the two samples around the coordinate, each weighted
	// by one less its distance, none below zero.
	TapsBilinear uint8 = 1 + iota
	// TapsLinear is TapsBilinear with the coordinate clamped at zero first.
	TapsLinear
	// TapsCubic is the four samples around it through the cubic
	// convolution of a = -0.75.
	TapsCubic
	// TapsAntialias is torch's antialiased bilinear (interpolate with
	// antialias=True, the half-pixel chain): a triangle over the samples
	// within the scale's support of the cell's centre, at least one
	// sample's, normalised by its sum.
	TapsAntialias
)

// StatedOp is one operation of a program: its inputs are values (a program's
// inputs first, then each op's output in order), its weights roles of the
// container's tensors.
type StatedOp struct {
	Code   OpCode
	In     []uint16
	Bind   []Role
	Span   int32
	Offset int32
	Width  int32
	Eps    float32
	Expr   *Expr
	// Chain and Filter are TOpPosResample's (ResampleAligned, TapsLinear),
	// zero on every other op.
	Chain, Filter uint8
	// Hash is TOpNGramRows's, nil on every other op.
	Hash *NGramHash
	// GridW is a grid op's input grid's width in rows (TOpUnfold, TOpConv,
	// TOpUpsample; TOpPool where set, the request's grid where not) and
	// Stride its step (TOpUnfold, TOpConv); zero on every other op.
	GridW, Stride int32
	// Extent, where stated, is the rows the op writes as an expression in the
	// grid the class carries, for an op that RESHAPES rows -- a merge, a fold,
	// a pool, an appended or dropped row. It is what lets one graph be built
	// for every class instead of one program instantiated per class: the row
	// count itself cannot be derived from the count coming in, because a
	// strided step takes a ceiling on each side of the grid and a count of
	// rows has no sides. Zero on every op that leaves the count alone.
	Extent RowExtent
}

// RowExtent is a count of rows as an expression in the grid a class carries,
// W patches across and H down:
//
//	(ceil(W/WDiv) * ceil(H/HDiv) * Mul) / Div + Add
//
// with a zero divisor reading as one. It is graph.RowExpr, stated here
// because a container is read without the graph language; the two have the
// same fields in the same order and convert into one another.
type RowExtent struct {
	WDiv, HDiv    int32
	Mul, Div, Add int32
}

// Set reports whether e states an extent at all.
func (e RowExtent) Set() bool { return e != RowExtent{} }

// NGramHash is an n-gram op's hash: for n = 2..Span, HeadsPer heads each,
// head h of a token reads table row
//
//	(t0*Mul[0] ^ ... ^ st(n-1)*Mul[n-1]) mod Voc[h] + Off[h]
//
// over the token and its n-1 predecessors; a predecessor at or before an EOS
// token, or before the sequence, reads as EOS, and Image stands for a
// picture's rows.
type NGramHash struct {
	EOS, Image, HeadsPer uint32
	Mul, Off, Voc        []uint64
}

// Program is a short graph: NIn inputs, then each op's output, and the value
// Out is the program's result.
type Program struct {
	NIn uint16
	Ops []StatedOp
	Out uint16
}

// NormKind is a block's normalization.
type NormKind uint8

const (
	NormLayer NormKind = 1
	NormRMS   NormKind = 2
)

// StatedRope is a rotary over a grid of rows (Config.Rotaries): each head's
// pairs -- an element and the one half the turned width on (NEOX) where
// Neox, adjacent elements where not -- turned in runs, run i's Pairs pairs
// by the row's position on axis Axis (0 its grid row, 1 its column), pair j
// of a run at frequency Base^(-2(Freq+j)/Dim). The runs cover the head's
// first 2*sum(Pairs) elements; the rest are not turned. A cell's position
// on each axis counts from Origin; a row past the grid's cells (a class row
// after them) is not turned.
type StatedRope struct {
	Base   float32
	Dim    int32
	Neox   bool
	Runs   []StatedRopeRun
	Origin int32
}

// StatedRopeRun is one run of pairs of a grid's rotary.
type StatedRopeRun struct {
	Pairs, Axis, Freq int32
}

// PromptSpan is a picture's place in a prompt: the token ids before its rows,
// the ids after them, and text before and after those -- text the prompt's
// tokenizer encodes with the prompt beside it, as a reference processor
// expands its placeholder into a string before tokenizing the whole. The
// rows are the head's, one a token; Bidir says they attend to each other
// both ways in the language model. Mark is the text a message read as a
// string carries for each of its pictures, before its text -- what the
// reference processor's template writes for an image part -- for a chat
// template that reads no typed parts; empty where the family has none.
type PromptSpan struct {
	Before, After         []int32
	BeforeText, AfterText string
	// IndexBefore and IndexAfter are the text around the picture's number
	// in the prompt, counted from 0, ahead of BeforeText (MiniCPM-V's
	// processor's <image_id>N</image_id>); empty for none.
	IndexBefore, IndexAfter string
	Bidir                   bool
	Mark                    string
	// GridDiv says the rows are a grid for the language model's rotary
	// (M-RoPE): the patch grid with each side divided by GridDiv; 0 for rows
	// that advance as text.
	GridDiv int32
}

// AsksValid refuses a request's room a guided step cannot be run in: it
// reads its rows in windows, of which the ones under no constraint are a
// subset and at least the two a guidance scale is measured between.
func AsksValid(a *Asks) error {
	if a != nil && a.Windows != 0 && (a.FreeWindows < 2 || a.FreeWindows > a.Windows) {
		return fmt.Errorf("jlm: a statement of %d guidance windows, %d of them under no constraint",
			a.Windows, a.FreeWindows)
	}
	return nil
}

// PicturesValid refuses what a picture's input states and this build cannot
// read: its steps, the grid a square is read as, its geometry and its video.
// A geometry with no side asks the input for a grid of nothing, which would
// surface as a picture of the wrong size rather than as a statement that is
// short. chained says the rows run through blocks each a program of its own
// over a grid of one shape, whose pictures are not each of a size of their
// own.
func PicturesValid(pre []PreStep, side int32, g *PictureGeometry, v *Video, chained bool) error {
	if g != nil && side == 0 {
		return fmt.Errorf("jlm: a statement of a picture's geometry and a grid of 0 patches a side")
	}
	for i, s := range pre {
		switch s.Kind {
		case PreResize:
			if len(s.Ints) != 4 || s.Ints[0] <= 0 || s.Ints[1] <= 0 || !resizes(Filter(s.Ints[2]), Precision(s.Ints[3])) {
				return fmt.Errorf("jlm: the stated step %d resizes with %v", i, s.Ints)
			}
		case PreResizeLive:
			if len(s.Ints) != 2 || !resizes(Filter(s.Ints[0]), Precision(s.Ints[1])) {
				return fmt.Errorf("jlm: the stated step %d resizes to each square's size with %v", i, s.Ints)
			}
		case PreCanvas:
			if len(s.Ints) != 5 || s.Ints[0]&^255 != 0 || s.Ints[1]&^255 != 0 || s.Ints[2]&^255 != 0 ||
				s.Ints[3] < 0 || s.Ints[4] < 0 || (s.Ints[3] == 0) != (s.Ints[4] == 0) || i == 0 || pre[i-1].Kind != PreResizeLive {
				return fmt.Errorf("jlm: the stated step %d lays the picture on a canvas with %v, not after a resize to its own size", i, s.Ints)
			}
		case PreNormalizeBF16:
			if len(s.Floats) != 6 {
				return fmt.Errorf("jlm: the stated step %d normalizes with %d numbers, want 6", i, len(s.Floats))
			}
		case PreNormalize:
			if len(s.Floats) != 6 {
				return fmt.Errorf("jlm: the stated step %d normalizes with %d numbers, want 6", i, len(s.Floats))
			}
			for c := range 3 {
				if s.Floats[3+c] == 0 {
					return fmt.Errorf("jlm: the stated step %d divides channel %d by a std of 0", i, c)
				}
			}
		default:
			return fmt.Errorf("jlm: the stated step %d is kind %d, which this build does not know", i, s.Kind)
		}
	}
	if g != nil {
		if err := g.Valid(); err != nil {
			return err
		}
	}
	if v == nil {
		return nil
	}
	switch {
	case chained:
		return fmt.Errorf("jlm: the stated video is read by a chain's pictures, which are not each of a size of their own")
	case g == nil || !v.AsPictures() || v.Frames == nil:
	case v.Frames.Bounds.MaxPix > g.Bounds.MaxPix || v.Frames.Bounds.MaxPatches > g.Bounds.MaxPatches:
		return fmt.Errorf("jlm: the stated video frames reach %d pixels and %d patches, past the pictures' %d and %d",
			v.Frames.Bounds.MaxPix, v.Frames.Bounds.MaxPatches, g.Bounds.MaxPix, g.Bounds.MaxPatches)
	}
	return v.Valid()
}

// resizes says filter f is run in arithmetic p: the two-tap filter in float,
// Pillow's in Pillow's fixed point, libvips' in its own.
func resizes(f Filter, p Precision) bool {
	switch f {
	case FilterTwoTap:
		return p == PrecFloat
	case FilterPILBilinear, FilterPILBicubic, FilterPILLanczos:
		return p == PrecPIL || p == PrecTorch
	case FilterVipsLanczos3:
		return p == PrecVips
	}
	return false
}

func (p *Program) valid(name string) error {
	if len(p.Ops) == 0 || p.NIn == 0 {
		return fmt.Errorf("jlm: the stated %s has %d inputs and %d ops", name, p.NIn, len(p.Ops))
	}
	for i, op := range p.Ops {
		made := int(p.NIn) + i
		for _, v := range op.In {
			if int(v) >= made {
				return fmt.Errorf("jlm: the stated %s op %d reads value %d before it is made", name, i, v)
			}
		}
		in, bind, known := op.arity()
		switch {
		case !known:
			return fmt.Errorf("jlm: the stated %s op %d is code %d, which an older program named and this build reads as a graph: convert the model again",
				name, i, op.Code)
		case in >= 0 && len(op.In) != in:
			return fmt.Errorf("jlm: the stated %s op %d (code %d) reads %d values, want %d", name, i, op.Code, len(op.In), in)
		case len(op.Bind) < bind[0] || len(op.Bind) > bind[1]:
			return fmt.Errorf("jlm: the stated %s op %d (code %d) binds %d weights, want %d to %d", name, i, op.Code, len(op.Bind), bind[0], bind[1])
		case (op.Code == TOpLayerNorm || op.Code == TOpRMSNorm) && op.Eps <= 0:
			return fmt.Errorf("jlm: the stated %s op %d has an epsilon of %v", name, i, op.Eps)
		case op.Code == TOpNGramRows && (op.Span < 2 || op.Width <= 0 || !op.Hash.fits(op.Span, op.Width)):
			return fmt.Errorf("jlm: the stated %s op %d gathers %d-grams %d wide by a hash of %+v", name, i, op.Span, op.Width, op.Hash)
		case op.Code != TOpNGramRows && op.Hash != nil:
			return fmt.Errorf("jlm: the stated %s op %d (code %d) states a hash", name, i, op.Code)
		case op.Code == TOpTailConv && (op.Span < 1 || op.Offset < 1 || op.Width <= 0):
			return fmt.Errorf("jlm: the stated %s op %d convolves %d taps %d apart over %d channels", name, i,
				op.Span, op.Offset, op.Width)
		case op.Code == TOpRope && (op.Span <= 0 || op.Chain > RopeNeox):
			return fmt.Errorf("jlm: the stated %s op %d turns heads of %d laid out as %d", name, i, op.Span, op.Chain)
		case op.Code == TOpSlice && op.Width <= 0:
			return fmt.Errorf("jlm: the stated %s op %d slices %d elements", name, i, op.Width)
		case op.Code == TOpStated && (op.Expr == nil || op.Width < 0 || op.Width == 0 && len(op.In) == 0):
			return fmt.Errorf("jlm: the stated %s op %d states no expression or no width", name, i)
		case op.Offset < 0:
			return fmt.Errorf("jlm: the stated %s op %d offsets by %d", name, i, op.Offset)
		case op.Chain != 0 && op.Code != TOpRope || op.Filter != 0:
			return fmt.Errorf("jlm: the stated %s op %d (code %d) states a resample", name, i, op.Code)
		case op.GridW != 0:
			return fmt.Errorf("jlm: the stated %s op %d (code %d) states a grid %d wide", name, i, op.Code, op.GridW)
		case op.Stride != 0:
			return fmt.Errorf("jlm: the stated %s op %d (code %d) states a stride of %d", name, i, op.Code, op.Stride)
		}
		if op.Expr != nil {
			if err := op.Expr.Valid(); err != nil {
				return fmt.Errorf("jlm: the stated %s op %d: %w", name, i, err)
			}
			if n := op.Expr.Reads(); n != len(op.In) {
				return fmt.Errorf("jlm: the stated %s op %d states an expression of %d operands over %d", name, i, n, len(op.In))
			}
		}
	}
	if int(p.Out) >= int(p.NIn)+len(p.Ops) {
		return fmt.Errorf("jlm: the stated %s returns value %d, past its last", name, p.Out)
	}
	return nil
}

// arity is the values op reads (-1 for any number), the least and most
// weights it binds, and whether this build knows the code at all: the codes
// programs outside the blocks once used are holes in the numbering now, and
// those programs are graphs (FrontGraphs).
func (op *StatedOp) arity() (in int, bind [2]int, ok bool) {
	switch op.Code {
	case TOpLinear, TOpLayerNorm:
		return 1, [2]int{1, 2}, true
	case TOpRMSNorm:
		return 1, [2]int{0, 1}, true
	case TOpScale, TOpShift, TOpTailConv:
		return 1, [2]int{1, 1}, true
	case TOpNGramRows:
		return 0, [2]int{1, 1}, true
	case TOpSum, TOpMax, TOpSlice, TOpRope:
		return 1, [2]int{0, 0}, true
	case TOpConcat:
		return -1, [2]int{0, 0}, true
	case TOpAdd, TOpSub:
		return 2, [2]int{0, 0}, true
	case TOpStated:
		return -1, [2]int{0, 0}, true
	}
	return -1, [2]int{0, 0}, false
}




func encodeProgram(w *wbuf, p *Program) {
	w.u16(p.NIn)
	w.u32(uint32(len(p.Ops)))
	for i := range p.Ops {
		op := &p.Ops[i]
		w.u16(uint16(op.Code))
		w.u32(uint32(len(op.In)))
		for _, v := range op.In {
			w.u16(v)
		}
		w.u32(uint32(len(op.Bind)))
		for _, r := range op.Bind {
			w.u16(uint16(r))
		}
		w.i32(op.Span)
		w.i32(op.Offset)
		w.i32(op.Width)
		w.f32(op.Eps)
		w.u8(op.Chain)
		w.u8(op.Filter)
		w.i32(op.GridW)
		w.i32(op.Stride)
		if op.Code == TOpNGramRows {
			encodeNGramHash(w, op.Hash)
		}
		w.bool(op.Expr != nil)
		if op.Expr != nil {
			encodeExpr(w, op.Expr)
		}
	}
	w.u16(p.Out)
}


func decodeProgram(r *rbuf, p *Program) {
	p.NIn = r.u16()
	for range r.count(37) {
		op := StatedOp{Code: OpCode(r.u16())}
		for range r.count(2) {
			op.In = append(op.In, r.u16())
		}
		for range r.count(2) {
			op.Bind = append(op.Bind, Role(r.u16()))
		}
		op.Span, op.Offset, op.Width = r.i32(), r.i32(), r.i32()
		op.Eps = r.f32()
		op.Chain, op.Filter = r.u8(), r.u8()
		op.GridW, op.Stride = r.i32(), r.i32()
		if op.Code == TOpNGramRows {
			op.Hash = decodeNGramHash(r)
		}
		if r.bool() {
			op.Expr = &Expr{}
			decodeExpr(r, op.Expr)
		}
		p.Ops = append(p.Ops, op)
	}
	p.Out = r.u16()
}

// Tail is how much of a block's recurrent tail, per sequence, the program's
// ops keep: an n-gram's tokens before the next position and a convolution's
// history, in the order the ops come.
func (p *Program) Tail() int {
	if p == nil {
		return 0
	}
	st := 0
	for _, op := range p.Ops {
		switch op.Code {
		case TOpNGramRows:
			st += int(op.Span) - 1
		case TOpTailConv:
			st += int(op.Span-1) * int(op.Offset) * int(op.Width)
		}
	}
	return st
}



