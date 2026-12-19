package jlm

import "fmt"

// TowerVersion is the stated tower's revision. A record of a later one is
// refused, not read as this one.
const TowerVersion = 12

// Tower is a vision tower as the converter states it: what the engine builds
// the tower from, with no family's name in it. The converter knows a family
// (RULE 7) and writes down what its reference does: the steps a picture
// passes through, the program that turns its pixels into the first block's
// rows (Entry), the repeated block (Block), the program that turns the last
// block's rows into the language model's (Head), and where the picture's rows
// stand in a prompt (Span). Vision.Projector is the converter's label for
// it, which nothing past the converter reads but a message.
type Tower struct {
	Version uint16
	Pre     []PreStep
	Entry   Program
	// ReadoutGraph is a denoiser's readout as a graph (jlm.Motion.Readout
	// is the program it was held to): what the family STATES and a reader
	// runs, carried in the vision section's graph record. Only a denoiser's
	// tower has one.
	ReadoutGraph string
	Block        TowerBlock
	Head         Program
	Span         TowerSpan
	// Taps are rows of the picture beside the head's, each from the rows a
	// block leaves, in their blocks' order: text block i adds tap i's rows
	// into the picture's after it runs (Qwen3-VL's deepstack).
	Taps []TowerTap
	// Chain, where set, is the tower's blocks each a program of its own in
	// place of the repeated Block: block i runs Chain[i] over the rows the
	// block before it left (the entry's, for the first), a grid of its own
	// shape, its binds reading block i's tensors.
	Chain []ChainBlock
	// HeadFrom is the chained blocks whose rows the head reads beside the
	// last block's: block HeadFrom[j]'s are the head's value 1+j, and
	// ChainBounds the chain's grouping bounds.
	HeadFrom []int32
	// ChainGroup is the fine rows one group of the chain's grouping holds,
	// 0 for a chain that groups no rows. Where it is set the chain's rows
	// have two geometries -- the fine ones the entry writes, and one row a
	// group of ChainGroup of them, the last group short where the rows do
	// not divide -- and a block or the head may read the grouping's bounds
	// (ChainBounds) beside the rows of the block before it. It is written
	// in the vision section's tail, so a container stating no grouping is
	// the bytes it was.
	ChainGroup int32
	// Video is how the tower reads a video, nil for none. It is written
	// after the record, in the vision section's tail.
	Video *Video
	// Geometry is how a picture becomes the tower's squares, nil where the
	// steps say it (.notes/design/picture-statement.md). It is written after
	// the video, in the tail.
	Geometry *PictureGeometry
	// EntryGraph and HeadGraph are the tower's entry and head as GRAPHS, one
	// for every picture class: the ops the programs above lower to, with the
	// rows each reshaping step writes stated as an expression in the grid the
	// class carries rather than as a number (graph.RowExpr). A reader binds a
	// class and runs them; a container stating neither is read through the
	// programs, which is what a container written before them states.
	//
	// The entry's is ops over a picture's ROWS and not over its pixels: what
	// makes those rows is the picture op, whose attributes are the class's and
	// the pixel format's -- its canvas, its resize's taps, its bytes -- rather
	// than anything a statement says, so a reader builds that op and the
	// stored graph follows it (graph.Graph.Append).
	//
	// They are written in the vision section's tail, so a tower stating
	// neither is the bytes it was.
	EntryGraph, HeadGraph string
	// Shape is what a picture's rows ARE, stated beside the graphs, nil for a
	// tower that states none. Every one of its numbers is read off the ops
	// today by whoever needs it -- the patch and the class rows from the
	// entry's first op, the merge and the window from it and the block, the
	// markers and the line breaks by scanning the head -- and those scans are
	// the last readers of the ops. Stated, they are not.
	Shape *TowerShape
}

// TowerShape is what a picture's rows are: the patch a row covers, the rows
// the entry puts before and after the grid, the merge the rows are grouped by
// and the window a block attends over in merged rows, the marker rows the head
// adds, whether it attends across its own rows, and how it breaks the grid's
// rows into lines (a line after each row of the grid, the grid's width in
// merged rows, the rows trimmed from the end, and a row at each end).
type TowerShape struct {
	Patch, Lead, Tail int32
	Merge, Window     int32
	Marks             int32
	Line, Frame, Trim int32
	Ends              int32
	RowsAttend        bool
}

// ChainBounds, as a chained block's or the head's source, is the chain's
// grouping bounds in place of a block's rows: the index row the grouping's
// pools and spreads read (Tower.ChainGroup).
const ChainBounds = -1

// ChainBlock is one block of a chained tower: the rows and width of the
// grid it reads, and its program over them (value 0).
type ChainBlock struct {
	Rows, Width int32
	// From names where each value the block reads past its first comes
	// from: block From[j]'s rows are value 1+j, an earlier block's, and
	// ChainBounds the chain's grouping bounds. A block source is a skip
	// across the blocks between, which the run holds for the whole forward
	// (HeadFrom is the same source read by the head).
	From []int32
	Prog Program
	// Graph is the block's ops as the family STATES them, as the graph
	// package stores one (graph.Encode): what a reader runs. The program
	// above is what it was held to while both were written. It is carried in
	// the vision section's graph record, not here.
	Graph string
}

// TowerTap is a program over the rows tower block Block leaves (value 0),
// whose result is as many rows as the head's at the text model's width. Its
// binds read the tensors stored at index Block of the dense region.
type TowerTap struct {
	Block int32
	Prog  Program
	// Graph is the tap as the family STATES it, as the graph package stores
	// one (graph.Encode), bound to a class by its reader: what runs. The
	// program above is what it was held to while both were written. It is
	// carried in the vision section's graph record, not here.
	Graph string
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
	// TOpPatchify is the picture's Span x Span patches as rows, raster
	// order -- where Width is set, in the raster order of the grid's Width x
	// Width windows, each window's patches in raster order -- each patch
	// channel-planar, after Offset rows left for a class row
	// (graph.OpPatchify).
	TOpPatchify OpCode = 1
	// TOpLinear is In[0] through the matrix Bind[0] (out width its rows),
	// plus the bias Bind[1] where bound.
	TOpLinear OpCode = 2
	// TOpPosTable is each row's row of the position table Bind[0], from row
	// Offset on (a table at the tower's own grid).
	TOpPosTable OpCode = 3
	// TOpAdd is In[0] plus In[1].
	TOpAdd OpCode = 4
	// TOpLayerNorm is In[0]'s LayerNorm, weight Bind[0], bias Bind[1]
	// where bound, epsilon Eps.
	TOpLayerNorm OpCode = 5
	// TOpRMSNorm is In[0]'s RMS norm, weight Bind[0] where bound, epsilon
	// Eps, each Span-wide head of it where Span is set.
	TOpRMSNorm OpCode = 6
	// TOpRegroup is space-to-depth: each Span x Span block of the grid's
	// rows one row, the block's rows in raster order (graph.OpRegroup).
	TOpRegroup OpCode = 7
	// TOpLeadRow puts Bind[0]'s one row in In[0]'s first Offset rows (a
	// class row before the patches).
	TOpLeadRow OpCode = 8
	// TOpDropRows is In[0] from row Offset on.
	TOpDropRows OpCode = 9
	// TOpStated is the expression Expr over the In values, Width wide, or as
	// wide as In[0] where Width is zero.
	TOpStated OpCode = 10
	// TOpPool is an average pool: each Span x Span block of the grid's rows
	// their mean, the blocks in raster order; the grid GridW rows wide where
	// set, the request's where not.
	TOpPool OpCode = 11
	// TOpFold is each Span consecutive rows of In[0] one row (graph.OpFold):
	// a merge window's patches, which the patch order made consecutive.
	TOpFold OpCode = 12
	// TOpPosResample is each row's row of the position table Bind[0], a
	// Span x Span grid, resampled to the picture's patch grid at the row's
	// cell (graph.OpPosResample): the source coordinate on each axis by
	// Chain, read through Filter's taps, the rows in TOpPatchify's order
	// where Width is set, from row Offset on.
	TOpPosResample OpCode = 14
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
	// TOpRowBreak is In[0]'s rows -- the merged grid's raster, its width the
	// picture's patch grid's over Span -- with Bind[0]'s one row after each
	// of the grid's rows (HunyuanVL's newline), or after each but the last
	// where Offset is 1 (Pixtral's [IMG_BREAK]).
	TOpRowBreak OpCode = 24
	// TOpWrapRows is Bind[0]'s one row, In[0]'s rows -- the patch grid over
	// Span, with a TOpRowBreak's row after each of its rows where one came
	// before in the program -- and Bind[1]'s one row.
	TOpWrapRows OpCode = 25
	// TOpPosAxes is each row's rows of two position tables of Span rows an
	// axis, back to back in Bind[0]: the first's at the patch's column plus
	// the second's at its row (a graph.OpGatherRows), from row Offset on.
	TOpPosAxes OpCode = 26
	// TOpMarkRow is In[0]'s rows -- a piece's merged grid, its width the
	// patch grid's over Width, or where Width is 0 all of In[0]'s rows --
	// after a run of at most Span consecutive
	// rows of Bind[0] and before a run of at most Offset: the runs the
	// picture's geometry names for the piece (PictureGeometry's Mark and
	// Trail fields); a piece it names none takes none.
	TOpMarkRow OpCode = 27
	// TOpTailRow is In[0] with its last row Bind[0]'s one row: a class row
	// after the patches, in the row the entry leaves for it.
	TOpTailRow OpCode = 28
	// TOpPosBuckets is each row's row of the position table Bind[0], a Span
	// x Span grid, at the patch's cell bucketed onto it: of a gh x gw grid,
	// row floor(Span*y/gh) and column floor(Span*x/gw) -- NaViT's bucketing
	// of the cell's fractional coordinates, at the rational -- from row
	// Offset on (a graph.OpGatherRows).
	TOpPosBuckets OpCode = 29
	// TOpTableRows is Bind[0]'s rows as a value of their own (a graph.OpGatherRows).
	TOpTableRows OpCode = 30
	// TOpRowsAttend is each row of In[0] attending over the live rows of
	// In[1] (keys) and In[2] (values), every row and both ways, Span heads
	// scaled by one over the root of their width, over Width key/value heads
	// (0: Span) each read by Span/Width of them (graph.OpRowsAttend): a value
	// of In[0]'s rows, whatever the picture's grid. With In[3] and Bind[0]
	// it is a relative-position attention: row q's score over key j adds
	// In[3]'s row q dotted with Bind[0]'s row for the position q-j. Where
	// Offset is set, row q reads only the keys from the request's slot
	// Offset to its slot Offset+1 (its row q): windows of rows, each
	// attending itself.
	TOpRowsAttend OpCode = 31
	// TOpUnfold is each output row of a grid GridW rows wide as the Span x
	// Span window of rows around it at Stride, tap-major, Width wide, zero
	// past the taps (graph.OpUnfold), padded as TensorFlow pads or, where
	// Offset is set, by Offset all round (PyTorch's padding): a full
	// convolution's input, its matrix the next op's.
	TOpUnfold OpCode = 32
	// TOpConv is a depthwise convolution of a grid GridW rows wide by
	// Bind[0]'s Span x Span taps (tap-major rows of the width) at Stride,
	// padded as TensorFlow pads or by Offset all round where it is set
	// (graph.OpConv).
	TOpConv OpCode = 33
	// TOpUpsample is a grid GridW rows wide Span times as large each way,
	// each row its nearest (a graph.OpGatherRows).
	TOpUpsample OpCode = 34
	// TOpAppendRow is In[0]'s rows, then row Offset of Bind[0]
	// (a graph.OpGatherRows): a marker the reference embeds through a table of
	// the tower's.
	TOpAppendRow OpCode = 35
	// TOpFrames is the call's clip as frames (graph.OpGatherElems): the samples
	// the step's picture table holds, as many as the request's picture
	// width, Width of them a frame every Stride, centred, each less Eps
	// times the one before it (a preemphasis), zero past the clip. It reads
	// no value: an audio tower's entry has none.
	TOpFrames OpCode = 36
	// TOpFeatureNorm is each column of In[0] normalised over the step's
	// first live-Offset rows by their mean and their std over n-1, plus Eps,
	// the rows after zero (graph.OpMeanRows).
	TOpFeatureNorm OpCode = 37
	// TOpSplitRows is each row of In[0] as rows of Width of its elements
	// (graph.OpSplitRows).
	TOpSplitRows OpCode = 38
	// TOpRowConv is a centred depthwise convolution of In[0] across the
	// step's live rows by Bind[0]'s Span taps a channel, channel-major, zero
	// past the live rows (graph.OpRowConv).
	TOpRowConv OpCode = 40
	// TOpSub is In[0] less In[1].
	TOpSub OpCode = 41
	// TOpGather is rows gathered from each In's rows in order, then
	// the Bind tables' rows in order (a graph.OpGatherRows): each output row
	// the source row Expr's last term is, over the gather's operands
	// (GatherRow...), GatherNone a row of zeros; where Span is set its term
	// Span-1 the last row written. Its rows are In[0]'s times Width, the
	// program's where Width is 0.
	TOpGather OpCode = 42
	// TOpPicFloats is the step's picture table's words as floats: Span rows
	// of Width from word Offset (graph.OpPicFloats). It reads no value: a
	// motion denoiser's step input.
	TOpPicFloats OpCode = 43
	// TOpGatherElems is each element of a result Width wide an element of
	// In[0], its rows read end to end: the one Expr's last term is, over the
	// gather's operands (GatherRow to GatherCol, the element's row and
	// column), zero for one past them (a graph.OpGatherElems). Its rows are
	// In[0]'s.
	TOpGatherElems OpCode = 44
	// TOpRowGroupSum is In[0]'s rows summed into the groups In[1]'s bounds
	// state (graph.OpRowGroupPool): In[1] is one index row of the groups and
	// one past them, so a group is a run of rows, and the result's rows are
	// its elements less one. Span is the largest group the form reads, 0 as
	// many rows as In[0] has.
	TOpRowGroupSum OpCode = 45
	// TOpRowGroupMean is TOpRowGroupSum over each group's size
	// (graph.OpRowGroupPool pooling a mean), an empty group's zero.
	TOpRowGroupMean OpCode = 46
	// TOpRowGroupSpread is each of Width rows the row of In[0] for the group
	// the same bounds In[1] put it in, zero for a row no group holds
	// (graph.OpRowGroupSpread); Width 0 is the program's rows.
	TOpRowGroupSpread OpCode = 47
	topCodes          OpCode = 48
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

// TowerOp is one operation of a program: its inputs are values (a program's
// inputs first, then each op's output in order), its weights roles of the
// container's tensors.
type TowerOp struct {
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
//	(t0*Mul[0] ^ ... ^ t(n-1)*Mul[n-1]) mod Voc[h] + Off[h]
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
	Ops []TowerOp
	Out uint16
}

// NormKind is a block's normalization.
type NormKind uint8

const (
	NormLayer NormKind = 1
	NormRMS   NormKind = 2
)

// TowerBlock is the tower's repeated block. Which tensors a block has (the
// biases, a gate, post-norms) is its inventory; what that cannot say is here.
type TowerBlock struct {
	NHead, NKVHead, HeadDim uint32
	Norm                    NormKind
	Eps                     float32
	// AttnScale is the score scale, 0 for 1/sqrt(HeadDim).
	AttnScale float32
	// Act is the MLP's activation over its gate and up where gated, its up
	// alone where not.
	Act Expr
	// Rope turns q and k by the rows' places on the picture's grid; none
	// where it has no runs.
	Rope TowerRope
	// Window, where set, is the side in patches of the square windows the
	// patch rows are ordered in -- the grid's windows in raster order, those
	// at its right and lower edges cut to it, each window's merge windows in
	// raster order -- and a block attends within its row's; Full the
	// blocks, counted from the tower's first, that attend the whole picture.
	Window int32
	Full   []int32
	// VNorm says v takes an RMS norm over each head with no weight (Gemma
	// 4's); q's and k's norms are the block's tensors where it holds them.
	VNorm bool
}

// TowerRope is a tower block's rotary over the picture's grid: each head's
// pairs -- an element and the one half the turned width on (NEOX) where
// Neox, adjacent elements where not -- turned in runs, run i's Pairs pairs
// by the row's position on axis Axis (0 its grid row, 1 its column), pair j
// of a run at frequency Base^(-2(Freq+j)/Dim). The runs cover the head's
// first 2*sum(Pairs) elements; the rest are not turned. A cell's position
// on each axis counts from Origin; a row past the grid's cells (a class row
// after them) is not turned.
type TowerRope struct {
	Base   float32
	Dim    int32
	Neox   bool
	Runs   []TowerRopeRun
	Origin int32
}

// TowerRopeRun is one run of a tower's rotary.
type TowerRopeRun struct {
	Pairs, Axis, Freq int32
}

// TowerSpan is a picture's place in a prompt: the token ids before its rows,
// the ids after them, and text before and after those -- text the prompt's
// tokenizer encodes with the prompt beside it, as a reference processor
// expands its placeholder into a string before tokenizing the whole. The
// rows are the head's, one a token; Bidir says they attend to each other
// both ways in the language model. Mark is the text a message read as a
// string carries for each of its pictures, before its text -- what the
// reference processor's template writes for an image part -- for a chat
// template that reads no typed parts; empty where the family has none.
type TowerSpan struct {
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

// Valid says the record is one this build can read: a known version, known
// steps and op codes, every value read after it is made, every op's
// required weights and attributes stated. Whether the bound tensors exist is
// the container's to say (ValidAgainst).
func (t *Tower) Valid() error {
	if t.Version != TowerVersion {
		return fmt.Errorf("jlm: the stated tower is revision %d and this build reads %d", t.Version, TowerVersion)
	}
	for i, s := range t.Pre {
		switch s.Kind {
		case PreResize:
			if len(s.Ints) != 4 || s.Ints[0] <= 0 || s.Ints[1] <= 0 || !resizes(Filter(s.Ints[2]), Precision(s.Ints[3])) {
				return fmt.Errorf("jlm: the tower's step %d resizes with %v", i, s.Ints)
			}
		case PreResizeLive:
			if len(s.Ints) != 2 || !resizes(Filter(s.Ints[0]), Precision(s.Ints[1])) {
				return fmt.Errorf("jlm: the tower's step %d resizes to each square's size with %v", i, s.Ints)
			}
		case PreCanvas:
			if len(s.Ints) != 5 || s.Ints[0]&^255 != 0 || s.Ints[1]&^255 != 0 || s.Ints[2]&^255 != 0 ||
				s.Ints[3] < 0 || s.Ints[4] < 0 || (s.Ints[3] == 0) != (s.Ints[4] == 0) || i == 0 || t.Pre[i-1].Kind != PreResizeLive {
				return fmt.Errorf("jlm: the tower's step %d lays the picture on a canvas with %v, not after a resize to its own size", i, s.Ints)
			}
		case PreNormalizeBF16:
			if len(s.Floats) != 6 {
				return fmt.Errorf("jlm: the tower's step %d normalizes with %d numbers, want 6", i, len(s.Floats))
			}
		case PreNormalize:
			if len(s.Floats) != 6 {
				return fmt.Errorf("jlm: the tower's step %d normalizes with %d numbers, want 6", i, len(s.Floats))
			}
			for c := range 3 {
				if s.Floats[3+c] == 0 {
					return fmt.Errorf("jlm: the tower's step %d divides channel %d by a std of 0", i, c)
				}
			}
		default:
			return fmt.Errorf("jlm: the tower's step %d is kind %d, which this build does not know", i, s.Kind)
		}
	}
	if err := t.Entry.valid("entry"); err != nil {
		return err
	}
	if err := t.Head.valid("head"); err != nil {
		return err
	}
	for i, tp := range t.Taps {
		if tp.Block < 0 || i > 0 && tp.Block <= t.Taps[i-1].Block {
			return fmt.Errorf("jlm: the tower's tap %d reads block %d, not after the tap before it", i, tp.Block)
		}
		if tp.Prog.NIn != 1 {
			return fmt.Errorf("jlm: the tower's tap %d reads %d values, want its block's rows", i, tp.Prog.NIn)
		}
		if err := tp.Prog.valid(fmt.Sprintf("tap %d", i)); err != nil {
			return err
		}
	}
	switch {
	case len(t.Chain) > 0:
		if err := t.chainValid(); err != nil {
			return err
		}
	case len(t.HeadFrom) > 0:
		return fmt.Errorf("jlm: the tower's head reads %d blocks' rows and the tower has no chain", len(t.HeadFrom))
	case t.ChainGroup != 0:
		return fmt.Errorf("jlm: the tower groups its chain's rows %d a group and has no chain", t.ChainGroup)
	}
	b := t.Block
	switch {
	case len(t.Chain) > 0:
	case b.NHead == 0 || b.NKVHead == 0 || b.HeadDim == 0 || b.NHead%b.NKVHead != 0:
		return fmt.Errorf("jlm: the tower's block has %d heads over %d kv heads of %d", b.NHead, b.NKVHead, b.HeadDim)
	case b.Norm != NormLayer && b.Norm != NormRMS:
		return fmt.Errorf("jlm: the tower's block normalizes by kind %d", b.Norm)
	case b.Eps <= 0:
		return fmt.Errorf("jlm: the tower's block has an epsilon of %v", b.Eps)
	}
	if err := b.Act.Valid(); len(t.Chain) == 0 && err != nil {
		return fmt.Errorf("jlm: the tower's block activation: %w", err)
	}
	if r := b.Rope; len(r.Runs) > 0 {
		pairs := int32(0)
		for _, run := range r.Runs {
			if run.Pairs <= 0 || run.Axis < 0 || run.Axis > 1 || run.Freq < 0 {
				return fmt.Errorf("jlm: the tower's rotary has a run %+v", run)
			}
			pairs += run.Pairs
		}
		if r.Base <= 0 || r.Dim <= 0 || 2*pairs > int32(b.HeadDim) {
			return fmt.Errorf("jlm: the tower's rotary turns %d pairs of a %d-wide head at base %v over %d", pairs, b.HeadDim, r.Base, r.Dim)
		}
	}
	if b.Window < 0 || len(b.Full) > 0 && b.Window == 0 {
		return fmt.Errorf("jlm: the tower's blocks attend windows of %d with %d whole-picture blocks", b.Window, len(b.Full))
	}
	for _, i := range b.Full {
		if i < 0 {
			return fmt.Errorf("jlm: the tower's whole-picture block %d", i)
		}
	}
	if t.Span.GridDiv < 0 {
		return fmt.Errorf("jlm: the tower's rows are a grid divided by %d", t.Span.GridDiv)
	}
	if t.Geometry != nil {
		if err := t.Geometry.Valid(); err != nil {
			return err
		}
	}
	if v := t.Video; v != nil {
		if err := t.videoReadable(); err != nil {
			return err
		}
		return v.Valid()
	}
	return nil
}

// videoReadable is why the tower's pictures cannot read its video: a
// chain's pictures are not each of a size of their own, and frames read as
// pictures go through the pictures' classes, so their resize reaches no
// more than the pictures' does. A pair's classes are its frames' own.
func (t *Tower) videoReadable() error {
	v, g := t.Video, t.Geometry
	switch {
	case len(t.Chain) > 0:
		return fmt.Errorf("jlm: the tower's video is read by a chain's pictures, which are not each of a size of their own")
	case g == nil || !v.AsPictures() || v.Frames == nil:
	case v.Frames.Bounds.MaxPix > g.Bounds.MaxPix || v.Frames.Bounds.MaxPatches > g.Bounds.MaxPatches:
		return fmt.Errorf("jlm: the tower's video frames reach %d pixels and %d patches, past its pictures' %d and %d",
			v.Frames.Bounds.MaxPix, v.Frames.Bounds.MaxPatches, g.Bounds.MaxPix, g.Bounds.MaxPatches)
	}
	return nil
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
	if len(p.Ops) == 0 || p.NIn == 0 && p.Ops[0].Code != TOpFrames && p.Ops[0].Code != TOpPicFloats {
		return fmt.Errorf("jlm: the tower's %s has %d inputs and %d ops", name, p.NIn, len(p.Ops))
	}
	for i, op := range p.Ops {
		made := int(p.NIn) + i
		for _, v := range op.In {
			if int(v) >= made {
				return fmt.Errorf("jlm: the tower's %s op %d reads value %d before it is made", name, i, v)
			}
		}
		in, bind := op.arity()
		switch {
		case retired(op.Code) != "":
			return fmt.Errorf("jlm: the tower's %s op %d is code %d, %s, which this build reads as a stated gather: convert the model again",
				name, i, op.Code, retired(op.Code))
		case op.Code == 0 || op.Code >= topCodes:
			return fmt.Errorf("jlm: the tower's %s op %d is code %d, which this build does not know", name, i, op.Code)
		case in >= 0 && len(op.In) != in:
			return fmt.Errorf("jlm: the tower's %s op %d (code %d) reads %d values, want %d", name, i, op.Code, len(op.In), in)
		case len(op.Bind) < bind[0] || len(op.Bind) > bind[1]:
			return fmt.Errorf("jlm: the tower's %s op %d (code %d) binds %d weights, want %d to %d", name, i, op.Code, len(op.Bind), bind[0], bind[1])
		case (op.Code == TOpPatchify || op.Code == TOpRegroup || op.Code == TOpPool || op.Code == TOpFold ||
			op.Code == TOpRowBreak || op.Code == TOpWrapRows || op.Code == TOpPosAxes || op.Code == TOpMarkRow || op.Code == TOpPosBuckets ||
			op.Code == TOpRowsAttend) && op.Span <= 0:
			return fmt.Errorf("jlm: the tower's %s op %d groups by %d", name, i, op.Span)
		case op.Code == TOpRowBreak && op.Offset&^1 != 0:
			return fmt.Errorf("jlm: the tower's %s op %d breaks rows with an offset of %d", name, i, op.Offset)
		case op.Code == TOpRowsAttend && !(len(op.In) == 3 && len(op.Bind) == 0 || len(op.In) == 4 && len(op.Bind) == 1):
			return fmt.Errorf("jlm: the tower's %s op %d attends over %d values by %d tables", name, i, len(op.In), len(op.Bind))
		case (op.Code == TOpRowGroupSum || op.Code == TOpRowGroupMean) && (op.Span < 0 || op.Width != 0):
			return fmt.Errorf("jlm: the tower's %s op %d pools groups of at most %d into rows of %d", name, i, op.Span, op.Width)
		case op.Code == TOpRowGroupSpread && (op.Span != 0 || op.Width < 0):
			return fmt.Errorf("jlm: the tower's %s op %d spreads groups of at most %d over %d rows", name, i, op.Span, op.Width)
		case op.Code == TOpGatherElems && (op.Width < 1 || op.Expr == nil):
			return fmt.Errorf("jlm: the tower's %s op %d gathers elements into rows of %d", name, i, op.Width)
		case op.Code == TOpPicFloats && (op.Width < 1 || op.Span < 1):
			return fmt.Errorf("jlm: the tower's %s op %d reads %d rows of %d floats", name, i, op.Span, op.Width)
		case op.Code == TOpFrames && (op.Width < 2 || op.Stride < 1):
			return fmt.Errorf("jlm: the tower's %s op %d frames %d samples every %d", name, i, op.Width, op.Stride)
		case op.Code == TOpFeatureNorm && op.Eps <= 0:
			return fmt.Errorf("jlm: the tower's %s op %d normalises features with an epsilon of %v", name, i, op.Eps)
		case op.Code == TOpSplitRows && op.Width < 1:
			return fmt.Errorf("jlm: the tower's %s op %d splits rows into %d elements", name, i, op.Width)
		case op.Code == TOpRowConv && (op.Span < 1 || op.Span%2 == 0):
			return fmt.Errorf("jlm: the tower's %s op %d convolves rows by %d taps", name, i, op.Span)
		case (op.Code == TOpLayerNorm || op.Code == TOpRMSNorm) && op.Eps <= 0:
			return fmt.Errorf("jlm: the tower's %s op %d has an epsilon of %v", name, i, op.Eps)
		case op.Code == TOpNGramRows && (op.Span < 2 || op.Width <= 0 || !op.Hash.fits(op.Span, op.Width)):
			return fmt.Errorf("jlm: the tower's %s op %d gathers %d-grams %d wide by a hash of %+v", name, i, op.Span, op.Width, op.Hash)
		case op.Code != TOpNGramRows && op.Hash != nil:
			return fmt.Errorf("jlm: the tower's %s op %d (code %d) states a hash", name, i, op.Code)
		case op.Code == TOpTailConv && (op.Span < 1 || op.Offset < 1 || op.Width <= 0):
			return fmt.Errorf("jlm: the tower's %s op %d convolves %d taps %d apart over %d channels", name, i,
				op.Span, op.Offset, op.Width)
		case op.Code == TOpRope && (op.Span <= 0 || op.Chain > RopeNeox):
			return fmt.Errorf("jlm: the tower's %s op %d turns heads of %d laid out as %d", name, i, op.Span, op.Chain)
		case op.Code == TOpSlice && op.Width <= 0:
			return fmt.Errorf("jlm: the tower's %s op %d slices %d elements", name, i, op.Width)
		case op.Code == TOpGather && len(op.In) == 0 && len(op.Bind) == 0:
			return fmt.Errorf("jlm: the tower's %s op %d gathers from no source", name, i)
		case op.Code == TOpStated && (op.Expr == nil || op.Width < 0 || op.Width == 0 && len(op.In) == 0):
			return fmt.Errorf("jlm: the tower's %s op %d states no expression or no width", name, i)
		case op.Offset < 0:
			return fmt.Errorf("jlm: the tower's %s op %d offsets by %d", name, i, op.Offset)
		case op.Code == TOpPosResample && (op.Span < 2 || op.Chain < ResampleAligned || op.Chain > ResampleHalfPixel ||
			op.Filter < TapsBilinear || op.Filter > TapsAntialias):
			return fmt.Errorf("jlm: the tower's %s op %d resamples a table %d a side by chain %d and taps %d",
				name, i, op.Span, op.Chain, op.Filter)
		case op.Code != TOpPosResample && (op.Chain != 0 && op.Code != TOpRope || op.Filter != 0):
			return fmt.Errorf("jlm: the tower's %s op %d (code %d) states a resample", name, i, op.Code)
		case (op.Code == TOpUnfold || op.Code == TOpConv) && (op.Span < 1 || op.Span%2 == 0 || op.Stride < 1 || op.GridW < 1):
			return fmt.Errorf("jlm: the tower's %s op %d convolves %d taps a side at stride %d over a grid %d wide", name, i,
				op.Span, op.Stride, op.GridW)
		case op.Code == TOpUnfold && op.Width < op.Span*op.Span:
			return fmt.Errorf("jlm: the tower's %s op %d unfolds %d taps into %d", name, i, op.Span*op.Span, op.Width)
		case op.Code == TOpUpsample && (op.Span < 2 || op.GridW < 1):
			return fmt.Errorf("jlm: the tower's %s op %d upsamples by %d a grid %d wide", name, i, op.Span, op.GridW)
		case op.Code == TOpRowsAttend && (op.Width < 0 || op.Width > 0 && op.Span%op.Width != 0):
			return fmt.Errorf("jlm: the tower's %s op %d attends %d heads over %d", name, i, op.Span, op.Width)
		case op.Code != TOpUnfold && op.Code != TOpConv && op.Code != TOpUpsample && op.Code != TOpPool && op.GridW != 0:
			return fmt.Errorf("jlm: the tower's %s op %d (code %d) states a grid %d wide", name, i, op.Code, op.GridW)
		case op.Code != TOpUnfold && op.Code != TOpConv && op.Code != TOpFrames && op.Stride != 0:
			return fmt.Errorf("jlm: the tower's %s op %d (code %d) states a stride of %d", name, i, op.Code, op.Stride)
		}
		if op.Code == TOpGather || op.Code == TOpGatherElems {
			if err := op.validGather(); err != nil {
				return fmt.Errorf("jlm: the tower's %s op %d: %w", name, i, err)
			}
		} else if op.Expr != nil {
			if err := op.Expr.Valid(); err != nil {
				return fmt.Errorf("jlm: the tower's %s op %d: %w", name, i, err)
			}
			if n := op.Expr.Reads(); n != len(op.In) {
				return fmt.Errorf("jlm: the tower's %s op %d states an expression of %d operands over %d", name, i, n, len(op.In))
			}
		}
	}
	if int(p.Out) >= int(p.NIn)+len(p.Ops) {
		return fmt.Errorf("jlm: the tower's %s returns value %d, past its last", name, p.Out)
	}
	return nil
}

// arity is the values op reads (-1 for any number) and the least and most
// weights it binds.
func (op *TowerOp) arity() (in int, bind [2]int) {
	switch op.Code {
	case TOpPatchify, TOpDropRows, TOpRegroup, TOpPool, TOpFold:
		return 1, [2]int{0, 0}
	case TOpPosAxes, TOpPosBuckets, TOpTableRows:
		return 0, [2]int{1, 1}
	case TOpRowsAttend:
		return -1, [2]int{0, 1}
	case TOpFrames, TOpPicFloats:
		return 0, [2]int{0, 0}
	case TOpFeatureNorm, TOpSplitRows, TOpGatherElems:
		return 1, [2]int{0, 0}
	case TOpRowGroupSum, TOpRowGroupMean, TOpRowGroupSpread:
		return 2, [2]int{0, 0}
	case TOpRowConv:
		return 1, [2]int{1, 1}
	case TOpUnfold, TOpUpsample:
		return 1, [2]int{0, 0}
	case TOpConv, TOpAppendRow:
		return 1, [2]int{1, 1}
	case TOpMarkRow, TOpTailRow:
		return 1, [2]int{1, 1}
	case TOpLinear, TOpLayerNorm:
		return 1, [2]int{1, 2}
	case TOpRMSNorm:
		return 1, [2]int{0, 1}
	case TOpLeadRow, TOpScale, TOpShift, TOpTailConv, TOpRowBreak:
		return 1, [2]int{1, 1}
	case TOpWrapRows:
		return 1, [2]int{2, 2}
	case TOpNGramRows:
		return 0, [2]int{1, 1}
	case TOpSum, TOpMax, TOpSlice, TOpRope:
		return 1, [2]int{0, 0}
	case TOpConcat:
		return -1, [2]int{0, 0}
	case TOpPosTable, TOpPosResample:
		return 0, [2]int{1, 1}
	case TOpAdd, TOpSub:
		return 2, [2]int{0, 0}
	case TOpStated:
		return -1, [2]int{0, 0}
	case TOpGather:
		return -1, [2]int{0, 2}
	}
	return -1, [2]int{0, 0}
}

// Roles is every role the tower's programs bind, each once, in order.
func (t *Tower) Roles() []Role {
	var out []Role
	seen := map[Role]bool{}
	for _, p := range []*Program{&t.Entry, &t.Head} {
		for _, op := range p.Ops {
			for _, r := range op.Bind {
				if !seen[r] {
					seen[r] = true
					out = append(out, r)
				}
			}
		}
	}
	return out
}

func encodeTower(w *wbuf, t *Tower) {
	w.u16(t.Version)
	w.u32(uint32(len(t.Pre)))
	for _, s := range t.Pre {
		w.u16(uint16(s.Kind))
		w.u32(uint32(len(s.Ints)))
		for _, v := range s.Ints {
			w.i32(v)
		}
		w.u32(uint32(len(s.Floats)))
		for _, v := range s.Floats {
			w.f32(v)
		}
	}
	encodeProgram(w, &t.Entry)
	b := &t.Block
	w.u32(b.NHead)
	w.u32(b.NKVHead)
	w.u32(b.HeadDim)
	w.u8(uint8(b.Norm))
	w.f32(b.Eps)
	w.f32(b.AttnScale)
	encodeExpr(w, &b.Act)
	w.f32(b.Rope.Base)
	w.i32(b.Rope.Dim)
	w.bool(b.Rope.Neox)
	w.u32(uint32(len(b.Rope.Runs)))
	for _, run := range b.Rope.Runs {
		w.i32(run.Pairs)
		w.i32(run.Axis)
		w.i32(run.Freq)
	}
	w.i32(b.Window)
	w.u32(uint32(len(b.Full)))
	for _, i := range b.Full {
		w.i32(i)
	}
	w.bool(b.VNorm)
	w.i32(b.Rope.Origin)
	encodeProgram(w, &t.Head)
	for _, ids := range [][]int32{t.Span.Before, t.Span.After} {
		w.u32(uint32(len(ids)))
		for _, id := range ids {
			w.i32(id)
		}
	}
	w.str(t.Span.BeforeText)
	w.str(t.Span.IndexBefore)
	w.str(t.Span.IndexAfter)
	w.str(t.Span.AfterText)
	w.bool(t.Span.Bidir)
	w.str(t.Span.Mark)
	w.i32(t.Span.GridDiv)
	w.u32(uint32(len(t.Taps)))
	for i := range t.Taps {
		w.i32(t.Taps[i].Block)
		encodeProgram(w, &t.Taps[i].Prog)
	}
	w.u32(uint32(len(t.Chain)))
	for i := range t.Chain {
		w.i32(t.Chain[i].Rows)
		w.i32(t.Chain[i].Width)
		encodeProgram(w, &t.Chain[i].Prog)
	}
	w.u32(uint32(len(t.HeadFrom)))
	for _, b := range t.HeadFrom {
		w.i32(b)
	}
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

func decodeTower(r *rbuf) *Tower {
	t := &Tower{Version: r.u16()}
	// The record is the section's last: another revision's is left unread
	// and refused by Valid by its number.
	if t.Version != TowerVersion {
		r.b = nil
		return t
	}
	// Each count is bounded by its element's least size in what is left, so
	// a corrupt record cannot size an allocation (RULE 9).
	for range r.count(10) {
		s := PreStep{Kind: PreKind(r.u16())}
		for range r.count(4) {
			s.Ints = append(s.Ints, r.i32())
		}
		for range r.count(4) {
			s.Floats = append(s.Floats, r.f32())
		}
		t.Pre = append(t.Pre, s)
	}
	decodeProgram(r, &t.Entry)
	b := &t.Block
	b.NHead, b.NKVHead, b.HeadDim = r.u32(), r.u32(), r.u32()
	b.Norm = NormKind(r.u8())
	b.Eps, b.AttnScale = r.f32(), r.f32()
	decodeExpr(r, &b.Act)
	b.Rope.Base, b.Rope.Dim, b.Rope.Neox = r.f32(), r.i32(), r.bool()
	for range r.count(12) {
		b.Rope.Runs = append(b.Rope.Runs, TowerRopeRun{Pairs: r.i32(), Axis: r.i32(), Freq: r.i32()})
	}
	b.Window = r.i32()
	for range r.count(4) {
		b.Full = append(b.Full, r.i32())
	}
	b.VNorm = r.bool()
	b.Rope.Origin = r.i32()
	decodeProgram(r, &t.Head)
	for _, ids := range []*[]int32{&t.Span.Before, &t.Span.After} {
		for range r.count(4) {
			*ids = append(*ids, r.i32())
		}
	}
	t.Span.BeforeText, t.Span.IndexBefore, t.Span.IndexAfter, t.Span.AfterText = r.str(), r.str(), r.str(), r.str()
	t.Span.Bidir = r.bool()
	t.Span.Mark = r.str()
	t.Span.GridDiv = r.i32()
	// A tap is at least its block and an empty program's three counts.
	for range r.count(12) {
		tp := TowerTap{Block: r.i32()}
		decodeProgram(r, &tp.Prog)
		t.Taps = append(t.Taps, tp)
	}
	// A chained block is at least its rows, its width and an empty
	// program's three counts.
	for range r.count(16) {
		cb := ChainBlock{Rows: r.i32(), Width: r.i32()}
		decodeProgram(r, &cb.Prog)
		t.Chain = append(t.Chain, cb)
	}
	for range r.count(4) {
		t.HeadFrom = append(t.HeadFrom, r.i32())
	}
	return t
}

func decodeProgram(r *rbuf, p *Program) {
	p.NIn = r.u16()
	for range r.count(37) {
		op := TowerOp{Code: OpCode(r.u16())}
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
	t := 0
	for _, op := range p.Ops {
		switch op.Code {
		case TOpNGramRows:
			t += int(op.Span) - 1
		case TOpTailConv:
			t += int(op.Span-1) * int(op.Offset) * int(op.Width)
		}
	}
	return t
}

// chainValid holds a chained tower to its shape: every block a program over
// one grid of rows, no repeated block or taps beside the chain, and the head
// reading the last block's rows and each HeadFrom block's, earlier ones.
func (t *Tower) chainValid() error {
	if b := t.Block; b.NHead != 0 || b.NKVHead != 0 || b.HeadDim != 0 || len(b.Rope.Runs) > 0 || b.Window != 0 || len(t.Taps) > 0 {
		return fmt.Errorf("jlm: the tower states a chain of %d blocks and a repeated block or taps beside it", len(t.Chain))
	}
	if t.ChainGroup < 0 {
		return fmt.Errorf("jlm: the tower's chain groups %d rows a group", t.ChainGroup)
	}
	for i := range t.Chain {
		cb := &t.Chain[i]
		if cb.Rows < 1 || cb.Width < 1 || int(cb.Prog.NIn) != 1+len(cb.From) {
			return fmt.Errorf("jlm: the tower's chained block %d reads %d rows of %d in %d values beside %d sources",
				i, cb.Rows, cb.Width, cb.Prog.NIn, len(cb.From))
		}
		if err := t.sourcesValid(cb.From, i, fmt.Sprintf("chained block %d", i)); err != nil {
			return err
		}
		if err := cb.Prog.valid(fmt.Sprintf("chained block %d", i)); err != nil {
			return err
		}
	}
	if int(t.Head.NIn) != 1+len(t.HeadFrom) {
		return fmt.Errorf("jlm: the tower's head reads %d values and %d blocks' rows beside the last's", t.Head.NIn, len(t.HeadFrom))
	}
	return t.sourcesValid(t.HeadFrom, len(t.Chain)-1, "head")
}

// sourcesValid holds from, the sources a chained block or the head reads
// beside the rows the one before it left, to the chain: each an earlier
// block than at, in ascending order, or the grouping's bounds, which only a
// chain that groups rows has.
func (t *Tower) sourcesValid(from []int32, at int, what string) error {
	last := int32(-1)
	for _, b := range from {
		if b == ChainBounds {
			if t.ChainGroup == 0 {
				return fmt.Errorf("jlm: the tower's %s reads the chain's grouping bounds and the chain groups no rows", what)
			}
			continue
		}
		if b < 0 || int(b) >= at || b <= last {
			return fmt.Errorf("jlm: the tower's %s reads block %d's rows of a chain of %d", what, b, len(t.Chain))
		}
		last = b
	}
	return nil
}

// groupTag opens the chain's grouping record in the vision section's tail:
// a quiet NaN of a payload no other tail record's is, so a build that reads
// no grouping refuses the tail rather than read it as a label.
const groupTag = 0x7fc00005

// groupRecord is the grouping record's revision.
const groupRecord = 1

// groups says t's chain states a grouping or any block source, so a record
// is written for it: a tower with neither is the bytes it was.
func (t *Tower) groups() bool {
	if t == nil {
		return false
	}
	if t.ChainGroup != 0 {
		return true
	}
	for i := range t.Chain {
		if len(t.Chain[i].From) > 0 {
			return true
		}
	}
	return false
}

// encodeGroups writes the chain's grouping of each tower given, in the
// order they were encoded, as the vision section's tail record: how many
// fine rows a group holds and the sources each block reads beside the rows
// the block before it left.
func encodeGroups(w *wbuf, ts []*Tower) {
	w.u32(groupTag)
	w.u32(groupRecord)
	w.u32(uint32(len(ts)))
	for _, t := range ts {
		w.i32(t.ChainGroup)
		w.u32(uint32(len(t.Chain)))
		for i := range t.Chain {
			w.u32(uint32(len(t.Chain[i].From)))
			for _, b := range t.Chain[i].From {
				w.i32(b)
			}
		}
	}
}

// decodeGroups reads the grouping record into the towers given, in the
// order they were encoded; a record for more towers than there are is
// refused.
func decodeGroups(r *rbuf, ts []*Tower) {
	if tag := r.u32(); r.err == nil && tag != groupTag {
		r.err = fmt.Errorf("jlm: a chain grouping tagged %#x", tag)
		return
	}
	rev := r.u32()
	if r.err == nil && rev != groupRecord {
		r.err = fmt.Errorf("jlm: a chain grouping of revision %d, where this build reads %d", rev, groupRecord)
		return
	}
	n := r.count(8)
	if r.err == nil && n > len(ts) {
		r.err = fmt.Errorf("jlm: a chain grouping for %d towers and the container states %d", n, len(ts))
		return
	}
	for k := range n {
		t := ts[k]
		group, blocks := r.i32(), r.count(4)
		if r.err == nil && blocks != len(t.Chain) {
			r.err = fmt.Errorf("jlm: a chain grouping over %d blocks and the tower chains %d", blocks, len(t.Chain))
			return
		}
		t.ChainGroup = group
		for i := range blocks {
			for range r.count(4) {
				t.Chain[i].From = append(t.Chain[i].From, r.i32())
			}
		}
	}
}

// towersOf is the vision section's chained towers in the order they are
// encoded: the vision tower, then the audio tower where the section carries
// both.
func towersOf(v *Vision) []*Tower {
	var ts []*Tower
	if v.Tower != nil {
		ts = append(ts, v.Tower)
		if v.Audio != nil && v.Audio.Tower != nil {
			ts = append(ts, v.Audio.Tower)
		}
	}
	return ts
}

// graphTowers is every tower whose entry, head, blocks or taps are stated as
// graphs, in the order the graph record writes them: the picture's, the
// clip's, and the denoiser's after them. It is the graph record's order alone
// -- the other records are positional over towersOf and must not shift.
func graphTowers(v *Vision) []*Tower {
	ts := towersOf(v)
	if v.Motion != nil && v.Motion.Tower != nil {
		ts = append(ts, v.Motion.Tower)
	}
	return ts
}

// groupedTowers is towersOf up to the last tower that states a grouping,
// empty where none does: the record is positional, so a tower before a
// grouped one is written with none of its own.
func groupedTowers(v *Vision) []*Tower {
	ts := towersOf(v)
	for len(ts) > 0 && !ts[len(ts)-1].groups() {
		ts = ts[:len(ts)-1]
	}
	return ts
}
