package model

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"maps"
	"math"
	"slices"
	"sync"
	"unsafe"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// An input as its container states it (fed), lowered into the engine's
// graphs: an entry from what the input brings to the first block's rows, the
// blocks its rows run through, and the program writing the last block's rows
// where they go. Nothing here knows a family: each graph is the container's
// steps and ops, op for op, and the tensors its inventory holds.

// InputGraphs is one input's graphs: an entry for each sample format a
// decoded input arrives in, a graph a block, and the rows program (Head),
// with what its input op and its programs' output ops state.
type InputGraphs struct {
	// Reads is the input program's name (jlm.FrontInputPixels and its kind);
	// First the block its rows enter, NBlocks the blocks they run through
	// and NEmbd the width they enter at; Width the width of the rows Head
	// writes.
	Reads                 string
	First, NBlocks, NEmbd int
	Width                 int
	// Rate, Hop, MostSamples and EntryDrop are a sampled input's
	// (graph.Attrs.Rate); Asks, CondWidth and CondRows a stepped one's; the
	// readout's ReadoutRows and RowParts.
	Rate, Hop, MostSamples int
	EntryDrop              int
	Asks                   *jlm.Asks
	CondWidth, CondRows    int
	ReadoutRows, RowParts  int
	// Rotary is the blocks' rotary as their table turns it; Prompt how the
	// rows stand in a prompt (the rows program's graph.Attrs.Prompt).
	Rotary graph.Rotary
	Prompt jlm.PromptSpan
	// Convs are the strided convolutions of the entry: what its rows come
	// out of. Empty for an entry that strides nothing.
	Convs []StridedConv
	// classes is every size the entry is formed for, smallest first: a
	// fixed input's one, or squares of growing sides for a picture resized
	// to a size of its own (jlm.PreResizeLive).
	Classes []inputClass
	Blocks  []*graph.Graph
	Head    *graph.Graph
	// ClassHeads is the rows program bound to each class's rows, the
	// pictures' classes then the video's, where it states a grid of its
	// own (graph.Value.Rows): a grid stated at the most rows a call takes
	// would size every call's buffers at the largest class. None where the
	// program states no grid, whose one form takes any class's rows.
	ClassHeads []*graph.Graph
	// Chain says the blocks each run a program of their own (jlm.Geom.Rows), each a
	// graph over a grid of its own after the one before it; HeadFrom
	// the blocks whose rows the head reads beside the last's.
	Chain    bool
	HeadFrom []int
	// ChainFrom is the sources each chained block reads beside the rows the
	// block before it left (jlm.Geom.From): an earlier block's index,
	// or jlm.ChainBounds for the chain's grouping bounds. HeadFrom is the
	// head's, read the same way.
	ChainFrom [][]int
	// ChainGroup is the fine rows one group of the chain's grouping holds,
	// Fine the rows of the geometry it groups -- the chain's rows where the
	// bounds are first read, which is the entry's for a chain that pools
	// them straight away -- and Groups the groups of Fine of them. All three
	// are 0 for a chain that groups no rows (graph.Attrs.Group); where
	// they are set the chain's blocks run over two geometries, Fine rows and
	// Groups coarse ones.
	ChainGroup, Fine, Groups int
	// Taps is each tap program's graph, TapBlocks the block, counted from
	// First, whose rows it reads and TapInto the block whose rows it adds
	// into.
	Taps      []*graph.Graph
	TapBlocks []int
	TapInto   []int
	// rows is the most rows the entry writes and every block reads, lead the
	// class rows before the patches; side a fixed picture's patch grid's
	// width and patch a patch's side in pixels; out the rows the head writes
	// for rows rows, one a token of the picture's span.
	Rows, Lead, Side, Patch, Out int
	// gridDiv is the language model's grid over the patches'
	// (jlm.PromptSpan.GridDiv); merge the side of the merge windows the patch
	// rows are ordered in and window that of the windows of them, in merge
	// windows; full says block i attends the whole picture.
	GridDiv, Merge, Window int
	// Line and Ends are the rows the head adds to the merged grid's: Line
	// after each of its rows, Ends before and after it; Frame the merge they
	// count the grid over.
	Line, Ends, Frame int
	// Trim is the break rows the frame leaves off its last row: 1 where the
	// head breaks after each merged row but the last.
	Trim int
	// Fixed is the rows the head writes for a square whatever its grid,
	// its marker rows aside (a resampler's queries attend); 0 for
	// a head whose rows follow the grid.
	Fixed int
	// Marks is the most marker rows the head writes around a square's rows
	// (the runs before and after the grid), each run where the square names one
	// (Square.Mark, Square.Trail).
	Marks int
	// Tail is the class rows after the patches.
	Tail int
	// Geometry is how a picture becomes the input's squares
	// (jlm.PictureGeometry, PictureSquares).
	Geometry *jlm.PictureGeometry
	// Video is how the input reads a video (jlm.Video), nil for none, and
	// Videos its entry's classes over a pair of frames, one for each
	// picture class's size.
	Video  *jlm.Video
	Videos []inputClass
	// Stages is the entries of the whole-picture resizes the geometries
	// state before their squares (jlm.PictureGeometry.Stages), smallest
	// first, each up to its pixels: the picture's bytes at a stage's size,
	// which the next stage and the squares read.
	Stages []inputClass
	// Vips is the entry of the passes of libvips' resize
	// (composer.VipsPasses) that take a picture to its square's size, which
	// the square's resize then holds, where the input resizes by libvips'
	// (jlm.FilterVipsLanczos3); nil where it does not.
	Vips *inputClass
	// table and planes are the blocks' rotary table and its planes, nil for
	// blocks that turn nothing.
	Table  *graph.Graph
	Planes []float32
	// holders is what each chat template writes for a picture and for a
	// video, by the template's source (mediaPlaceholder).
	holders sync.Map
}

// inputClass is one size the entry is formed for: its graph for each sample
// format, its picture op's attributes and its rows.
type inputClass struct {
	Entry map[uint8]*graph.Graph
	// Band is the class's band graphs, where its resize is Pillow's
	// (graph.PicBand), by BandKey; BandRuns the band graphs each entry runs
	// first, in order. Its entries' picture ops then finish the bands' sums.
	Band     map[uint8]*graph.Graph
	BandRuns map[uint8][]uint8
	Pic      graph.Attrs
	Rows     int
}

// placeholder is what the template src writes for an image part, or a video
// part, read off it once.
func (tg *InputGraphs) placeholder(c *CompiledChat, src, bos, eos, mark string, video bool) (string, error) {
	key := holderKey{src, video}
	if ph, ok := tg.holders.Load(key); ok {
		return ph.(string), nil
	}
	ph, err := mediaPlaceholder(c, src, bos, eos, mark, video)
	if err != nil {
		return "", err
	}
	tg.holders.Store(key, ph)
	return ph, nil
}

// holderKey names a template's placeholder: its source and the part's kind.
type holderKey struct {
	src   string
	video bool
}

// bindInputBlocks binds the blocks past the ones keeping a history -- each
// a layer of the model at its index in the one block space, read from its
// own page -- and the tensors of the programs outside the blocks
// (ProgramDense, TapTensors): every vector read once, every matrix a
// descriptor recorded by its role (layer.mats), which an instance's copy
// binds (BindDense, BindBlock).
func (m *Model) bindInputBlocks(c *jlm.File) error {
	hist, n := c.Config().HistoryBlocks(), c.Blocks()
	if n <= hist {
		return nil
	}
	if hist < len(m.Layers) {
		return fmt.Errorf("model: %d blocks keep a history and %d run a token's rows", hist, len(m.Layers))
	}
	// The blocks are bound where they live: a matrix is recorded by a
	// pointer into its layer (layer.mats), which a copy would leave behind.
	if cap(m.Layers) < n {
		return fmt.Errorf("model: room for %d blocks, %d made", n, cap(m.Layers))
	}
	m.Layers, m.history = m.Layers[:n], hist
	pageBlock := map[int32]int{}
	for li := hist; li < n; li++ {
		pageBlock[int32(c.PageOf(li))] = li
	}
	progs := programRoles(c)
	tapAt := map[int32]int{}
	for j, b := range tapReads(c) {
		tapAt[b] = j
	}
	m.TapTensors = make([]Layer, len(tapAt))
	for i := range c.Entries() {
		e := &c.Entries()[i]
		var l *Layer
		switch {
		case e.Block >= 0:
			li, ok := pageBlock[e.Block]
			if !ok {
				continue
			}
			l = &m.Layers[li]
		case e.Index >= 0:
			j, ok := tapAt[e.Index]
			if !ok {
				continue
			}
			l = &m.TapTensors[j]
		case progs[e.Role]:
			l = &m.ProgramDense
		default:
			continue
		}
		if e.Role.Expanded() || e.NDim < 2 || squeezed(e) {
			x, err := entryVector(c, e)
			if err != nil {
				return err
			}
			l.Vecs = append(l.Vecs, nn.RoleVector{Role: e.Role, V: x})
			continue
		}
		st, err := entryTensor(e)
		if err != nil {
			return err
		}
		l.Mats = append(l.Mats, roleTensor{e.Role, &st})
	}
	return nil
}

// programRoles is the roles of the dense tensors the front table's programs
// over a request's rows bind (jlm.OverRequestRows): what no token block and
// no head reads.
func programRoles(c *jlm.File) map[jlm.Role]bool {
	out := map[jlm.Role]bool{}
	f := &c.Config().Front
	for i, name := range f.Names {
		if !jlm.OverRequestRows(name) {
			continue
		}
		g, err := graph.DecodeUnverified([]byte(f.Graphs[i]), -1)
		if err != nil {
			continue
		}
		for j := range g.Ops {
			for _, w := range g.Ops[j].Weight {
				out[w.Role] = true
			}
		}
	}
	return out
}

// tapReads is the block each tap program of the front table reads, in the
// table's order: its tensors are the dense region's at that block's index.
func tapReads(c *jlm.File) []int32 {
	var out []int32
	f := &c.Config().Front
	for i, name := range f.Names {
		if name != jlm.FrontTap {
			continue
		}
		if _, w, err := stored(f.Graphs[i]); err == nil && len(w.Attr.Out().From) == 1 {
			out = append(out, w.Attr.Out().From[0])
		}
	}
	return out
}

// tapFacts is the inventory of the tensors a tap reading block b binds: the
// dense region's at index b.
func (m *Model) tapFacts(b int32) graph.Facts {
	return m.factsOf(func(e *jlm.Entry) bool { return e.Block == jlm.DenseBlock && e.Index == b })
}

// TapFormats is the container's type of every tensor tap graph g reading
// block b binds.
func (m *Model) TapFormats(b int32, g *graph.Graph) map[jlm.Role]jlm.Type {
	out := map[jlm.Role]jlm.Type{}
	for _, o := range g.Ops {
		for _, w := range o.Weight {
			if e, ok := m.Container.Find(w.Role, jlm.DenseBlock, b); ok {
				out[w.Role] = e.Type
			}
		}
	}
	return out
}

// squeezed reports whether e is a vector stored with trailing dimensions
// of 1 (InternViT's class embedding, [1024, 1, 1]).
func squeezed(e *jlm.Entry) bool {
	for d := 1; d < int(e.NDim); d++ {
		if e.Dims[d] != 1 {
			return false
		}
	}
	return true
}

// factsOf is the shapes of the container's tensors keep holds.
func (m *Model) factsOf(keep func(*jlm.Entry) bool) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range m.Container.Entries() {
		e := &m.Container.Entries()[i]
		if !keep(e) {
			continue
		}
		s := graph.Shape{K: e.K()}
		if e.NDim >= 2 && !squeezed(e) {
			// Every trailing dimension's rows, as the tensor's load counts
			// them: a stack of tables is its tables' rows back to back.
			s.Rows = 1
			for d := 1; d < int(e.NDim); d++ {
				s.Rows *= int(e.Dims[d])
			}
		}
		inv[e.Role] = s
	}
	return graph.Facts{Inventory: inv}
}

// DenseFacts is the shapes of the tensors outside every block, which the
// programs outside the blocks bind.
func (m *Model) DenseFacts() graph.Facts {
	return m.factsOf(func(e *jlm.Entry) bool { return e.Block == jlm.DenseBlock && e.Index < 0 })
}

// BlockFacts is the shapes of the tensors block li reads, on its page.
func (m *Model) BlockFacts(li int) graph.Facts {
	pg := int32(m.Container.PageOf(li))
	return m.factsOf(func(e *jlm.Entry) bool { return e.Block == pg && e.Index < 0 })
}

// Formats is the container's type of every tensor g binds: a block's on
// its page, a program's outside every block.
func (m *Model) Formats(g *graph.Graph) map[jlm.Role]jlm.Type {
	b := int32(jlm.DenseBlock)
	if g.Block >= 0 {
		b = int32(m.Container.PageOf(g.Block))
	}
	out := map[jlm.Role]jlm.Type{}
	for _, o := range g.Ops {
		for _, w := range o.Weight {
			if e, ok := m.Container.Find(w.Role, b, -1); ok {
				out[w.Role] = e.Type
			}
		}
	}
	return out
}

// SampleRows is the frames an input of n samples makes in the entry and the
// rows of them its blocks read, both from the stated entry: the centred
// frames one more than its hops, those the feature norm keeps (EntryDrop
// fewer), then each strided convolution's output side,
// (L + 2*Offset - Taps)/Stride + 1. An input stating no hop makes no frames.
func (tg *InputGraphs) SampleRows(n int) (frames, rows int) {
	if tg.Hop == 0 {
		return 0, 0
	}
	frames = n/tg.Hop + 1
	rows = frames - tg.EntryDrop
	for _, c := range tg.Convs {
		rows = max(rows+2*c.Offset-c.Taps, 0)/c.Stride + 1
	}
	return frames, rows
}

// StridedConv is one strided convolution of an entry: what its rows come
// out of it.
type StridedConv struct{ Taps, Stride, Offset int }

// SampleLength is the samples the input reads of a clip that makes outputs
// at its stated rate: cut to the most it reads and padded with silence to
// half a second, as audio.waveform makes them.
func (tg *InputGraphs) SampleLength(outputs int) int {
	return max(min(outputs, tg.MostSamples), tg.Rate/2)
}

// clipInput is the input a clip the caller brought goes through. Resolving
// it from what the INPUT is, once and here, is the caller naming what it
// has; everything past it takes the input.
func (m *Model) clipInput() (*InputGraphs, int, error) {
	i := m.InputOf(jlm.FrontInputSamples)
	if i < 0 {
		return nil, -1, fmt.Errorf("model: no input of this model reads samples")
	}
	return m.Inputs[i], i, nil
}

// ClipSamples is the samples a clip makes at its input's stated rate as that
// input reads them: ffmpeg's resample of its mono mix (composer.SWR,
// composer.MonoMix), cut and padded (SampleLength).
func (m *Model) ClipSamples(c Clip) (int, error) {
	r, _, err := m.clipInput()
	if err != nil {
		return 0, err
	}
	if composer.SoundBytes(c.Format) == 0 || c.Channels < 1 || c.Rate < 1 {
		return 0, fmt.Errorf("model: a clip of sample format %d, %d channel(s) at %d Hz", c.Format, c.Channels, c.Rate)
	}
	if c.Frames() == 0 {
		return 0, fmt.Errorf("model: an empty clip")
	}
	if _, err := composer.MonoMix(c.Channels, c.Mask); err != nil {
		return 0, err
	}
	s, err := composer.NewSWR(c.Rate, r.Rate)
	if err != nil {
		return 0, err
	}
	if s.Taps*c.Channels > composer.SoundTapsMax {
		return 0, fmt.Errorf("model: a clip of %d channel(s) at %d Hz resamples through %d taps of each, past the sound op's %d",
			c.Channels, c.Rate, s.Taps, composer.SoundTapsMax)
	}
	_, n := s.Clip(c.Frames())
	return r.SampleLength(n), nil
}

// ClipSpan is a voice clip as a span of the prompt: the clip as its
// container stores it, the rows its input writes for it (ClipSamples) and a
// key over what decides them.
func (m *Model) ClipSpan(clip Clip) (Span, error) {
	r, at, err := m.clipInput()
	if err != nil {
		return Span{}, err
	}
	n, err := m.ClipSamples(clip)
	if err != nil {
		return Span{}, err
	}
	_, rows := r.SampleRows(n)
	h := sha256.New()
	h.Write([]byte("clip"))
	var w [8]byte
	for _, v := range [...]uint64{uint64(clip.Format), uint64(clip.Channels), uint64(clip.Rate), clip.Mask} {
		binary.LittleEndian.PutUint64(w[:], v)
		h.Write(w[:])
	}
	h.Write(clip.PCM)
	var k RowsKey
	h.Sum(k[:0])
	return Span{Input: &Input{Of: at, Src: &clip, Rows: rows}, Key: &k}, nil
}

// StatedReadout is the readout's class among a run's classes, for a run that
// states one: the rows its chain leaves, read as its entry reads its input.
const StatedReadout = 1

// buildStatedGraphs lowers a run whose classes are one -- its entry over the
// rows the statement gives it, its chain of blocks off blocks into the runs'
// block space, and the readout where it states one -- each graph verified
// against the tensors it binds.
//
// Nothing here is told what kind of input the run reads. What varies between
// one run and another is STATED and read as a fact: an entry that reads a
// buffer of samples says how many it reads at most and how far a frame
// advances (Hop), so it is built once per sample format over that buffer; an
// entry that reads the rows it is given takes none and is built once. A run
// stating a readout gets its class; a run stating none has one class.
func (m *Model) buildStatedGraphs(f *fed) (*InputGraphs, error) {
	dense := m.DenseFacts()
	// The rows the entry writes: one per frame of the most input it reads
	// where the statement advances by frames, otherwise the rows its first
	// block runs over.
	rows := 0
	switch {
	case f.in.Hop != 0:
		rows = f.in.MostSamples/f.in.Hop + 1
	case len(f.chain) > 0:
		rows = int(f.chain[0].Rows)
	default:
		return nil, fmt.Errorf("model: the input entering block %d states neither a frame's hop nor blocks of their own rows: convert the model again", f.first)
	}
	tg := &InputGraphs{Classes: []inputClass{{Entry: map[uint8]*graph.Graph{}, Rows: rows}}, Rows: rows}
	// The entry the family STATES; the opcode program it was held to at
	// conversion is not read here.
	var first *graph.Graph
	srcs := m.entrySources(f)
	for _, key := range slices.Sorted(maps.Keys(srcs)) {
		b := srcs[key].b
		out, err := runStored(b, f.entry, srcs[key].vals, rows)
		if err != nil {
			return nil, fmt.Errorf("model: the %s program: %w", f.name, err)
		}
		b.Out(out)
		if err := graph.Verify(b.G, dense); err != nil {
			return nil, fmt.Errorf("model: the %s program: %w", f.name, err)
		}
		tg.Classes[0].Entry[key] = b.G
		if first == nil {
			first = b.G
		}
	}
	if err := m.chainGraphs(tg, f, first, dense); err != nil {
		return nil, fmt.Errorf("model: the input entering block %d: %w", f.first, err)
	}
	if f.readout == "" {
		return tg, nil
	}
	rb := graph.NewBlock(-1)
	ro, err := runStored(rb, f.readout, nil, f.readoutAt.ReadoutRows)
	if err != nil {
		return nil, fmt.Errorf("model: the readout: %w", err)
	}
	rb.Out(ro)
	if err := graph.Verify(rb.G, dense); err != nil {
		return nil, fmt.Errorf("model: the readout: %w", err)
	}
	tg.Classes = append(tg.Classes, inputClass{Entry: map[uint8]*graph.Graph{0: rb.G}, Rows: f.readoutAt.ReadoutRows})
	return tg, nil
}

// entrySource is one block the entry is built into, with the values the entry
// reads in it.
type entrySource struct {
	b    *graph.Builder
	vals []graph.ValueID
}

// entrySources is the entry's classes by the key a caller reaches them by: an
// entry reading a buffer it decodes itself gets one per format the buffer may
// be in, made by the op that decodes it; one reading the rows it is handed
// gets a single source of no values.
func (m *Model) entrySources(f *fed) map[uint8]entrySource {
	out := map[uint8]entrySource{}
	if f.in.MostSamples == 0 {
		out[0] = entrySource{b: graph.NewBlock(-1)}
		return out
	}
	for sf := graph.SoundU8; sf < graph.SoundFormats; sf++ {
		b := graph.NewBlock(-1)
		snd := b.Emit(graph.OpSound, nil, []graph.Result{{Name: "sound", Width: f.in.MostSamples, Rows: 1}}, nil,
			graph.Attrs{Sound: sf, Taps: composer.SoundTapsMax}, nil, nil)[0]
		out[sf] = entrySource{b: b, vals: []graph.ValueID{snd}}
	}
	return out
}

// buildPictureGraphs lowers an input whose input op says how a picture
// becomes its rows, verifying each graph against the tensors it binds. It is
// reached from that statement alone (graph.Attrs.Geometry), never from what
// the input is said to read.
func (m *Model) buildPictureGraphs(f *fed) (*InputGraphs, error) {
	npix, embd := f.n, int(f.geom.NEmbd)
	dense := m.DenseFacts()
	geom := f.in.Geometry
	// What a picture's rows are is STATED (jlm.RowShape), not read off the
	// ops here: a container written before it was stated carries none, and
	// the answer to that is to convert the model again rather than to scan
	// the opcodes for a second derivation of the same numbers.
	sh := f.rowsAt.Shape
	if sh == nil || f.rowsAt.Prompt == nil {
		return nil, fmt.Errorf("model: the program writing a picture's rows states no shape for them: " +
			"convert the model again")
	}
	P := int(sh.Patch)
	tg := &InputGraphs{Lead: int(sh.Lead), Tail: int(sh.Tail), GridDiv: int(f.rowsAt.Prompt.GridDiv),
		Merge: int(sh.Merge), Window: int(sh.Window),
		Side: f.in.Side, Patch: P, Geometry: geom}
	bounds := geom.Bounds
	sides := []int{0}
	if bounds.Unit > 0 {
		sides = classSides(bounds)
	}
	entry, err := graph.DecodeUnverified([]byte(f.entry), -1)
	if err != nil {
		return nil, fmt.Errorf("model: the stated entry: %w", err)
	}
	for _, sd := range sides {
		grid := tg.Side * tg.Side
		if sd > 0 {
			grid = min((sd/P)*(sd/P), int(bounds.MaxPatches))
		}
		cl := inputClass{Entry: map[uint8]*graph.Graph{}, Rows: grid + tg.Lead + tg.Tail}
		for px := graph.PixRGBA8; px < graph.PixFormats; px++ {
			g, band, err := runEntry(entry, f.in.Steps, P, px, grid, tg.Lead+tg.Tail, sd, int(bounds.MaxPix), dense)
			if err != nil {
				return nil, fmt.Errorf("model: the stated entry: %w", err)
			}
			cl.Pic, cl.Entry[px] = g.Ops[0].Attr, g
			cl.Pic.PicPass = graph.PicWhole
			if band != nil {
				if cl.Band == nil {
					cl.Band, cl.BandRuns = map[uint8]*graph.Graph{}, map[uint8][]uint8{}
				}
				cl.Band[BandKey(0, px)], cl.BandRuns[px] = band, []uint8{BandKey(0, px)}
				if err := columnBands(cl.Band, BandKey(0, px), dense); err != nil {
					return nil, fmt.Errorf("model: the stated entry columns: %w", err)
				}
			}
		}
		tg.Classes = append(tg.Classes, cl)
		tg.Rows = max(tg.Rows, cl.Rows)
	}
	// The stages' classes, the picture's and a video frame's, are one set:
	// each the input's resize up to its pixels, smallest first.
	var most []int
	stated := [][]jlm.PictureStage{geom.Stages}
	if v := f.in.Video; v != nil && v.Frames != nil {
		stated = append(stated, v.Frames.Stages)
	}
	for _, stages := range stated {
		for _, sg := range stages {
			if !slices.Contains(most, int(sg.MaxPix)) {
				most = append(most, int(sg.MaxPix))
			}
		}
	}
	slices.Sort(most)
	for _, n := range most {
		cl, err := stageClass(f.in.Steps, n, dense)
		if err != nil {
			return nil, fmt.Errorf("model: the stated picture stage of %d pixels: %w", n, err)
		}
		tg.Stages = append(tg.Stages, cl)
	}
	if w, h, ok := vipsResize(f.in.Steps); ok {
		cl, err := vipsClass(w, h, dense)
		if err != nil {
			return nil, fmt.Errorf("model: the stated libvips passes: %w", err)
		}
		tg.Vips = &cl
	}
	// What of a video its pictures cannot read the container refuses
	// (jlm.PicturesValid).
	tg.Video = f.in.Video
	if v := f.in.Video; v != nil && !v.AsPictures() {
		// A pair's classes are its frames' own: the squares their resize
		// reaches, which may be past the picture's, and the rows they hold.
		fb := v.Frames.Bounds
		var frames *graph.Graph
		if f.frames != "" {
			g, err := graph.DecodeUnverified([]byte(f.frames), -1)
			if err != nil {
				return nil, fmt.Errorf("model: the stated video entry: %w", err)
			}
			frames = g
		}
		for _, sd := range classSides(fb) {
			cl := inputClass{Entry: map[uint8]*graph.Graph{}, Rows: min((sd/P)*(sd/P), int(fb.MaxPatches)) + tg.Lead + tg.Tail}
			tg.Rows = max(tg.Rows, cl.Rows)
			for px0 := graph.PixRGBA8; px0 < graph.PixFormats; px0++ {
				for px1 := graph.PixRGBA8; px1 < graph.PixFormats; px1++ {
					g, err := videoEntry(v, P, frames, px0, px1, cl.Rows-tg.Lead-tg.Tail, tg.Lead+tg.Tail, sd, dense)
					if err != nil {
						return nil, fmt.Errorf("model: the stated video entry: %w", err)
					}
					cl.Pic, cl.Entry[PairKey(px0, px1)] = g.Ops[0].Attr, g
					cl.Pic.PicPass = graph.PicWhole
				}
			}
			if cl.Pic.Chain == graph.ChainPIL {
				// Each frame's bands into its own accumulator, the first
				// frame's then the second's.
				cl.Band, cl.BandRuns = map[uint8]*graph.Graph{}, map[uint8][]uint8{}
				for px := graph.PixRGBA8; px < graph.PixFormats; px++ {
					for frame := range 2 {
						a := cl.Pic
						a.Pixels, a.PicFrame, a.PicPass = px, frame == 1, graph.PicBand
						b := graph.NewBlock(-1)
						b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "frame.band", Width: 3}}, nil, a, nil, nil)[0])
						if err := graph.Verify(b.G, dense); err != nil {
							return nil, fmt.Errorf("model: the stated video band: %w", err)
						}
						cl.Band[BandKey(frame, px)] = b.G
						if err := columnBands(cl.Band, BandKey(frame, px), dense); err != nil {
							return nil, fmt.Errorf("model: the stated video columns: %w", err)
						}
					}
				}
				for px0 := graph.PixRGBA8; px0 < graph.PixFormats; px0++ {
					for px1 := graph.PixRGBA8; px1 < graph.PixFormats; px1++ {
						cl.BandRuns[PairKey(px0, px1)] = []uint8{BandKey(0, px0), BandKey(1, px1)}
					}
				}
			}
			tg.Videos = append(tg.Videos, cl)
		}
	}
	if len(f.rope.Runs) > 0 {
		tg.Table, tg.Planes = inputRotaryTable(f)
	}
	if len(f.chain) > 0 {
		if err := m.chainGraphs(tg, f, tg.Classes[0].Entry[graph.PixRGBA8], dense); err != nil {
			return nil, err
		}
	} else {
		// A picture's blocks are READ, one graph per block its rows run
		// through, each decoded at its place in the one block space with its
		// own facts.
		for i := range npix {
			g, err := m.storedBlock(f.first + i)
			if err != nil {
				return nil, fmt.Errorf("model: block %d: %w", f.first+i, err)
			}
			tg.Blocks = append(tg.Blocks, g)
		}
		h, out, err := runHead(embd, tg.Rows, dense, f.rows, tg.Rows-tg.Lead-tg.Tail)
		if err != nil {
			return nil, fmt.Errorf("model: the stated head: %w", err)
		}
		tg.Head, tg.Out = h, out
	}
	if len(f.chain) == 0 && statesGrid(tg.Head) {
		for _, cl := range append(tg.Classes[:len(tg.Classes):len(tg.Classes)], tg.Videos...) {
			h, _, err := runHead(embd, cl.Rows, dense, f.rows, cl.Rows-tg.Lead-tg.Tail)
			if err != nil {
				return nil, fmt.Errorf("model: the rows program at %d rows: %w", cl.Rows, err)
			}
			tg.ClassHeads = append(tg.ClassHeads, h)
		}
	}
	tg.Marks = int(sh.Marks)
	tg.Line, tg.Frame, tg.Trim, tg.Ends = int(sh.Line), int(sh.Frame), int(sh.Trim), int(sh.Ends)
	// A head whose rows attend writes a count of its own, fixed whatever the
	// grid is: its capacity less the markers around it.
	if sh.RowsAttend {
		tg.Fixed = tg.Out - tg.Marks
	}
	D := tg.Head.Values[tg.Head.Out[0]].Width
	for j, enc := range f.taps {
		b := f.tapFrom[j]
		g, n, err := runTap(embd, tg.Rows, m.tapFacts(int32(b)), enc, tg.Rows-tg.Lead-tg.Tail)
		if err != nil {
			return nil, fmt.Errorf("model: tap %d: %w", j, err)
		}
		if w := g.Values[g.Out[0]].Width; n != tg.Out || w != D {
			return nil, fmt.Errorf("model: tap %d writes %d rows of %d, the rows program %d of %d", j, n, w, tg.Out, D)
		}
		tg.Taps, tg.TapBlocks, tg.TapInto = append(tg.Taps, g), append(tg.TapBlocks, b-f.first), append(tg.TapInto, f.tapInto[j])
	}
	return tg, nil
}

// StageWidth is the words a row of a stage's bytes holds: the live picture
// lies dense over them (graph.Attrs.PicBytes).
const StageWidth = 4096

// stageClass is a whole-picture resize's entry (jlm.PictureStage) for each
// sample format: the record's resize filter at any size of at most maxPix
// pixels, its bytes (graph.Attrs.PicBytes) a word a pixel over rows of
// StageWidth words, Pillow's band passes first.
func stageClass(steps []jlm.PreStep, maxPix int, f graph.Facts) (inputClass, error) {
	var a graph.Attrs
	for _, s := range steps {
		switch s.Kind {
		case jlm.PreResize:
			if err := resizeChain(&a, jlm.Filter(s.Ints[2])); err != nil {
				return inputClass{}, err
			}
			a.PicTorch = jlm.Precision(s.Ints[3]) == jlm.PrecTorch
		case jlm.PreResizeLive:
			if err := resizeChain(&a, jlm.Filter(s.Ints[0])); err != nil {
				return inputClass{}, err
			}
			a.PicTorch = jlm.Precision(s.Ints[1]) == jlm.PrecTorch
		}
	}
	if a.Chain != graph.ChainPIL {
		return inputClass{}, fmt.Errorf("a stage resized by chain %d: a stage's bytes are a Pillow resize's", a.Chain)
	}
	a.Std, a.PicLive, a.PicBytes = [3]float64{1, 1, 1}, true, true
	a.PicW, a.PicH, a.PicArea = composer.PictureMaxSide, composer.PictureMaxSide, maxPix
	a.Taps = composer.LiveTaps(a.Filter, int(math.Sqrt(float64(maxPix))))
	cl := inputClass{Entry: map[uint8]*graph.Graph{}, Band: map[uint8]*graph.Graph{}, BandRuns: map[uint8][]uint8{},
		Rows: (maxPix + StageWidth - 1) / StageWidth}
	for px := graph.PixRGBA8; px < graph.PixFormats; px++ {
		a.Pixels = px
		ba := a
		ba.PicPass, ba.PicBytes = graph.PicBand, false
		bb := graph.NewBlock(-1)
		bb.Out(bb.Emit(graph.OpPicture, nil, []graph.Result{{Name: "stage.band", Width: 3}}, nil, ba, nil, nil)[0])
		if err := graph.Verify(bb.G, f); err != nil {
			return inputClass{}, err
		}
		ea := a
		ea.PicPass = graph.PicFinish
		b := graph.NewBlock(-1)
		b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "stage", Width: StageWidth, Elem: graph.ElemU32}}, nil, ea, nil, nil)[0])
		if err := graph.Verify(b.G, f); err != nil {
			return inputClass{}, err
		}
		key := BandKey(0, px)
		cl.Entry[px], cl.Band[key], cl.BandRuns[px] = b.G, bb.G, []uint8{key}
		if err := columnBands(cl.Band, key, f); err != nil {
			return inputClass{}, err
		}
	}
	cl.Pic = a
	cl.Pic.PicPass = graph.PicWhole
	return cl, nil
}

// VipsStrip is the most columns a pass of libvips' resize writes at once
// (InputGraphs.Vips): a wider pass runs in strips of its columns, each to
// its whole height, laid side by side.
const VipsStrip = 1024

// vipsResize is the size the input's resize step takes a picture to by
// libvips' resize, if it does.
func vipsResize(steps []jlm.PreStep) (w, h int, ok bool) {
	for _, s := range steps {
		if s.Kind == jlm.PreResize && jlm.Filter(s.Ints[2]) == jlm.FilterVipsLanczos3 {
			return int(s.Ints[0]), int(s.Ints[1]), true
		}
	}
	return 0, 0, false
}

// vipsClass is the entry of libvips' passes to a w x h square, for each
// sample format: a raw Pillow-form resize (graph.Attrs.PicRaw) writing its
// bytes, in band passes and a finish, live up to VipsStrip columns or the
// square's width and to the tallest a pass writes -- a box's or reduce's
// under four times the square's side and one, the affine's the square's --
// its taps the reduce's or the widest box a side of PictureMaxSide takes.
func vipsClass(w, h int, f graph.Facts) (inputClass, error) {
	var a graph.Attrs
	if err := resizeChain(&a, jlm.FilterPILLanczos); err != nil {
		return inputClass{}, err
	}
	a.Std, a.PicLive, a.PicBytes, a.PicRaw = [3]float64{1, 1, 1}, true, true, true
	a.PicW, a.PicH = max(VipsStrip, w), 4*h+1
	a.PicArea = a.PicW * a.PicH
	a.Taps = max(composer.VipsReduceTaps, composer.PictureMaxSide/(2*min(w, h))+1)
	cl := inputClass{Entry: map[uint8]*graph.Graph{}, Band: map[uint8]*graph.Graph{}, BandRuns: map[uint8][]uint8{},
		Rows: (a.PicArea + StageWidth - 1) / StageWidth}
	for px := graph.PixRGBA8; px < graph.PixFormats; px++ {
		a.Pixels = px
		ba := a
		ba.PicPass, ba.PicBytes = graph.PicBand, false
		bb := graph.NewBlock(-1)
		bb.Out(bb.Emit(graph.OpPicture, nil, []graph.Result{{Name: "vips.band", Width: 3}}, nil, ba, nil, nil)[0])
		if err := graph.Verify(bb.G, f); err != nil {
			return inputClass{}, err
		}
		ea := a
		ea.PicPass = graph.PicFinish
		b := graph.NewBlock(-1)
		b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "vips", Width: StageWidth, Elem: graph.ElemU32}}, nil, ea, nil, nil)[0])
		if err := graph.Verify(b.G, f); err != nil {
			return inputClass{}, err
		}
		key := BandKey(0, px)
		cl.Entry[px], cl.Band[key], cl.BandRuns[px] = b.G, bb.G, []uint8{key}
	}
	cl.Pic = a
	cl.Pic.PicPass = graph.PicWhole
	return cl, nil
}

// runEntry is the entry for pictures of sample format px: the record's
// preprocessing as one op (graph.OpPicture), then its entry program over
// the grid's patch rows and extra rows beside them (a class row's, before
// or after); for a picture of a size of its own, at most side pixels a side.
func runEntry(entry *graph.Graph, steps []jlm.PreStep, P int, px uint8, grid, extra, side, maxPix int, f graph.Facts) (*graph.Graph, *graph.Graph, error) {
	a := graph.Attrs{Pixels: px, Std: [3]float64{1, 1, 1}}
	for _, s := range steps {
		switch s.Kind {
		case jlm.PreResize:
			a.PicW, a.PicH = int(s.Ints[0]), int(s.Ints[1])
			f := jlm.Filter(s.Ints[2])
			if f == jlm.FilterVipsLanczos3 {
				// libvips' passes bring the picture to the square's size
				// (InputGraphs.Vips), and the square's resize holds it there.
				f = jlm.FilterPILLanczos
			}
			if err := resizeChain(&a, f); err != nil {
				return nil, nil, err
			}
			a.PicTorch = jlm.Precision(s.Ints[3]) == jlm.PrecTorch
		case jlm.PreResizeLive:
			a.PicW, a.PicH, a.PicLive = side, side, true
			if err := resizeChain(&a, jlm.Filter(s.Ints[0])); err != nil {
				return nil, nil, err
			}
			a.PicTorch = jlm.Precision(s.Ints[1]) == jlm.PrecTorch
		case jlm.PreCanvas:
			a.PicCanvas = true
			a.PicFill = [3]uint8{uint8(s.Ints[0]), uint8(s.Ints[1]), uint8(s.Ints[2])}
			if s.Ints[3] > 0 {
				a.PicW, a.PicH = int(s.Ints[3]), int(s.Ints[4])
			}
		case jlm.PreNormalize, jlm.PreNormalizeBF16:
			for c := range 3 {
				a.Mean[c], a.Std[c] = float64(s.Floats[c]), float64(s.Floats[3+c])
			}
			a.PicBF16 = s.Kind == jlm.PreNormalizeBF16
		}
	}
	if a.PicLive && side > 0 {
		// A picture of a size of its own holds its class's area, its sides
		// any a picture reaches.
		a.PicW, a.PicH, a.PicArea = composer.PictureMaxSide, composer.PictureMaxSide, side*side
	}
	switch {
	case a.Chain == graph.ChainPIL && a.PicLive:
		// A picture's own size is its source's but for the rounding to the
		// factor and the area's bound: a side under twice smaller than the
		// source's times sqrt(area / maxPix), the source at most PicSide a
		// side (pictureFit.smartSize).
		root := int(math.Sqrt(float64(maxPix)))
		a.Taps = composer.LiveTaps(a.Filter, root)
	case a.Chain == graph.ChainPIL:
		// A crop's taps are a window of the resize's, whose scale is at most
		// the crop's own.
		a.Taps = max(composer.PILTapCount(a.Filter, composer.PictureMaxSide, a.PicW), composer.PILTapCount(a.Filter, composer.PictureMaxSide, a.PicH))
	}
	// A Pillow resize runs in bands of PicSide source rows (its band graph)
	// and the entry finishes their sums.
	var band *graph.Graph
	if a.Chain == graph.ChainPIL {
		ba := a
		ba.PicPass = graph.PicBand
		bb := graph.NewBlock(-1)
		bb.Out(bb.Emit(graph.OpPicture, nil, []graph.Result{{Name: "pixels.band", Width: 3}}, nil, ba, nil, nil)[0])
		if err := graph.Verify(bb.G, f); err != nil {
			return nil, nil, err
		}
		band, a.PicPass = bb.G, graph.PicFinish
	}
	b := graph.NewBlock(-1)
	pix := b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "pixels", Width: 3 * P * P}}, nil, a, nil, nil)[0]
	if a.PicLive && grid*P*P > a.Area() || !a.PicLive && a.PicW*a.PicH != grid*P*P {
		return nil, nil, fmt.Errorf("a %dx%d picture is not %d patches of %d", a.PicW, a.PicH, grid, P)
	}
	// The entry's ops come from the container where it carries them, run after
	// the picture op: that op's attributes are the class's and the pixel
	// format's -- its canvas, its resize's taps, its bytes -- and nothing a
	// statement says, which is why the stored graph begins at the picture's
	// ROWS and the reader builds what makes them.
	out, err := runDecoded(b, entry, []graph.ValueID{pix}, grid)
	if err != nil {
		return nil, nil, err
	}
	b.Out(out)
	return b.G, band, graph.Verify(b.G, f)
}

// inputRotaryTable is f's blocks' rotary as their table turns it: the
// table graph over each row's cell of the grid (graph.RopeTable.Grid), and
// its planes -- every pair's frequency, then its axis, 0 a cell's row and 1
// its column.
func inputRotaryTable(f *fed) (*graph.Graph, []float32) {
	rp := f.rope
	r := nn.Rope{NRot: int(rp.Dim), Base: float64(rp.Base), Neox: rp.Neox}
	var axes []float32
	for _, run := range rp.Runs {
		r.Runs = append(r.Runs, nn.RopeRun{Pairs: int(run.Pairs), Axis: int(run.Axis), Freq: int(run.Freq)})
		for range run.Pairs {
			axes = append(axes, float32(run.Axis))
		}
	}
	return composer.TableGraph(inputRotary(f), 0), append(r.TabPlanes(len(axes)), axes...)
}

// square is one square of a picture as the input encodes it: the class its
// entry is formed for, the size the picture is resized to and the window of
// it the square is -- its corner and its size -- and its patch grid.
type Square struct {
	Class                  int
	Ow, Oh, X0, Y0, Pw, Ph int
	Gw, Gh                 int
	// Mark and Trail are the first rows of the square's marker runs in the
	// head's table plus one, before its rows and after them, 0 for none, and
	// MarkN and TrailN their lengths (composer.RequestMark and
	// RequestTrail).
	Mark, Trail, MarkN, TrailN int
	// Cw x Ch is the canvas the resized picture is laid on and (Cx, Cy) its
	// corner on it (graph.Attrs.PicCanvas): the resize itself at (0, 0)
	// where the input lays it on none.
	Cw, Ch, Cx, Cy int
}

// squareOut is the rows the head writes for square sq: its patches over
// the head's ratio of rows out to patch rows in.
func (tg *InputGraphs) SquareOut(sq Square) int {
	if tg.Frame > 0 {
		m := tg.Frame
		return (sq.Gh/m)*(sq.Gw/m+tg.Line) - tg.Trim + 2*tg.Ends
	}
	grid := tg.Rows - tg.Lead - tg.Tail
	if tg.Fixed > 0 {
		n := tg.Fixed
		if sq.Mark > 0 {
			n += sq.MarkN
		}
		if sq.Trail > 0 {
			n += sq.TrailN
		}
		return n
	}
	if tg.Marks > 0 {
		// The head's rows less its marker rows over the patches, and the
		// markers the square names.
		n := sq.Gw * sq.Gh * (tg.Out - tg.Marks) / grid
		if sq.Mark > 0 {
			n += sq.MarkN
		}
		if sq.Trail > 0 {
			n += sq.TrailN
		}
		return n
	}
	return sq.Gw * sq.Gh * tg.Out / grid
}

// resizeChain sets a's resample to filter f's.
func resizeChain(a *graph.Attrs, f jlm.Filter) error {
	switch f {
	case jlm.FilterTwoTap:
		a.Chain, a.Filter = graph.ChainHalfPixel, graph.FilterLinear
	case jlm.FilterPILBilinear:
		a.Chain, a.Filter, a.PicSide = graph.ChainPIL, graph.FilterBilinear, composer.PictureSide
	case jlm.FilterPILBicubic:
		a.Chain, a.Filter, a.PicSide = graph.ChainPIL, graph.FilterCubic, composer.PictureSide
	case jlm.FilterPILLanczos:
		a.Chain, a.Filter, a.PicSide = graph.ChainPIL, graph.FilterLanczos, composer.PictureSide
	case jlm.FilterVipsLanczos3:
		return fmt.Errorf("libvips' resize takes a picture to a square's stated size (InputGraphs.Vips), not to a size of its own, a stage's or a frame's")
	default:
		return fmt.Errorf("a resize by filter %d, which no picture op runs", f)
	}
	return nil
}

// Square is square i of a w x h picture and how many the picture has, as
// the input's geometry states them (PictureSquares).
func (tg *InputGraphs) Square(w, h, i int) (Square, int, error) {
	var ps PictureSquares
	n, err := ps.Of(tg, w, h)
	if err != nil {
		return Square{}, 0, err
	}
	sq, err := ps.At(i)
	return sq, n, err
}

// LastSquare is a w x h picture's last square: a tiled input's thumbnail,
// or its one square.
func (tg *InputGraphs) LastSquare(w, h int) (Square, error) {
	var ps PictureSquares
	if _, err := ps.Of(tg, w, h); err != nil {
		return Square{}, err
	}
	return ps.Last()
}

// FrameSquare is the square a video's w x h frame read as a picture is
// (jlm.Video.AsPictures): its last square, under the frames' own geometry
// where the video states one.
func (tg *InputGraphs) FrameSquare(w, h int) (Square, error) {
	var ps PictureSquares
	if _, err := ps.FrameOf(tg, w, h); err != nil {
		return Square{}, err
	}
	return ps.Last()
}

// PicRows is the rows a w x h picture becomes: its squares' every row.
func (tg *InputGraphs) PicRows(w, h int) (int, error) {
	var ps PictureSquares
	if _, err := ps.Of(tg, w, h); err != nil {
		return 0, err
	}
	return ps.Rows()
}

// classSides is the sides of the squares whose areas a picture of its own
// size is encoded in (graph.Attrs.PicArea), smallest first: 16 units,
// doubling, and last composer.PictureSide rounded up a unit, or the side of
// the area the resize reaches where that is more.
func classSides(b jlm.PictureBounds) []int {
	u := int(b.Unit)
	most := (composer.PictureSide/u + 1) * u
	if r := int(math.Ceil(math.Sqrt(float64(b.MaxPix)))); r > most {
		most = (r + u - 1) / u * u
	}
	var out []int
	for s := 16 * u; s < most; s *= 2 {
		out = append(out, s)
	}
	return append(out, most)
}

// runHead is the head the family STATES over the last block's rows, bound
// to a class of patches patches, and the rows it writes.
func runHead(embd, rows int, f graph.Facts, stored string, patches int) (*graph.Graph, int, error) {
	if stored == "" {
		return nil, 0, fmt.Errorf("the container stores no graph for the stated head: convert it again")
	}
	b := graph.NewBlock(-1)
	x := b.In("rows", embd)
	out, err := runStored(b, stored, []graph.ValueID{x}, patches)
	if err != nil {
		return nil, 0, err
	}
	b.Out(out)
	return b.G, rowsOrLive(b.G, out, rows), graph.Verify(b.G, f)
}

// runTap is one tap as the family STATES it, over the rows its block
// leaves and bound to a class of patches patches, and the rows it writes.
func runTap(embd, rows int, f graph.Facts, stored string, patches int) (*graph.Graph, int, error) {
	if stored == "" {
		return nil, 0, fmt.Errorf("the container stores no graph for it: convert the model again")
	}
	b := graph.NewBlock(-1)
	x := b.In("rows", embd)
	out, err := runStored(b, stored, []graph.ValueID{x}, patches)
	if err != nil {
		return nil, 0, err
	}
	b.Out(out)
	return b.G, rowsOrLive(b.G, out, rows), graph.Verify(b.G, f)
}

// statesGrid says a value of g has rows of its own.
func statesGrid(g *graph.Graph) bool {
	for _, v := range g.Values {
		if v.Rows > 0 {
			return true
		}
	}
	return false
}

// rowsOrLive is the rows v writes: its own where it states a capacity, else
// the call's live count.
func rowsOrLive(g *graph.Graph, v graph.ValueID, rows int) int {
	if n := g.Values[v].Rows; n > 0 {
		return n
	}
	return rows
}

// pictureLayout is how a decoded picture's samples sit in the step's picture
// table: their format, the picture's size and its rows' stride in bytes, and
// for a second and third plane (YCbCr's chroma, a palette) their stride, byte
// offsets and the chroma subsampling (composer.RequestPicSub); wide says a
// sample is two bytes, and ink is the format's own reading: RGBA's fourth
// byte CMYK's key, gray's samples alphas.
type PictureLayout struct {
	Px                              uint8
	W, H, stride                    int
	cstride, p2, p3, sub, wide, ink int
}

// RGBA8Layout is a w x h picture of RGBA8 words, a row w words: a picture
// stage's bytes (graph.Attrs.PicBytes) as the next resize reads them.
func RGBA8Layout(w, h int) PictureLayout {
	return PictureLayout{Px: graph.PixRGBA8, W: w, H: h, stride: 4 * w}
}

// request writes the layout's words into the step's request.
func (l PictureLayout) Request(req []uint32) {
	req[composer.RequestPicW], req[composer.RequestPicH], req[composer.RequestPicStride] = uint32(l.W), uint32(l.H), uint32(l.stride)
	req[composer.RequestPicCStride], req[composer.RequestPicP2], req[composer.RequestPicP3] = uint32(l.cstride), uint32(l.p2), uint32(l.p3)
	req[composer.RequestPicSub], req[composer.RequestPicWide] = uint32(l.sub), uint32(l.wide)
	req[composer.RequestPicInk] = uint32(l.ink)
}

// RequestFrame writes the layout's words as a video pair's second frame's.
func (l PictureLayout) RequestFrame(req []uint32) {
	req[composer.RequestFrameStride], req[composer.RequestFrameCStride] = uint32(l.stride), uint32(l.cstride)
	req[composer.RequestFrameP2], req[composer.RequestFrameP3], req[composer.RequestFrameSub] = uint32(l.p2), uint32(l.p3), uint32(l.sub)
	req[composer.RequestFrameWide], req[composer.RequestFrameInk] = uint32(l.wide), uint32(l.ink)
}

// picturePlanes is a decoded picture's layout and the planes the step's
// picture table holds for it, each from a word boundary after the last: its
// samples' bytes as the decoder left them, and a palette's entries -- four
// bytes each, the colour's straight red, green and blue and its alpha --
// written into ent.
func picturePlanes(img image.Image, ent *[4 * 256]byte) (PictureLayout, [3][]byte, error) {
	b := img.Bounds()
	l := PictureLayout{W: b.Dx(), H: b.Dy()}
	var planes [3][]byte
	if l.W <= 0 || l.H <= 0 {
		return l, planes, fmt.Errorf("model: an empty picture")
	}
	rows := func(pix []byte, stride, bpp int) []byte { return pix[:(l.H-1)*stride+l.W*bpp] }
	switch p := img.(type) {
	case *image.NRGBA:
		l.Px, l.stride, planes[0] = graph.PixRGBA8, p.Stride, rows(p.Pix, p.Stride, 4)
	case *image.RGBA:
		l.Px, l.stride, planes[0] = graph.PixRGBAPremul, p.Stride, rows(p.Pix, p.Stride, 4)
	case *image.Gray:
		l.Px, l.stride, planes[0] = graph.PixGray8, p.Stride, rows(p.Pix, p.Stride, 1)
	case *image.NRGBA64:
		l.Px, l.stride, l.wide, planes[0] = graph.PixRGBA8, p.Stride, 1, rows(p.Pix, p.Stride, 8)
	case *image.RGBA64:
		l.Px, l.stride, l.wide, planes[0] = graph.PixRGBAPremul, p.Stride, 1, rows(p.Pix, p.Stride, 8)
	case *image.Gray16:
		l.Px, l.stride, l.wide, planes[0] = graph.PixGray8, p.Stride, 1, rows(p.Pix, p.Stride, 2)
	case *image.Alpha:
		l.Px, l.stride, l.ink, planes[0] = graph.PixGray8, p.Stride, 1, rows(p.Pix, p.Stride, 1)
	case *image.Alpha16:
		l.Px, l.stride, l.wide, l.ink, planes[0] = graph.PixGray8, p.Stride, 1, 1, rows(p.Pix, p.Stride, 2)
	case *image.CMYK:
		l.Px, l.stride, l.ink, planes[0] = graph.PixRGBA8, p.Stride, 1, rows(p.Pix, p.Stride, 4)
	case *image.YCbCr:
		return ycbcrPlanes(l, p)
	case *image.NYCbCrA:
		return ycbcrPlanes(l, &p.YCbCr)
	case *image.Paletted:
		clear(ent[:])
		for i, c := range p.Palette[:min(len(p.Palette), 256)] {
			e := ent[4*i : 4*i+4]
			if n, ok := c.(color.NRGBA); ok {
				e[0], e[1], e[2], e[3] = n.R, n.G, n.B, n.A
				continue
			}
			// color.NRGBAModel's arithmetic, without its boxed result.
			r, g, bb, a := c.RGBA()
			if a != 0 && a != 0xffff {
				r, g, bb = r*0xffff/a, g*0xffff/a, bb*0xffff/a
			}
			if a == 0 {
				r, g, bb = 0, 0, 0
			}
			e[0], e[1], e[2], e[3] = uint8(r>>8), uint8(g>>8), uint8(bb>>8), uint8(a>>8)
		}
		l.Px, l.stride = graph.PixPaletted8, p.Stride
		planes[0], planes[1] = rows(p.Pix, p.Stride, 1), ent[:]
	default:
		return l, planes, fmt.Errorf("model: a %T picture has no picture op reading its samples", img)
	}
	l.place(planes)
	return l, planes, nil
}

// ycbcrPlanes is picturePlanes for a YCbCr picture: its luma and chroma
// planes, and the chroma's shifts and phase on each axis read off the
// picture's own COffset, so a sub-picture's chroma is the decoder's.
func ycbcrPlanes(l PictureLayout, p *image.YCbCr) (PictureLayout, [3][]byte, error) {
	r := p.Rect
	ylen := p.YOffset(r.Max.X-1, r.Max.Y-1) + 1
	clen := p.COffset(r.Max.X-1, r.Max.Y-1) + 1
	planes := [3][]byte{p.Y[:ylen], p.Cb[:clen], p.Cr[:clen]}
	hs, mx, okx := chromaShift(r.Dx(), 1, func(k int) int { return p.COffset(r.Min.X+k, r.Min.Y) })
	vs, my, oky := chromaShift(r.Dy(), p.CStride, func(k int) int { return p.COffset(r.Min.X, r.Min.Y+k) })
	if !okx || !oky {
		return l, planes, fmt.Errorf("model: a %v YCbCr picture's chroma follows no shift", p.SubsampleRatio)
	}
	l.Px, l.stride, l.cstride, l.sub = graph.PixYCbCr8, p.YStride, p.CStride, hs|vs<<8|mx<<16|my<<24
	l.place(planes)
	return l, planes, nil
}

// chromaShift is the shift and phase taking an axis's first pixels, n of
// them, to their chroma samples as off places them, step bytes apart.
func chromaShift(n, step int, off func(k int) int) (shift, phase int, ok bool) {
	for s := 0; s < 3; s++ {
		for m := 0; m < 1<<s; m++ {
			ok = true
			for k := 0; k < min(n, 8) && ok; k++ {
				ok = off(k) == ((k+m)>>s)*step
			}
			if ok {
				return s, m, true
			}
		}
	}
	return 0, 0, false
}

// place sets the second and third planes' offsets, each from a word
// boundary after the last plane.
func (l *PictureLayout) place(planes [3][]byte) {
	at := len(planes[0])
	for i := 1; i < 3; i++ {
		if planes[i] == nil {
			continue
		}
		at = (at + 3) &^ 3
		if i == 1 {
			l.p2 = at
		} else {
			l.p3 = at
		}
		at += len(planes[i])
	}
}

// pictureWords is a decoded picture's samples as the step's picture table
// reads them, and their layout: one plane whose bytes are whole aligned
// words is read in place, and any other picture's planes are copied into
// pad, which grows to hold them.
func PictureWords(img image.Image, pad *[]uint32, ent *[4 * 256]byte) ([]uint32, PictureLayout, error) {
	l, planes, err := picturePlanes(img, ent)
	if err != nil {
		return nil, l, err
	}
	p := planes[0]
	end := len(p)
	if planes[2] != nil {
		end = l.p3 + len(planes[2])
	} else if planes[1] != nil {
		end = l.p2 + len(planes[1])
	}
	n := (end + 3) / 4
	if n > composer.PictureWords {
		return nil, l, fmt.Errorf("model: a picture of %d bytes is past the %d its samples' U32 offsets reach", end, 4*composer.PictureWords)
	}
	if planes[1] == nil && len(p)%4 == 0 && uintptr(unsafe.Pointer(&p[0]))%4 == 0 {
		return unsafe.Slice((*uint32)(unsafe.Pointer(&p[0])), len(p)/4), l, nil
	}
	if cap(*pad) < n {
		*pad = make([]uint32, n)
	}
	words := (*pad)[:n]
	b := unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), 4*n)
	copy(b, p)
	copy(b[l.p2:], planes[1])
	copy(b[l.p3:], planes[2])
	return words, l, nil
}

// SeesPictures reports whether the model carries a picture input, so a prompt may hold
// a picture.
func (m *Model) SeesPictures() bool { return m.Accepts(jlm.FrontInputPixels) }

// PictureSpan is the span a picture stands in a prompt as, for ChatSpans or
// PrefillMixed: the picture, which the prefill encodes through its input,
// the rows it takes, and the key naming them (pictureKey).
func (m *Model) PictureSpan(img image.Image) (Span, error) {
	in := m.InputOf(jlm.FrontInputPixels)
	if in < 0 {
		return Span{}, fmt.Errorf("model: the model does not accept images")
	}
	tg := m.Inputs[in]
	k, err := pictureKey(img)
	if err != nil {
		return Span{}, err
	}
	b := img.Bounds()
	rows, err := tg.PicRows(b.Dx(), b.Dy())
	if err != nil {
		return Span{}, err
	}
	grid, err := tg.SpanGrid(b.Dx(), b.Dy())
	if err != nil {
		return Span{}, err
	}
	return Span{Input: &Input{Of: in, Src: &PictureInput{Img: img}, Rows: rows}, Grid: grid, Key: k}, nil
}

// SpanGrid is the grid a w x h picture's rows are for the language model's
// rotary (jlm.PromptSpan.GridDiv): its one square's patch grid with each side
// divided; none where the rows advance as text.
func (tg *InputGraphs) SpanGrid(w, h int) (ImageGrid, error) {
	if tg.GridDiv == 0 {
		return ImageGrid{}, nil
	}
	sq, _, err := tg.Square(w, h, 0)
	if err != nil {
		return ImageGrid{}, err
	}
	return ImageGrid{T: 1, H: sq.Gh / tg.GridDiv, W: sq.Gw / tg.GridDiv, Line: tg.Line, Ends: tg.Ends}, nil
}

// pictureKey names a picture by everything the input reads of it: its
// layout and its planes as the step's picture table holds them.
func pictureKey(img image.Image) (*RowsKey, error) {
	var ent [4 * 256]byte
	l, planes, err := picturePlanes(img, &ent)
	if err != nil {
		return nil, err
	}
	hs := sha256.New()
	var hdr [37]byte
	hdr[0] = l.Px
	for i, v := range [9]int{l.W, l.H, l.stride, l.cstride, l.p2, l.p3, l.sub, l.wide, l.ink} {
		binary.LittleEndian.PutUint32(hdr[1+4*i:], uint32(v))
	}
	hs.Write(hdr[:])
	for _, p := range planes {
		hs.Write(p)
	}
	var k RowsKey
	hs.Sum(k[:0])
	return &k, nil
}

// classOf is the class a picture of side pixels is encoded in: the smallest
// whose picture holds it, else the largest.
func (tg *InputGraphs) classOf(w, h int) int {
	c := 0
	for c < len(tg.Classes)-1 && !tg.Classes[c].Pic.Holds(w, h) {
		c++
	}
	return c
}

// chainSources adds to b the values a chained block or the head reads
// beside the rows the one before it left, rows of them: block from[j]'s
// rows, of the shapes outs holds, or the chain's grouping bounds
// (jlm.ChainBounds) as an index row of the groups and one past them. The
// geometry the grouping groups is the chain's rows where its bounds are
// first read. It is the values in order and the sources as the run reads
// them.
func chainSources(b *graph.Builder, tg *InputGraphs, from []int32, outs [][2]int, rows int) ([]graph.ValueID, []int, error) {
	var ins []graph.ValueID
	var srcs []int
	for _, j := range from {
		if j == jlm.ChainBounds {
			if tg.ChainGroup < 1 {
				return nil, nil, fmt.Errorf("reads the chain's grouping bounds and the chain groups no rows")
			}
			if tg.Groups == 0 {
				tg.Fine = rows
				tg.Groups = (rows + tg.ChainGroup - 1) / tg.ChainGroup
			}
			x := b.In("bounds", tg.Groups+1)
			b.G.Values[x].Rows, b.G.Values[x].Elem = 1, graph.ElemU32
			ins, srcs = append(ins, x), append(srcs, jlm.ChainBounds)
			continue
		}
		if int(j) >= len(outs) || outs[j][0] == 0 {
			return nil, nil, fmt.Errorf("reads block %d's rows, which no block before it left", j)
		}
		x := b.In("from", outs[j][1])
		b.G.Values[x].Rows = outs[j][0]
		ins, srcs = append(ins, x), append(srcs, int(j))
	}
	return ins, srcs, nil
}

// chainGraphs lowers blocks that each run a program of their own over the
// grid the block before it left (the entry's, for the first), each bound to
// its own tensors, and the rows program over the last block's rows and each
// block's it names: it writes as many rows whatever the input.
func (m *Model) chainGraphs(tg *InputGraphs, f *fed, e *graph.Graph, dense graph.Facts) error {
	if len(f.chain) != f.n {
		return fmt.Errorf("model: %d of its %d blocks run programs of their own", len(f.chain), f.n)
	}
	ev := e.Values[e.Out[0]]
	rows, width := ev.Rows, ev.Width
	if rows == 0 {
		rows = tg.Classes[0].Rows
	}
	tg.ChainGroup = f.enter.Group
	outs := make([][2]int, len(f.chain))
	blocks := m.Container.Config().Blocks
	for i := range f.chain {
		cb := &f.chain[i]
		li := f.first + i
		if int(cb.Rows) != rows || int(cb.NEmbd) != width {
			return fmt.Errorf("model: block %d reads %d rows of %d after %d rows of %d", li, cb.Rows, cb.NEmbd, rows, width)
		}
		b := graph.NewBlock(li)
		x := b.In("x", width)
		b.G.Values[x].Rows = rows
		ins, from, err := chainSources(b, tg, f.local(cb.From), outs, rows)
		if err != nil {
			return fmt.Errorf("model: block %d: %w", li, err)
		}
		tg.ChainFrom = append(tg.ChainFrom, from)
		enc := blocks.Graph(li)
		if enc == "" {
			return fmt.Errorf("model: the container stores no graph for block %d: convert it again", li)
		}
		out, err := runStored(b, enc, append([]graph.ValueID{x}, ins...), rows)
		if err != nil {
			return fmt.Errorf("model: block %d: %w", li, err)
		}
		b.Out(out)
		if err := graph.Verify(b.G, m.BlockFacts(li)); err != nil {
			return fmt.Errorf("model: block %d: %w", li, err)
		}
		tg.Blocks = append(tg.Blocks, b.G)
		o := b.G.Values[out]
		rows, width = o.Rows, o.Width
		outs[i] = [2]int{rows, width}
	}
	b := graph.NewBlock(-1)
	ins := []graph.ValueID{b.In("x", width)}
	b.G.Values[ins[0]].Rows = rows
	more, from, err := chainSources(b, tg, f.headFrom(), outs, rows)
	if err != nil {
		return fmt.Errorf("model: the rows program: %w", err)
	}
	ins = append(ins, more...)
	tg.HeadFrom = from
	if f.rows == "" {
		return fmt.Errorf("model: the container stores no program writing its rows: convert it again")
	}
	out, err := runStored(b, f.rows, ins, rows)
	if err != nil {
		return fmt.Errorf("model: the rows program: %w", err)
	}
	b.Out(out)
	if err := graph.Verify(b.G, dense); err != nil {
		return fmt.Errorf("model: the rows program: %w", err)
	}
	hn := b.G.Values[out].Rows
	tg.Head, tg.Out, tg.Fixed, tg.Chain = b.G, hn, hn, true
	return nil
}

// storedBlock is block li's graph as the container states it, decoded at
// its place in the one block space with its own facts.
func (m *Model) storedBlock(li int) (*graph.Graph, error) {
	enc := m.Container.Config().Blocks.Graph(li)
	if enc == "" {
		return nil, fmt.Errorf("the container states no graph for block %d: convert the model again", li)
	}
	return graph.Decode([]byte(enc), li, m.BlockFacts(li))
}

// classGrid is the patch grid a picture class is bound as: the grid of whole
// merge blocks whose merged rows are the rows the class allocates, as near a
// square as its factors allow.
//
// A class is a CAPACITY and not a geometry -- a picture of the same area may be
// any shape -- so there is nothing to recover from it, and what it binds is a
// shape that counts what the class counts. The count is the merged rows the
// class holds, which is its patches over the merge's square, truncated exactly
// as the program truncates it; the grid is that count factored into two sides
// and each multiplied by the merge, so every side is a whole number of merge
// blocks and the merge's ceilings fall where the class's do.
//
// A covering SQUARE is the wrong shape: a class of 4704 patches merged by two
// holds 1176 merged rows, and the smallest square of whole merge blocks that
// covers it holds 1225. Those nine extra rows are not spare room -- the rows a
// picture occupies in a prompt are counted from this capacity.
//
// The live rows a picture actually runs are a separate, smaller number, and
// stay what they have always been: the call's (graph.Value.Rows of 0).
func classGrid(patches int, g *graph.Graph) (int, int) {
	// What the GRAPH divides its sides by, not what the entry patches by: a
	// input may patch without merging and merge in its head (Gemma 4 pools by
	// three over patches it did not pre-merge), so the divisibility a class
	// has to honour is the one its own steps state.
	merge := 1
	for i := range g.Values {
		e := g.Values[i].Extent
		for _, d := range [2]int32{e.WDiv, e.HDiv} {
			if d > 1 {
				merge = lcm(merge, int(d))
			}
		}
	}
	q := max(patches/(merge*merge), 1)
	a := int(math.Sqrt(float64(q)))
	for a > 1 && q%a != 0 {
		a--
	}
	return a * merge, q / a * merge
}

// lcm is the least common multiple of two positive counts.
func lcm(a, b int) int {
	x, y := a, b
	for y != 0 {
		x, y = y, x%y
	}
	if x == 0 {
		return a * b
	}
	return a / x * b
}

// runStored is the graph stored for an input's entry or head, bound to a
// class of patches patches, over the inputs in: the ops the program lowers
// to, read from the container rather than lowered at load.
func runStored(b *graph.Builder, stored string, in []graph.ValueID, patches int) (graph.ValueID, error) {
	g, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		return 0, err
	}
	return runDecoded(b, g, in, patches)
}

// runDecoded is runStored over a program already decoded, which it leaves
// as it was: a program read for many classes is decoded once.
func runDecoded(b *graph.Builder, stored *graph.Graph, in []graph.ValueID, patches int) (graph.ValueID, error) {
	g := stored.Stripped()
	g.Values = slices.Clone(g.Values)
	gw, gh := classGrid(patches, g)
	if err := g.Bind(gw, gh); err != nil {
		return 0, fmt.Errorf("binding a class of %d patches as %d by %d: %w", patches, gw, gh, err)
	}
	return g.Append(b, in)
}
