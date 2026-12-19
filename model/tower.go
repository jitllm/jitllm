package model

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"math"
	"slices"
	"sync"
	"unsafe"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// The vision tower as its container states it (jlm.Tower), lowered into the
// engine's graphs: an entry from the picture's samples to the first block's
// rows, the repeated block, and a head from the last block's rows to the
// language model's. Nothing here knows a family: each graph is the record's
// steps and ops, op for op, and the tensors its inventory holds.

// towerGraphs is a stated tower's graphs: an entry for each sample format a
// decoded picture arrives in, a graph a block, and the head.
type TowerGraphs struct {
	// classes is every size the entry is formed for, smallest first: a
	// fixed tower's one, or squares of growing sides for a picture resized
	// to a size of its own (jlm.PreResizeLive).
	Classes []towerClass
	Blocks  []*graph.Graph
	Head    *graph.Graph
	// Chain says the blocks are a chained tower's (jlm.Tower.Chain), each a
	// graph over a grid of its own run after the one before it; HeadFrom
	// the blocks whose rows the head reads beside the last's.
	Chain    bool
	HeadFrom []int
	// ChainFrom is the sources each chained block reads beside the rows the
	// block before it left (jlm.ChainBlock.From): an earlier block's index,
	// or jlm.ChainBounds for the chain's grouping bounds. HeadFrom is the
	// head's, read the same way.
	ChainFrom [][]int
	// ChainGroup is the fine rows one group of the chain's grouping holds,
	// Fine the rows of the geometry it groups -- the chain's rows where the
	// bounds are first read, which is the entry's for a chain that pools
	// them straight away -- and Groups the groups of Fine of them. All three
	// are 0 for a chain that groups no rows (jlm.Tower.ChainGroup); where
	// they are set the chain's blocks run over two geometries, Fine rows and
	// Groups coarse ones.
	ChainGroup, Fine, Groups int
	// taps is each tap's graph (jlm.TowerTap), tapBlocks the tower block
	// whose rows it reads.
	Taps      []*graph.Graph
	TapBlocks []int
	// rows is the most rows the entry writes and every block reads, lead the
	// class rows before the patches; side a fixed picture's patch grid's
	// width and patch a patch's side in pixels; out the rows the head writes
	// for rows rows, one a token of the picture's span.
	Rows, Lead, Side, Patch, Out int
	// gridDiv is the language model's grid over the patches'
	// (jlm.TowerSpan.GridDiv); merge the side of the merge windows the patch
	// rows are ordered in and window that of the windows of them, in merge
	// windows (towerTiles); full says block i attends the whole picture.
	GridDiv, Merge, Window int
	// Line and Ends are the rows the head adds to the merged grid's: Line
	// after each of its rows (TOpRowBreak), Ends before and after it
	// (TOpWrapRows); Frame the merge they count the grid over.
	Line, Ends, Frame int
	// Trim is the break rows the frame leaves off its last row: 1 where the
	// head breaks after each merged row but the last (TOpRowBreak's Offset).
	Trim int
	// Fixed is the rows the head writes for a square whatever its grid,
	// its marker rows aside (a resampler's queries, TOpRowsAttend); 0 for
	// a head whose rows follow the grid.
	Fixed int
	// Marks is the most marker rows the head writes around a square's rows
	// (TOpMarkRow's Span and Offset), each run where the square names one
	// (Square.Mark, Square.Trail).
	Marks int
	// Tail is the class rows after the patches (TOpTailRow).
	Tail int
	// Geometry is how a picture becomes the tower's squares
	// (jlm.PictureGeometry, PictureSquares).
	Geometry *jlm.PictureGeometry
	// Video is how the tower reads a video (jlm.Video), nil for none, and
	// Videos its entry's classes over a pair of frames, one for each
	// picture class's size.
	Video  *jlm.Video
	Videos []towerClass
	// Stages is the entries of the whole-picture resizes the geometries
	// state before their squares (jlm.PictureGeometry.Stages), smallest
	// first, each up to its pixels: the picture's bytes at a stage's size,
	// which the next stage and the squares read.
	Stages []towerClass
	// Vips is the entry of the passes of libvips' resize
	// (composer.VipsPasses) that take a picture to its square's size, which
	// the square's resize then holds, where the tower resizes by libvips'
	// (jlm.FilterVipsLanczos3); nil where it does not.
	Vips *towerClass
	// table and planes are the blocks' rotary table and its planes, nil for
	// blocks that turn nothing.
	Table  *graph.Graph
	Planes []float32
	// holders is what each chat template writes for a picture and for a
	// video, by the template's source (mediaPlaceholder).
	holders sync.Map
}

// towerClass is one size the entry is formed for: its graph for each sample
// format, its picture op's attributes and its rows.
type towerClass struct {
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
func (tg *TowerGraphs) placeholder(c *CompiledChat, src, bos, eos, mark string, video bool) (string, error) {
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

// audioBlocks is how many audio blocks follow the vision blocks in v's
// page array (jlm.Audio).
func audioBlocks(v *jlm.Vision) int {
	n := 0
	if v.Audio != nil {
		n += int(v.Audio.NLayer)
	}
	if v.Motion != nil {
		n += v.Motion.MotionBlocks()
	}
	return n
}

// bindTower makes the tower's blocks layers of the model from towerBase on,
// the page each is read from the container's vision block of that index, and
// its entry's and head's tensors towerDense: every vector read once, every
// matrix a descriptor recorded by its role (layer.mats), which an instance's
// copy binds (BindDense, BindBlock).
func (m *Model) bindTower(c *jlm.File) error {
	if m.segBase > c.TextSpace() {
		return fmt.Errorf("model: %d text blocks over a block space of %d: the tower's pages would be another block's",
			m.segBase, c.TextSpace())
	}
	// Blocks the container holds past the text model's (a decision model's
	// head blocks) keep their pages: the tower's start after them.
	m.Layers = m.Layers[:c.TextSpace()]
	m.segBase = c.TextSpace()
	v := c.Vision()
	// The tower's blocks are bound where they live: a matrix is recorded by a
	// pointer into its layer (layer.mats), which a copy would leave behind.
	n := len(m.Layers)
	if cap(m.Layers)-n < int(v.NLayer) {
		return fmt.Errorf("model: room for %d tower blocks after the text's, %d made", v.NLayer, cap(m.Layers)-n)
	}
	m.Layers = m.Layers[:n+int(v.NLayer)+audioBlocks(v)]
	ls := m.Layers[n : n+int(v.NLayer)]
	audio := m.Layers[n+int(v.NLayer):]
	// A tap's tensors sit at its block's index of the dense region, each tap
	// a layer of its own.
	var taps []jlm.TowerTap
	if v.Tower != nil {
		taps = v.Tower.Taps
	}
	m.TowerTaps = make([]Layer, len(taps))
	tapAt := map[int32]int{}
	for j, tp := range taps {
		tapAt[tp.Block] = j
	}
	for i := range c.Entries() {
		e := &c.Entries()[i]
		if e.Owner != jlm.OwnerOther {
			continue
		}
		l := &m.TowerDense
		if e.Index >= 0 {
			j, ok := tapAt[e.Index]
			if e.Block != jlm.DenseBlock || !ok || !tapBinds(taps[j], e.Role) {
				continue
			}
			l = &m.TowerTaps[j]
		}
		switch {
		case e.Block >= 0 && int(e.Block) < len(ls):
			l = &ls[e.Block]
		case e.Block >= 0 && int(e.Block) < len(ls)+len(audio):
			l = &audio[int(e.Block)-len(ls)]
		case e.Block != jlm.DenseBlock:
			return fmt.Errorf("model: the tower holds %v in block %d of %d", e.Role, e.Block, len(ls))
		}
		if e.Role.Expanded() || e.NDim < 2 || squeezed(e) {
			x, err := entryVector(c, e)
			if err != nil {
				return err
			}
			l.Vecs = append(l.Vecs, nn.RoleVector{Role: e.Role, V: x})
			continue
		}
		t, err := entryTensor(e)
		if err != nil {
			return err
		}
		dst := l.towerSlot(e.Role)
		if dst == nil {
			dst = &t
		}
		*dst = t
		l.Mats = append(l.Mats, roleTensor{e.Role, dst})
	}
	return nil
}

// tapBinds says tap tp's program binds role r.
func tapBinds(tp jlm.TowerTap, r jlm.Role) bool {
	for _, op := range tp.Prog.Ops {
		if slices.Contains(op.Bind, r) {
			return true
		}
	}
	return false
}

// towerTapFacts is the inventory of the tensors a tap of tower block b binds:
// the dense region's at index b.
func (m *Model) towerTapFacts(b int32) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range m.Container.Entries() {
		e := &m.Container.Entries()[i]
		if e.Block != jlm.DenseBlock || e.Index != b || e.Owner != jlm.OwnerOther {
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

// towerTapFormats is the container's type of every tensor tap graph g of
// tower block b binds.
func (m *Model) TowerTapFormats(b int32, g *graph.Graph) map[jlm.Role]jlm.Type {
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

// towerSlot is the field of a tower block's layer matrix r is held in: the
// one a text block's matrix of the same place in the block is, which a card
// reads a block's weights from (Instance.layerWeightsAt); nil for a matrix
// bound by its role alone.
func (l *Layer) towerSlot(r jlm.Role) *Tensor {
	switch r {
	case jlm.RoleVAttnQ:
		return &l.Wq
	case jlm.RoleVAttnK:
		return &l.Wk
	case jlm.RoleVAttnV:
		return &l.Wv
	case jlm.RoleVAttnOut:
		return &l.Wo
	case jlm.RoleVFFNGate:
		return &l.Gate
	case jlm.RoleVFC1:
		return &l.Up
	case jlm.RoleVFC2:
		return &l.Down
	}
	return nil
}

// towerFacts is the shapes of the tower's tensors in its block b (the
// tower's own index), jlm.DenseBlock the entry's and the head's.
func (m *Model) TowerFacts(b int32) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range m.Container.Entries() {
		e := &m.Container.Entries()[i]
		if e.Block != b || e.Owner != jlm.OwnerOther || e.Index >= 0 {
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

// towerFormats is the container's type of every tensor g binds: a tower
// block's in its own index (its block less the model's other blocks), the
// entry's and the head's outside any.
func (m *Model) TowerFormats(g *graph.Graph) map[jlm.Role]jlm.Type {
	b := int32(jlm.DenseBlock)
	if g.Block >= 0 {
		b = int32(g.Block - m.segBase)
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

// ClipRows is the frames a clip of n samples makes in the audio tower's
// entry and the rows of them the blocks read, both from the stated entry:
// the centred frames one more than its hops (TOpFrames), the clip's those
// the feature norm keeps (its Offset fewer), then each strided convolution's
// output side, (L + 2*Offset - Span)/Stride + 1.
func (m *Model) ClipRows(n int) (frames, rows int) {
	for _, op := range m.Container.Vision().Audio.Tower.Entry.Ops {
		switch {
		case op.Code == jlm.TOpFrames:
			frames = n/int(op.Stride) + 1
			rows = frames
		case op.Code == jlm.TOpFeatureNorm:
			rows -= int(op.Offset)
		case (op.Code == jlm.TOpUnfold || op.Code == jlm.TOpConv) && op.Stride > 1:
			rows = max(rows+2*int(op.Offset)-int(op.Span), 0)/int(op.Stride) + 1
		}
	}
	return frames, rows
}

// ClipLength is the samples the audio tower reads of a clip that makes
// outputs at its rate: cut to the longest clip the reference reads and padded
// with silence to half a second, as audio.waveform makes them.
func (m *Model) ClipLength(outputs int) int {
	a := m.Container.Vision().Audio
	return max(min(outputs, int(a.MaxSamples)), int(a.SampleRate)/2)
}

// ClipSamples is the samples a clip makes at the audio tower's rate as the
// tower reads them: ffmpeg's resample of its mono mix (composer.SWR,
// composer.MonoMix), cut and padded (ClipLength).
func (m *Model) ClipSamples(c Clip) (int, error) {
	if !m.Accepts(InputPCM) {
		return 0, fmt.Errorf("model: the model has no audio tower")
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
	s, err := composer.NewSWR(c.Rate, int(m.Container.Vision().Audio.SampleRate))
	if err != nil {
		return 0, err
	}
	if s.Taps*c.Channels > composer.SoundTapsMax {
		return 0, fmt.Errorf("model: a clip of %d channel(s) at %d Hz resamples through %d taps of each, past the sound op's %d",
			c.Channels, c.Rate, s.Taps, composer.SoundTapsMax)
	}
	_, n := s.Clip(c.Frames())
	return m.ClipLength(n), nil
}

// ClipSpan is a voice clip as a span of the prompt: the clip as its
// container stores it, the rows the audio tower writes for it (ClipSamples)
// and a key over what decides them.
func (m *Model) ClipSpan(clip Clip) (Span, error) {
	n, err := m.ClipSamples(clip)
	if err != nil {
		return Span{}, err
	}
	_, rows := m.ClipRows(n)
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
	return Span{Input: &Input{Seg: m.SegmentOf(InputPCM), Src: &clip, Rows: rows}, Key: &k}, nil
}

// buildPCMGraphs lowers the container's stated audio tower (jlm.Audio):
// its entry over the longest clip's frames, a chained tower whose blocks
// sit off blocks into the segments' block space, each block over the
// rows the subsampling leaves, and the head -- each graph verified against
// the tensors it binds.
func (m *Model) buildPCMGraphs(off int) (*TowerGraphs, error) {
	a := m.Container.Vision().Audio
	t := a.Tower
	dense := m.TowerFacts(jlm.DenseBlock)
	frames := int(a.MaxSamples/a.Hop) + 1
	// An entry a sample format: the clip's samples at the tower's rate, made
	// by the sound op from its PCM as it lies, are what the stated entry's
	// frames read.
	tg := &TowerGraphs{Classes: []towerClass{{Entry: map[uint8]*graph.Graph{}, Rows: frames}}, Rows: frames}
	entry, err := clipInput(t.Entry)
	if err != nil {
		return nil, fmt.Errorf("model: the audio tower's entry: %w", err)
	}
	var first *graph.Graph
	for f := graph.SoundU8; f < graph.SoundFormats; f++ {
		b := graph.NewBlock(-1)
		snd := b.Emit(graph.OpSound, nil, []graph.Result{{Name: "sound", Width: int(a.MaxSamples), Rows: 1}}, nil,
			graph.Attrs{Sound: f, Taps: composer.SoundTapsMax}, nil, nil)[0]
		out, err := graph.LowerProgram(b, t, &entry, []graph.ValueID{snd}, frames, dense)
		if err != nil {
			return nil, fmt.Errorf("model: the audio tower's entry: %w", err)
		}
		b.Out(out)
		if err := graph.Verify(b.G, dense); err != nil {
			return nil, fmt.Errorf("model: the audio tower's entry: %w", err)
		}
		tg.Classes[0].Entry[f] = b.G
		if first == nil {
			first = b.G
		}
	}
	if err := m.chainGraphs(tg, t, int(a.NLayer), off, first, dense); err != nil {
		return nil, fmt.Errorf("model: the audio %w", err)
	}
	return tg, nil
}

// MotionReadout is the readout's class among a motion's tower classes: the
// readout of the last step's frames, which reads the step's floats as the
// step's entry does.
const MotionReadout = 1

// buildRowsGraphs lowers the container's motion denoiser (jlm.Motion): one
// denoising step as a chained tower -- its entry over the step's floats, a
// block for each layer of both stages, its head the guided update -- its
// blocks off blocks into the segments' block space, and the readout
// (MotionReadout), each graph verified against the tensors it binds.
func (m *Model) buildRowsGraphs(off int) (*TowerGraphs, error) {
	mo := m.Container.Vision().Motion
	t := mo.Tower
	dense := m.TowerFacts(jlm.DenseBlock)
	rows := int(t.Chain[0].Rows)
	tg := &TowerGraphs{Classes: []towerClass{{Entry: map[uint8]*graph.Graph{}, Rows: rows}}, Rows: rows}
	b := graph.NewBlock(-1)
	out, err := graph.LowerProgram(b, t, &t.Entry, nil, rows, dense)
	if err != nil {
		return nil, fmt.Errorf("model: the motion denoiser's entry: %w", err)
	}
	b.Out(out)
	if err := graph.Verify(b.G, dense); err != nil {
		return nil, fmt.Errorf("model: the motion denoiser's entry: %w", err)
	}
	tg.Classes[0].Entry[0] = b.G
	if err := m.chainGraphs(tg, t, mo.MotionBlocks(), off, b.G, dense); err != nil {
		return nil, fmt.Errorf("model: the motion denoiser's %w", err)
	}
	rb := graph.NewBlock(-1)
	ro, err := graph.LowerProgram(rb, t, &mo.Readout, nil, int(mo.MaxFrames), dense)
	if err != nil {
		return nil, fmt.Errorf("model: the motion denoiser's readout: %w", err)
	}
	rb.Out(ro)
	if err := graph.Verify(rb.G, dense); err != nil {
		return nil, fmt.Errorf("model: the motion denoiser's readout: %w", err)
	}
	tg.Classes = append(tg.Classes, towerClass{Entry: map[uint8]*graph.Graph{0: rb.G}, Rows: int(mo.MaxFrames)})
	return tg, nil
}

// buildPixelGraphs lowers the container's stated vision tower, verifying each graph
// against the tensors it binds. A container whose tower is not stated has
// none to lower, and says which family it is so its converter can be told.
func (m *Model) buildPixelGraphs() (*TowerGraphs, error) {
	v := m.Container.Vision()
	t := v.Tower
	if t == nil {
		return nil, fmt.Errorf("model: the container's vision tower (%v) is not stated: convert it again "+
			"with a converter that states this family (jlm.Tower)", v.Projector)
	}
	dense := m.TowerFacts(jlm.DenseBlock)
	ops := t.Entry.Ops
	if len(ops) == 0 || ops[0].Code != jlm.TOpPatchify || t.Entry.NIn != 1 {
		return nil, fmt.Errorf("model: the tower's entry does not begin with the picture's patches")
	}
	geom := t.Geometry
	if geom == nil {
		return nil, fmt.Errorf("model: the container states no picture geometry (%v): convert it again", v.Projector)
	}
	// What a picture's rows are is STATED (jlm.TowerShape), not read off the
	// ops here: a container written before it was stated carries none, and
	// the answer to that is to convert the model again rather than to scan
	// the opcodes for a second derivation of the same numbers.
	sh := t.Shape
	if sh == nil {
		return nil, fmt.Errorf("model: the container states no shape for its tower's picture rows (%v): "+
			"convert it again", v.Projector)
	}
	// While the opcode programs are still carried beside the statement, a
	// container states the same thing twice and the two can disagree: a
	// stated shape with the programs of another head reserves one count per
	// picture and runs another. It is held here rather than left to whoever
	// reads one of them, and goes with the programs.
	if was := graph.TowerShapeOf(t); was != *sh {
		return nil, fmt.Errorf("model: the container states its picture's rows as %+v and its tower's ops read as %+v: "+
			"convert it again", *sh, was)
	}
	P := int(sh.Patch)
	tg := &TowerGraphs{Lead: int(sh.Lead), Tail: int(sh.Tail), GridDiv: int(t.Span.GridDiv),
		Merge: int(sh.Merge), Window: int(sh.Window),
		Side: int(v.ImageSize / v.PatchSize), Patch: P, Geometry: geom}
	if len(t.Chain) > 0 {
		// A chain's entry reads the picture's every patch of P: its grid is
		// the picture's, whatever the container's patch.
		tg.Side = int(v.ImageSize) / P
	}
	bounds := geom.Bounds
	sides := []int{0}
	if bounds.Unit > 0 {
		sides = classSides(bounds)
	}
	for _, sd := range sides {
		grid := tg.Side * tg.Side
		if sd > 0 {
			grid = min((sd/P)*(sd/P), int(bounds.MaxPatches))
		}
		cl := towerClass{Entry: map[uint8]*graph.Graph{}, Rows: grid + tg.Lead + tg.Tail}
		for px := graph.PixRGBA8; px < graph.PixFormats; px++ {
			g, band, err := towerEntry(t, px, grid, tg.Lead+tg.Tail, sd, int(bounds.MaxPix), dense)
			if err != nil {
				return nil, fmt.Errorf("model: the tower's entry: %w", err)
			}
			cl.Pic, cl.Entry[px] = g.Ops[0].Attr, g
			cl.Pic.PicPass = graph.PicWhole
			if band != nil {
				if cl.Band == nil {
					cl.Band, cl.BandRuns = map[uint8]*graph.Graph{}, map[uint8][]uint8{}
				}
				cl.Band[BandKey(0, px)], cl.BandRuns[px] = band, []uint8{BandKey(0, px)}
				if err := columnBands(cl.Band, BandKey(0, px), dense); err != nil {
					return nil, fmt.Errorf("model: the tower's entry columns: %w", err)
				}
			}
		}
		tg.Classes = append(tg.Classes, cl)
		tg.Rows = max(tg.Rows, cl.Rows)
	}
	// The stages' classes, the picture's and a video frame's, are one set:
	// each the tower's resize up to its pixels, smallest first.
	var most []int
	stated := [][]jlm.PictureStage{geom.Stages}
	if t.Video != nil && t.Video.Frames != nil {
		stated = append(stated, t.Video.Frames.Stages)
	}
	for _, stages := range stated {
		for _, st := range stages {
			if !slices.Contains(most, int(st.MaxPix)) {
				most = append(most, int(st.MaxPix))
			}
		}
	}
	slices.Sort(most)
	for _, n := range most {
		cl, err := stageClass(t, n, dense)
		if err != nil {
			return nil, fmt.Errorf("model: the tower's picture stage of %d pixels: %w", n, err)
		}
		tg.Stages = append(tg.Stages, cl)
	}
	if w, h, ok := vipsResize(t); ok {
		cl, err := vipsClass(w, h, dense)
		if err != nil {
			return nil, fmt.Errorf("model: the tower's libvips passes: %w", err)
		}
		tg.Vips = &cl
	}
	// What of a video its pictures cannot read the container refuses
	// (jlm.Tower.Valid).
	tg.Video = t.Video
	if t.Video != nil && !t.Video.AsPictures() {
		// A pair's classes are its frames' own: the squares their resize
		// reaches, which may be past the picture's, and the rows they hold.
		fb := t.Video.Frames.Bounds
		for _, sd := range classSides(fb) {
			cl := towerClass{Entry: map[uint8]*graph.Graph{}, Rows: min((sd/P)*(sd/P), int(fb.MaxPatches)) + tg.Lead + tg.Tail}
			tg.Rows = max(tg.Rows, cl.Rows)
			for px0 := graph.PixRGBA8; px0 < graph.PixFormats; px0++ {
				for px1 := graph.PixRGBA8; px1 < graph.PixFormats; px1++ {
					g, err := videoEntry(t, px0, px1, cl.Rows-tg.Lead-tg.Tail, tg.Lead+tg.Tail, sd, dense)
					if err != nil {
						return nil, fmt.Errorf("model: the tower's video entry: %w", err)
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
							return nil, fmt.Errorf("model: the tower's video band: %w", err)
						}
						cl.Band[BandKey(frame, px)] = b.G
						if err := columnBands(cl.Band, BandKey(frame, px), dense); err != nil {
							return nil, fmt.Errorf("model: the tower's video columns: %w", err)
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
	if r := t.Block.Rope; len(r.Runs) > 0 {
		tg.Table, tg.Planes = towerRotary(t)
	}
	if len(t.Chain) > 0 {
		if err := m.chainGraphs(tg, t, int(v.NLayer), 0, tg.Classes[0].Entry[graph.PixRGBA8], dense); err != nil {
			return nil, err
		}
	} else {
		// A picture's blocks are READ, one graph per block the run covers,
		// each decoded at that block's place in the model's block space with
		// that block's own facts. There is nothing here that builds them: a
		// container that states none is one written before they were stated,
		// and the answer to that is to convert the model again, never to build
		// the blocks from numbers and hope they are the blocks the statement
		// would have made.
		stated := m.runGraphs(jlm.ReadsPixels)
		if stated == nil {
			return nil, fmt.Errorf("model: the container states no graphs for its %d picture blocks: "+
				"convert the model again", v.NLayer)
		}
		for i := range int(v.NLayer) {
			g, err := m.statedRunBlock(stated, i, m.segBase+i)
			if err != nil {
				return nil, fmt.Errorf("model: the tower's block %d: %w", i, err)
			}
			tg.Blocks = append(tg.Blocks, g)
		}
		h, out, err := towerProgram(t, &t.Head, v, tg.Rows, dense,
			t.HeadGraph, tg.Rows-tg.Lead-tg.Tail)
		if err != nil {
			return nil, fmt.Errorf("model: the tower's head: %w", err)
		}
		tg.Head, tg.Out = h, out
	}
	tg.Marks = int(sh.Marks)
	tg.Line, tg.Frame, tg.Trim, tg.Ends = int(sh.Line), int(sh.Frame), int(sh.Trim), int(sh.Ends)
	// A head whose rows attend writes a count of its own, fixed whatever the
	// grid is: its capacity less the markers around it.
	if sh.RowsAttend {
		tg.Fixed = tg.Out - tg.Marks
	}
	D := int(v.ProjDim)
	for j := range t.Taps {
		tp := &t.Taps[j]
		if tp.Block >= int32(v.NLayer) {
			return nil, fmt.Errorf("model: the tower's tap %d reads block %d of %d", j, tp.Block, v.NLayer)
		}
		// A tap is a program of its own and carries no stored graph.
		g, n, err := towerProgram(t, &tp.Prog, v, tg.Rows, m.towerTapFacts(tp.Block), "", 0)
		if err != nil {
			return nil, fmt.Errorf("model: the tower's tap %d: %w", j, err)
		}
		if w := g.Values[g.Out[0]].Width; n != tg.Out || w != D {
			return nil, fmt.Errorf("model: the tower's tap %d writes %d rows of %d, the head %d of %d", j, n, w, tg.Out, D)
		}
		tg.Taps, tg.TapBlocks = append(tg.Taps, g), append(tg.TapBlocks, int(tp.Block))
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
func stageClass(t *jlm.Tower, maxPix int, f graph.Facts) (towerClass, error) {
	var a graph.Attrs
	for _, s := range t.Pre {
		switch s.Kind {
		case jlm.PreResize:
			if err := resizeChain(&a, jlm.Filter(s.Ints[2])); err != nil {
				return towerClass{}, err
			}
			a.PicTorch = jlm.Precision(s.Ints[3]) == jlm.PrecTorch
		case jlm.PreResizeLive:
			if err := resizeChain(&a, jlm.Filter(s.Ints[0])); err != nil {
				return towerClass{}, err
			}
			a.PicTorch = jlm.Precision(s.Ints[1]) == jlm.PrecTorch
		}
	}
	if a.Chain != graph.ChainPIL {
		return towerClass{}, fmt.Errorf("a stage resized by chain %d: a stage's bytes are a Pillow resize's", a.Chain)
	}
	a.Std, a.PicLive, a.PicBytes = [3]float64{1, 1, 1}, true, true
	a.PicW, a.PicH, a.PicArea = composer.PictureMaxSide, composer.PictureMaxSide, maxPix
	a.Taps = composer.LiveTaps(a.Filter, int(math.Sqrt(float64(maxPix))))
	cl := towerClass{Entry: map[uint8]*graph.Graph{}, Band: map[uint8]*graph.Graph{}, BandRuns: map[uint8][]uint8{},
		Rows: (maxPix + StageWidth - 1) / StageWidth}
	for px := graph.PixRGBA8; px < graph.PixFormats; px++ {
		a.Pixels = px
		ba := a
		ba.PicPass, ba.PicBytes = graph.PicBand, false
		bb := graph.NewBlock(-1)
		bb.Out(bb.Emit(graph.OpPicture, nil, []graph.Result{{Name: "stage.band", Width: 3}}, nil, ba, nil, nil)[0])
		if err := graph.Verify(bb.G, f); err != nil {
			return towerClass{}, err
		}
		ea := a
		ea.PicPass = graph.PicFinish
		b := graph.NewBlock(-1)
		b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "stage", Width: StageWidth, Elem: graph.ElemU32}}, nil, ea, nil, nil)[0])
		if err := graph.Verify(b.G, f); err != nil {
			return towerClass{}, err
		}
		key := BandKey(0, px)
		cl.Entry[px], cl.Band[key], cl.BandRuns[px] = b.G, bb.G, []uint8{key}
		if err := columnBands(cl.Band, key, f); err != nil {
			return towerClass{}, err
		}
	}
	cl.Pic = a
	cl.Pic.PicPass = graph.PicWhole
	return cl, nil
}

// VipsStrip is the most columns a pass of libvips' resize writes at once
// (TowerGraphs.Vips): a wider pass runs in strips of its columns, each to
// its whole height, laid side by side.
const VipsStrip = 1024

// vipsResize is the size the tower's resize step takes a picture to by
// libvips' resize, if it does.
func vipsResize(t *jlm.Tower) (w, h int, ok bool) {
	for _, s := range t.Pre {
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
func vipsClass(w, h int, f graph.Facts) (towerClass, error) {
	var a graph.Attrs
	if err := resizeChain(&a, jlm.FilterPILLanczos); err != nil {
		return towerClass{}, err
	}
	a.Std, a.PicLive, a.PicBytes, a.PicRaw = [3]float64{1, 1, 1}, true, true, true
	a.PicW, a.PicH = max(VipsStrip, w), 4*h+1
	a.PicArea = a.PicW * a.PicH
	a.Taps = max(composer.VipsReduceTaps, composer.PictureMaxSide/(2*min(w, h))+1)
	cl := towerClass{Entry: map[uint8]*graph.Graph{}, Band: map[uint8]*graph.Graph{}, BandRuns: map[uint8][]uint8{},
		Rows: (a.PicArea + StageWidth - 1) / StageWidth}
	for px := graph.PixRGBA8; px < graph.PixFormats; px++ {
		a.Pixels = px
		ba := a
		ba.PicPass, ba.PicBytes = graph.PicBand, false
		bb := graph.NewBlock(-1)
		bb.Out(bb.Emit(graph.OpPicture, nil, []graph.Result{{Name: "vips.band", Width: 3}}, nil, ba, nil, nil)[0])
		if err := graph.Verify(bb.G, f); err != nil {
			return towerClass{}, err
		}
		ea := a
		ea.PicPass = graph.PicFinish
		b := graph.NewBlock(-1)
		b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "vips", Width: StageWidth, Elem: graph.ElemU32}}, nil, ea, nil, nil)[0])
		if err := graph.Verify(b.G, f); err != nil {
			return towerClass{}, err
		}
		key := BandKey(0, px)
		cl.Entry[px], cl.Band[key], cl.BandRuns[px] = b.G, bb.G, []uint8{key}
	}
	cl.Pic = a
	cl.Pic.PicPass = graph.PicWhole
	return cl, nil
}

// towerEntry is the entry for pictures of sample format px: the record's
// preprocessing as one op (graph.OpPicture), then its entry program over
// the grid's patch rows and extra rows beside them (a class row's, before
// or after); for a picture of a size of its own, at most side pixels a side.
func towerEntry(t *jlm.Tower, px uint8, grid, extra, side, maxPix int, f graph.Facts) (*graph.Graph, *graph.Graph, error) {
	a := graph.Attrs{Pixels: px, Std: [3]float64{1, 1, 1}}
	for _, s := range t.Pre {
		switch s.Kind {
		case jlm.PreResize:
			a.PicW, a.PicH = int(s.Ints[0]), int(s.Ints[1])
			f := jlm.Filter(s.Ints[2])
			if f == jlm.FilterVipsLanczos3 {
				// libvips' passes bring the picture to the square's size
				// (TowerGraphs.Vips), and the square's resize holds it there.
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
	p := &t.Entry
	b := graph.NewBlock(-1)
	P := int(p.Ops[0].Span)
	pix := b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "pixels", Width: 3 * P * P}}, nil, a, nil, nil)[0]
	if a.PicLive && grid*P*P > a.Area() || !a.PicLive && a.PicW*a.PicH != grid*P*P {
		return nil, nil, fmt.Errorf("a %dx%d picture is not %d patches of %d", a.PicW, a.PicH, grid, P)
	}
	// The entry's ops come from the container where it carries them, run after
	// the picture op: that op's attributes are the class's and the pixel
	// format's -- its canvas, its resize's taps, its bytes -- and nothing a
	// statement says, which is why the stored graph begins at the picture's
	// ROWS and the reader builds what makes them.
	var out graph.ValueID
	var err error
	if t.EntryGraph != "" {
		out, err = towerStored(b, t.EntryGraph, []graph.ValueID{pix}, grid)
	} else {
		out, err = graph.LowerProgram(b, t, p, []graph.ValueID{pix}, grid+extra, f)
	}
	if err != nil {
		return nil, nil, err
	}
	b.Out(out)
	return b.G, band, graph.Verify(b.G, f)
}

// towerRotary is the blocks' rotary as the tower's table turns it: the
// table graph over each row's cell of the picture's grid (graph.RopeTable
// .Grid), and its planes -- every pair's frequency, then its axis, 0 a
// cell's row and 1 its column.
func towerRotary(t *jlm.Tower) (*graph.Graph, []float32) {
	rp := t.Block.Rope
	r := nn.Rope{NRot: int(rp.Dim), Base: float64(rp.Base), Neox: rp.Neox}
	var axes []float32
	for _, run := range rp.Runs {
		r.Runs = append(r.Runs, nn.RopeRun{Pairs: int(run.Pairs), Axis: int(run.Axis), Freq: int(run.Freq)})
		for range run.Pairs {
			axes = append(axes, float32(run.Axis))
		}
	}
	return composer.TableGraph(TowerRotaryOf(t), 0), append(r.TabPlanes(len(axes)), axes...)
}

// towerRotaryOf is the blocks' rotary as their graphs state it: every turned
// pair's element, each row's position the cell of the grid in the order the
// patch gather lays the rows out (TOpPatchify's Width and Offset).
func TowerRotaryOf(t *jlm.Tower) graph.Rotary {
	g := graph.Rotary{Base: float64(t.Block.Rope.Base), Grid: true}
	for _, run := range t.Block.Rope.Runs {
		g.NRot += 2 * int(run.Pairs)
	}
	if ops := t.Entry.Ops; len(ops) > 0 && ops[0].Code == jlm.TOpPatchify {
		g.Lead = int(ops[0].Offset)
	}
	g.Origin = int(t.Block.Rope.Origin)
	g.Merge, g.Window = graph.TowerTiles(t)
	return g
}

// square is one square of a picture as the tower encodes it: the class its
// entry is formed for, the size the picture is resized to and the window of
// it the square is -- its corner and its size -- and its patch grid.
type Square struct {
	Class                  int
	Ow, Oh, X0, Y0, Pw, Ph int
	Gw, Gh                 int
	// Mark and Trail are the first rows of the square's marker runs in the
	// head's table plus one, before its rows and after them, 0 for none, and
	// MarkN and TrailN their lengths (TOpMarkRow, composer.RequestMark and
	// RequestTrail).
	Mark, Trail, MarkN, TrailN int
	// Cw x Ch is the canvas the resized picture is laid on and (Cx, Cy) its
	// corner on it (graph.Attrs.PicCanvas): the resize itself at (0, 0)
	// where the tower lays it on none.
	Cw, Ch, Cx, Cy int
}

// squareOut is the rows the head writes for square sq: its patches over
// the head's ratio of rows out to patch rows in.
func (tg *TowerGraphs) SquareOut(sq Square) int {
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
		return fmt.Errorf("libvips' resize takes a picture to a square's stated size (TowerGraphs.Vips), not to a size of its own, a stage's or a frame's")
	default:
		return fmt.Errorf("a resize by filter %d, which no picture op runs", f)
	}
	return nil
}

// Square is square i of a w x h picture and how many the picture has, as
// the tower's geometry states them (PictureSquares).
func (tg *TowerGraphs) Square(w, h, i int) (Square, int, error) {
	var ps PictureSquares
	n, err := ps.Of(tg, w, h)
	if err != nil {
		return Square{}, 0, err
	}
	sq, err := ps.At(i)
	return sq, n, err
}

// LastSquare is a w x h picture's last square: a tiled tower's thumbnail,
// or its one square.
func (tg *TowerGraphs) LastSquare(w, h int) (Square, error) {
	var ps PictureSquares
	if _, err := ps.Of(tg, w, h); err != nil {
		return Square{}, err
	}
	return ps.Last()
}

// FrameSquare is the square a video's w x h frame read as a picture is
// (jlm.Video.AsPictures): its last square, under the frames' own geometry
// where the video states one.
func (tg *TowerGraphs) FrameSquare(w, h int) (Square, error) {
	var ps PictureSquares
	if _, err := ps.FrameOf(tg, w, h); err != nil {
		return Square{}, err
	}
	return ps.Last()
}

// PicRows is the rows a w x h picture becomes: its squares' every row.
func (tg *TowerGraphs) PicRows(w, h int) (int, error) {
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

// towerHead is the head over the last block's rows, and the rows it writes.
func towerProgram(t *jlm.Tower, p *jlm.Program, v *jlm.Vision, rows int, f graph.Facts,
	stored string, patches int) (*graph.Graph, int, error) {
	b := graph.NewBlock(-1)
	x := b.In("rows", int(v.NEmbd))
	var out graph.ValueID
	var err error
	if stored != "" {
		out, err = towerStored(b, stored, []graph.ValueID{x}, patches)
	} else {
		out, err = graph.LowerProgram(b, t, p, []graph.ValueID{x}, rows, f)
	}
	if err != nil {
		return nil, 0, err
	}
	b.Out(out)
	// The rows a head writes are a CAPACITY, and the rows a picture occupies
	// in the prompt are counted from it (TowerGraphs.Fixed, SquareOut). Two
	// statements of that capacity -- the stored graph bound to a class, and
	// the program instantiated for it -- must agree, or a prompt reserves one
	// count and the tower writes another, which is a buffer overrun rather
	// than an error. So they are held to each other while both are stated.
	if stored != "" {
		pb := graph.NewBlock(-1)
		px := pb.In("rows", int(v.NEmbd))
		po, err := graph.LowerProgram(pb, t, p, []graph.ValueID{px}, rows, f)
		if err != nil {
			return nil, 0, err
		}
		if a, want := b.G.Values[out].Rows, pb.G.Values[po].Rows; a != want {
			return nil, 0, fmt.Errorf("the stored head writes %d rows for a class of %d patches and its program writes %d "+
				"(%s): convert the model again", a, patches, want, graphRowsDiffer(b.G, pb.G))
		}
	}
	n := b.G.Values[out].Rows
	if n == 0 {
		n = rows
	}
	return b.G, n, graph.Verify(b.G, f)
}

// graphRowsDiffer names where two lowerings of one program stop agreeing: the
// first op whose kind or whose result's rows differ, so a refusal says which
// step disagrees instead of only that the totals do.
func graphRowsDiffer(a, b *graph.Graph) string {
	for i := range min(len(a.Ops), len(b.Ops)) {
		x, y := &a.Ops[i], &b.Ops[i]
		if x.Kind != y.Kind {
			return fmt.Sprintf("op %d is %v stored and %v lowered", i, x.Kind, y.Kind)
		}
		for k := range min(len(x.Out), len(y.Out)) {
			if p, q := a.Values[x.Out[k]].Rows, b.Values[y.Out[k]].Rows; p != q {
				return fmt.Sprintf("from op %d (%v), which writes %d rows stored and %d lowered",
					i, x.Kind, p, q)
			}
		}
	}
	if len(a.Ops) != len(b.Ops) {
		return fmt.Sprintf("the stored graph holds %d ops and the program lowers to %d", len(a.Ops), len(b.Ops))
	}
	return "their ops agree row for row"
}

// SegmentDims is the sizes of one segment's blocks, each as its own
// container record states them, and Out the width of the rows its head
// writes.
type SegmentDims struct{ NLayer, NEmbd, NFFN, Out int }

// towerConfig is the tower's segment as a Config: its blocks' geometry,
// attending both ways, with its own rotary where it turns q and k and no
// vocabulary. Its block indices are the model's (base on), so a block is
// asked by the index it runs at.
func TowerConfig(base, rows int, d SegmentDims, t *jlm.Tower) *Config {
	b := &t.Block
	r := TowerRotaryOf(t)
	return &Config{NLayer: base + d.NLayer, NEmbd: d.NEmbd, NHead: int(b.NHead),
		NKVHead: int(b.NKVHead), HeadDim: int(b.HeadDim), NFFN: d.NFFN, NCtx: rows,
		RMSEps: float64(b.Eps), EmbdScale: 1, AttnFactor: 1, NonCausal: true, NoPosEnc: r.NRot == 0,
		NRot: r.NRot, RopeBase: r.Base, RopeNeox: b.Rope.Neox, LayerNorm: b.Norm == jlm.NormLayer}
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

// SeesPictures reports whether the model carries a tower, so a prompt may hold
// a picture.
func (m *Model) SeesPictures() bool { return m.Accepts(InputPixels) }

// PictureSpan is the span a picture stands in a prompt as, for ChatSpans or
// PrefillMixed: the picture, which the prefill encodes through the tower,
// the rows it takes, and the key naming them (pictureKey).
func (m *Model) PictureSpan(img image.Image) (Span, error) {
	seg := m.SegmentOf(InputPixels)
	if seg < 0 {
		return Span{}, fmt.Errorf("model: the model has no vision tower")
	}
	tg := m.Segments[seg].Graphs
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
	return Span{Input: &Input{Seg: seg, Src: &PictureInput{Img: img}, Rows: rows}, Grid: grid, Key: k}, nil
}

// SpanGrid is the grid a w x h picture's rows are for the language model's
// rotary (jlm.TowerSpan.GridDiv): its one square's patch grid with each side
// divided; none where the rows advance as text.
func (tg *TowerGraphs) SpanGrid(w, h int) (ImageGrid, error) {
	if tg.GridDiv == 0 {
		return ImageGrid{}, nil
	}
	sq, _, err := tg.Square(w, h, 0)
	if err != nil {
		return ImageGrid{}, err
	}
	return ImageGrid{T: 1, H: sq.Gh / tg.GridDiv, W: sq.Gw / tg.GridDiv, Line: tg.Line, Ends: tg.Ends}, nil
}

// pictureKey names a picture by everything the tower reads of it: its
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
func (tg *TowerGraphs) classOf(w, h int) int {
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
func chainSources(b *graph.Builder, tg *TowerGraphs, from []int32, outs [][2]int, rows int) ([]graph.ValueID, []int, error) {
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

// chainGraphs lowers a chained tower's blocks, each over the grid the block
// before it left (the entry's, for the first) and bound to its own tensors,
// and its head over the last block's rows and each HeadFrom block's: the
// head writes as many rows whatever the picture.
func (m *Model) chainGraphs(tg *TowerGraphs, t *jlm.Tower, n, base int, e *graph.Graph, dense graph.Facts) error {
	if len(t.Chain) != n {
		return fmt.Errorf("model: the tower chains %d blocks of its %d", len(t.Chain), n)
	}
	ev := e.Values[e.Out[0]]
	rows, width := ev.Rows, ev.Width
	if rows == 0 {
		rows = tg.Classes[0].Rows
	}
	tg.ChainGroup = int(t.ChainGroup)
	outs := make([][2]int, len(t.Chain))
	for i := range t.Chain {
		cb := &t.Chain[i]
		if int(cb.Rows) != rows || int(cb.Width) != width {
			return fmt.Errorf("model: the tower's block %d reads %d rows of %d after %d rows of %d", i, cb.Rows, cb.Width, rows, width)
		}
		f := m.TowerFacts(int32(base + i))
		b := graph.NewBlock(m.segBase + base + i)
		x := b.In("x", width)
		b.G.Values[x].Rows = rows
		ins, from, err := chainSources(b, tg, cb.From, outs, rows)
		if err != nil {
			return fmt.Errorf("model: the tower's block %d: %w", i, err)
		}
		tg.ChainFrom = append(tg.ChainFrom, from)
		// What the block RUNS is the graph its family stated; the opcode
		// program it was held to at conversion is not read here.
		var out graph.ValueID
		if cb.Graph != "" {
			out, err = towerStored(b, cb.Graph, append([]graph.ValueID{x}, ins...), rows)
		} else {
			out, err = graph.LowerProgram(b, t, &cb.Prog, append([]graph.ValueID{x}, ins...), rows, f)
		}
		if err != nil {
			return fmt.Errorf("model: the tower's block %d: %w", i, err)
		}
		b.Out(out)
		if err := graph.Verify(b.G, f); err != nil {
			return fmt.Errorf("model: the tower's block %d: %w", i, err)
		}
		tg.Blocks = append(tg.Blocks, b.G)
		o := b.G.Values[out]
		rows, width = o.Rows, o.Width
		outs[i] = [2]int{rows, width}
	}
	b := graph.NewBlock(-1)
	ins := []graph.ValueID{b.In("x", width)}
	b.G.Values[ins[0]].Rows = rows
	more, from, err := chainSources(b, tg, t.HeadFrom, outs, rows)
	if err != nil {
		return fmt.Errorf("model: the tower's head: %w", err)
	}
	ins = append(ins, more...)
	tg.HeadFrom = from
	var out graph.ValueID
	if t.HeadGraph != "" {
		out, err = towerStored(b, t.HeadGraph, ins, rows)
	} else {
		out, err = graph.LowerProgram(b, t, &t.Head, ins, rows, dense)
	}
	if err != nil {
		return fmt.Errorf("model: the tower's head: %w", err)
	}
	b.Out(out)
	if err := graph.Verify(b.G, dense); err != nil {
		return fmt.Errorf("model: the tower's head: %w", err)
	}
	hn := b.G.Values[out].Rows
	tg.Head, tg.Out, tg.Fixed, tg.Chain = b.G, hn, hn, true
	return nil
}

// clipInput is p over one more input, first, the clip: each frames op that
// names no input reads it, every other value one index on.
func clipInput(p jlm.Program) (jlm.Program, error) {
	q := jlm.Program{NIn: p.NIn + 1, Out: p.Out + 1, Ops: make([]jlm.TowerOp, len(p.Ops))}
	read := false
	for i, op := range p.Ops {
		op.In = slices.Clone(op.In)
		for j := range op.In {
			op.In[j]++
		}
		if op.Code == jlm.TOpFrames && len(op.In) == 0 {
			op.In, read = []uint16{0}, true
		}
		q.Ops[i] = op
	}
	if !read {
		return q, fmt.Errorf("no frames op reads the clip")
	}
	return q, nil
}

// runGraphs is the graphs the container states for the blocks of the run that
// reads r, nil where it states none.
func (m *Model) runGraphs(r jlm.Reads) *jlm.BlockGraphs {
	if m.Container == nil {
		return nil
	}
	for _, run := range m.Container.BlockRuns() {
		if run.Use == jlm.UseReads && run.Reads == r && run.Graphs != nil {
			return run.Graphs
		}
	}
	return nil
}

// statedRunBlock is block j of a run as the container states it, decoded at
// its place in the model's block space (at) with that block's own facts. A
// block the run states no graph for is a refusal: the run said it states them.
func (m *Model) statedRunBlock(gs *jlm.BlockGraphs, j, at int) (*graph.Graph, error) {
	enc := gs.Graph(j)
	if enc == "" {
		return nil, fmt.Errorf("the run states graphs and names none for its block %d: convert the model again", j)
	}
	g, err := graph.Decode([]byte(enc), at, m.TowerFacts(int32(j)))
	if err != nil {
		return nil, err
	}
	return g, nil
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
	// tower may patch without merging and merge in its head (Gemma 4 pools by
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

// towerStored is the graph stored for a tower's entry or head, bound to a
// class of patches patches, over the inputs in: the ops the program lowers
// to, read from the container rather than lowered at load.
func towerStored(b *graph.Builder, stored string, in []graph.ValueID, patches int) (graph.ValueID, error) {
	g, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		return 0, err
	}
	gw, gh := classGrid(patches, g)
	if err := g.Bind(gw, gh); err != nil {
		return 0, fmt.Errorf("binding a class of %d patches as %d by %d: %w", patches, gw, gh, err)
	}
	return g.Append(b, in)
}
