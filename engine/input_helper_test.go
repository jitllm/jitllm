package engine

import (
	"fmt"
	"image"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// inputRec is what a test reads about the model's input reading one kind:
// its programs as Open lowered them, what its front programs state, the
// blocks its rows run through and the rotary they turn by.
type inputRec struct {
	Graphs                   *model.InputGraphs
	Stated                   *inputStated
	First                    int
	Blocks, NEmbd, NFFN, Out uint32
	Rope                     jlm.StatedRope
	Rotary                   graph.Rotary
}

// inputStated is what the input's front programs' input and output ops
// state, as a test reads it.
type inputStated struct {
	Pre                    []jlm.PreStep
	Side                   uint32
	Geometry               *jlm.PictureGeometry
	Video                  *jlm.Video
	Rate, Hop, MostSamples uint32
	EntryDrop              int32
	Asks                   *jlm.Asks
	CondWidth, CondRows    uint32
	ReadoutRows, RowParts  uint32
	Span                   jlm.PromptSpan
	Shape                  *jlm.RowShape
	Chain                  []chainRec
	Taps                   []tapRec
	HeadFrom               []int32
	ChainGroup             int32
}

// chainRec is one block over rows a program of its own: the rows and width
// of the grid it reads and the blocks (or jlm.ChainBounds) it reads beside
// the one before it, counted from the input's first block.
type chainRec struct {
	Rows, Width int32
	From        []int32
}

// tapRec is a program over the rows the block the input's rows cross Block leaves.
type tapRec struct{ Block int32 }

// storedOps is a stored front program's input op's and output op's
// attributes.
func storedOps(enc string) (in graph.Input, out graph.Output) {
	g, err := graph.DecodeUnverified([]byte(enc), -1)
	if err != nil {
		return in, out
	}
	if o := g.InputOp(); o != nil {
		in = o.Attr.In()
	}
	if o := g.WriteOp(); o != nil {
		out = o.Attr.Out()
	}
	return in, out
}

// restatedInput is the stored program enc with what its input op states
// edited.
func restatedInput(enc string, edit func(*graph.Input)) string {
	g, err := graph.DecodeUnverified([]byte(enc), -1)
	if err != nil {
		return enc
	}
	o := g.InputOp()
	if o == nil || o.Attr.Input == nil {
		return enc
	}
	edit(o.Attr.Input)
	return mustEncode(g)
}

// inputRecOf is the model's input reading inputs of kind k, nil for none.
func inputRecOf(m *model.Model, k string) *inputRec {
	i := m.InputOf(k)
	if i < 0 {
		return nil
	}
	ig := m.Inputs[i]
	c := m.Container.Config()
	first, end := ig.First, ig.First+ig.NBlocks
	local := func(b int32) int32 {
		if b == jlm.ChainBounds {
			return b
		}
		return b - int32(first)
	}
	mine := func(b int) bool { return b >= first && b < end }
	st := &inputStated{}
	for at, n := range c.Front.Names {
		in, out := storedOps(c.Front.Graphs[at])
		switch {
		case n == k && out.Of == first:
			st.Pre, st.Side, st.Geometry, st.Video = in.Steps, uint32(in.Side), in.Geometry, in.Video
			st.Rate, st.Hop, st.MostSamples, st.EntryDrop = uint32(in.Rate), uint32(in.Hop), uint32(in.MostSamples), int32(in.EntryDrop)
			st.Asks, st.CondWidth, st.CondRows, st.ChainGroup = in.Asks, uint32(in.CondWidth), uint32(in.CondRows), int32(out.Group)
		case n == jlm.FrontRows && len(out.From) > 0 && mine(int(out.From[0])):
			if out.Prompt != nil {
				st.Span = *out.Prompt
			}
			st.Shape = out.Shape
			for _, b := range out.From[1:] {
				st.HeadFrom = append(st.HeadFrom, local(b))
			}
		case n == jlm.FrontReadout && mine(out.Of):
			st.ReadoutRows, st.RowParts = uint32(out.ReadoutRows), uint32(out.RowParts)
		case n == jlm.FrontTap && len(out.From) == 1 && mine(int(out.From[0])):
			st.Taps = append(st.Taps, tapRec{Block: local(out.From[0])})
		}
	}
	r := &inputRec{Graphs: ig, Stated: st, First: first, Blocks: uint32(ig.NBlocks), NEmbd: uint32(ig.NEmbd),
		Out: uint32(ig.Width), Rotary: ig.Rotary}
	if first < len(c.Geoms) {
		ge := c.Geoms[first]
		r.NFFN = ge.NFFN
		if ge.Rotary > 0 && int(ge.Rotary) <= len(c.Rotaries) {
			r.Rope = c.Rotaries[ge.Rotary-1]
		}
	}
	for li := first; li < end && li < len(c.Geoms); li++ {
		if ge := c.Geoms[li]; ge.Rows > 0 {
			cr := chainRec{Rows: ge.Rows, Width: int32(ge.NEmbd)}
			for _, b := range ge.From {
				cr.From = append(cr.From, local(b))
			}
			st.Chain = append(st.Chain, cr)
		}
	}
	return r
}

func graphsOf(m *model.Model, k string) *model.InputGraphs {
	if sg := inputRecOf(m, k); sg != nil {
		return sg.Graphs
	}
	return nil
}

// statedOf is what the input reading k's front programs state, nil for no
// such input.
func statedOf(m *model.Model, k string) *inputStated {
	if sg := inputRecOf(m, k); sg != nil {
		return sg.Stated
	}
	return nil
}

func blocksOf(m *model.Model, k string) uint32 {
	if sg := inputRecOf(m, k); sg != nil {
		return sg.Blocks
	}
	return 0
}

func embdOf(m *model.Model, k string) uint32 {
	if sg := inputRecOf(m, k); sg != nil {
		return sg.NEmbd
	}
	return 0
}

func outOf(m *model.Model, k string) uint32 {
	if sg := inputRecOf(m, k); sg != nil {
		return sg.Out
	}
	return 0
}

// pixelSquare is the fixed square a picture's entry is formed for, in
// pixels: the patches across it times the patch, both of which the input's
// graphs hold.
func pixelSquare(m *model.Model) uint32 {
	tg := pixelGraphs(m)
	if tg == nil {
		return 0
	}
	return uint32(tg.Side * tg.Patch)
}

func pixelRec(m *model.Model) *inputRec { return inputRecOf(m, jlm.FrontInputPixels) }

// setPixelGraphs makes g the graphs the model's picture input runs, as a
// violation plants them; the model's own go back the same way.
func setPixelGraphs(m *model.Model, g *model.InputGraphs) {
	m.Inputs[m.InputOf(jlm.FrontInputPixels)] = g
}
func pixelGraphs(m *model.Model) *model.InputGraphs { return graphsOf(m, jlm.FrontInputPixels) }
func pcmGraphs(m *model.Model) *model.InputGraphs   { return graphsOf(m, jlm.FrontInputSamples) }
func rowsGraphs(m *model.Model) *model.InputGraphs  { return graphsOf(m, jlm.FrontInputRows) }

// rowsEntry is the instance's input reading one kind as a test reads it: the
// input, its blocks' geometry, its parts' indices among the instance's parts
// over rows, the CPU device's parts over rows, the transient k and v of its
// blocks in the bound session, and the frame's scratch its ops run in.
type rowsEntry struct {
	*inputOps
	s       *Instance
	i       int
	graphs  *model.InputGraphs
	base    int
	frame   blockGeom
	cpuRows nn.RowsParts
	steps   *motionRun
	lease   *blockLease
	kv      *kvCache
	encodes int
	headAt  int
	headN   int
	tapAt   []int
	chainAt []int
	entryAt []map[uint8]int
	bandAt  []map[uint8]int
}

// inputOf is the instance's input reading inputs of kind k, nil where it has
// none or cannot run it.
func inputOf(s *Instance, k string) *rowsEntry {
	i := s.m.InputOf(k)
	if i < 0 || i >= len(s.inputErrs) || s.inputErrs[i] != nil {
		return nil
	}
	r := s.m.Inputs[i]
	tr := &rowsEntry{inputOps: &s.ops, s: s, i: i, graphs: r, base: r.First, frame: inputGeom(s.m, i), cpuRows: s.rowsRunner,
		steps: s.ops.motion, lease: &s.lease, encodes: s.ops.ran, headAt: s.headPart(i, -1)}
	if tr.frame.hi > tr.frame.lo {
		tr.kv = s.transientKV(1 + i)
	}
	if tr.headAt >= 0 {
		tr.headN = s.rowParts[tr.headAt].rows
	}
	for k := range s.rowParts {
		c := &s.rowParts[k]
		if c.input != i {
			continue
		}
		switch {
		case c.self:
			tr.chainAt = append(tr.chainAt, k)
		case c.tap > 0:
			tr.tapAt = append(tr.tapAt, k)
		case c.head:
		default:
			at := &tr.entryAt
			if c.band {
				at = &tr.bandAt
			}
			for len(*at) <= c.class {
				*at = append(*at, map[uint8]int{})
			}
			(*at)[c.class][c.key] = k
		}
	}
	return tr
}

func (tr *rowsEntry) size(n, e int) { tr.s.sizeRows(len(tr.graphs.Taps), n, e) }

func (tr *rowsEntry) entry(runs []uint8, class int, px uint8, words []uint32, n int, rows []float32) error {
	return tr.s.inputEntry(tr.i, runs, class, px, words, n, rows)
}

func (tr *rowsEntry) squareRequest(pl model.PictureLayout, sq model.Square, a graph.Attrs, squares int) {
	tr.s.squareRequest(pl, sq, a, squares)
}

func (tr *rowsEntry) stages(_ *model.InputGraphs, ps *model.PictureSquares, words []uint32, pl model.PictureLayout) ([]uint32, model.PictureLayout, error) {
	return tr.s.stages(tr.i, ps, words, pl)
}

func (tr *rowsEntry) resized(_ *model.InputGraphs, words []uint32, pl model.PictureLayout, sq model.Square) ([]uint32, model.PictureLayout, error) {
	return tr.s.resized(tr.i, words, pl, sq)
}

// readyOf is why the instance cannot run the input reading inputs of kind
// k, nil when it can.
func readyOf(s *Instance, k string) error {
	_, err := s.inputOf(k)
	return err
}

// testEncodePicture is img's rows through the instance's input reading
// pixels, into buffers of their own.
func testEncodePicture(s *Instance, img image.Image) ([]float32, error) {
	rows, _, err := testEncodePictureTaps(s, img)
	return rows, err
}

// testEncodePictureTaps is testEncodePicture and the picture's taps' rows,
// [taps][rows][width].
func testEncodePictureTaps(s *Instance, img image.Image) ([]float32, []float32, error) {
	return (&inputEncoder{s: s}).picture(img)
}

// testEncodeClip is clip's rows through the instance's input reading PCM,
// into a buffer of its own.
func testEncodeClip(s *Instance, clip model.Clip) ([]float32, error) {
	sp, err := s.m.ClipSpan(clip)
	if err != nil {
		return nil, err
	}
	rows, _, err := (&inputEncoder{s: s}).encode(*sp.Input)
	return rows, err
}

// inputEncoder runs inputs' ops through an instance into buffers it keeps
// from one input to the next, as the prefill keeps its own (spanBuffers): a
// warm input's allocations are the engine's.
type inputEncoder struct {
	s         *Instance
	pic       model.PictureInput
	dst, deep []float32
}

// picture is img's rows and its taps' rows, the encoder's until its next
// input.
func (e *inputEncoder) picture(img image.Image) ([]float32, []float32, error) {
	i, err := e.s.inputOf(jlm.FrontInputPixels)
	if err != nil {
		return nil, nil, err
	}
	ps := &e.s.ops.squares
	b := img.Bounds()
	if _, err := ps.Of(e.s.m.Inputs[i], b.Dx(), b.Dy()); err != nil {
		return nil, nil, err
	}
	rows, err := ps.Rows()
	if err != nil {
		return nil, nil, err
	}
	e.pic = model.PictureInput{Img: img}
	return e.encode(model.Input{Of: i, Src: &e.pic, Rows: rows})
}

// encode is in's rows and its taps' rows, the encoder's until its next
// input: its ops run as a prefill runs them, under the pager.
func (e *inputEncoder) encode(in model.Input) ([]float32, []float32, error) {
	if err := e.s.inputErr(in.Of); err != nil {
		return nil, nil, err
	}
	run := e.s.m.Inputs[in.Of]
	n := in.Rows * run.Width
	k := len(run.Taps) * n
	if cap(e.dst) < n {
		e.dst = make([]float32, n)
	}
	if cap(e.deep) < k {
		e.deep = make([]float32, k)
	}
	defer e.s.fr.Enter()()
	if err := e.s.inputRows(&in, e.dst[:n], e.deep[:k]); err != nil {
		return nil, nil, err
	}
	return e.dst[:n], e.deep[:k], nil
}

// picOf is the picture an input span holds, a pair's first frame; nil for
// any other span.
func picOf(sp model.Span) image.Image {
	if sp.Input == nil {
		return nil
	}
	switch src := sp.Input.Src.(type) {
	case *model.PictureInput:
		return src.Img
	case *model.PairInput:
		return src.First
	}
	return nil
}

// frameOf is a pair span's second frame, nil for any other span.
func frameOf(sp model.Span) image.Image {
	if sp.Input != nil {
		if src, ok := sp.Input.Src.(*model.PairInput); ok {
			return src.Second
		}
	}
	return nil
}

// inRows is the rows an input span's program writes, 0 for any other span.
func inRows(sp model.Span) int {
	if sp.Input == nil {
		return 0
	}
	return sp.Input.Rows
}

// setPair gives pair span sp the frames a and b, in a source of its own.
func setPair(sp *model.Span, a, b image.Image) {
	src := *sp.Input.Src.(*model.PairInput)
	src.First, src.Second = a, b
	in := *sp.Input
	in.Src = &src
	sp.Input = &in
}

// decodePicture is img's words and layout in the frame's scratch.
func decodePicture(tr *rowsEntry, img image.Image) ([]uint32, model.PictureLayout, error) {
	if err := (&model.PictureInput{Img: img}).Decode(&tr.in); err != nil {
		return nil, model.PictureLayout{}, err
	}
	return tr.in.Words, tr.in.Layout, nil
}

// inputTable is the stored programs of the model's input reading one kind,
// in the container's front table and its block graphs: what a violation
// rewrites before the input is built again (Model.BuildInput).
type inputTable struct {
	c        *jlm.Config
	name     string
	first, n int
}

// tableOf is the stored programs the input reading k runs.
func tableOf(m *model.Model, k string) *inputTable {
	sg := inputRecOf(m, k)
	if sg == nil {
		return nil
	}
	return &inputTable{c: m.Container.Config(), name: k, first: sg.First, n: int(sg.Blocks)}
}

// at is the place in the front table of the input's program named name: the
// input program itself, the rows program reading its last block, its
// readout or a video's entry. A program reads the first block it names
// rows from, or the block it is of where it names none (model.Inputs).
func (t *inputTable) at(name string) int {
	for i, n := range t.c.Front.Names {
		if n != name {
			continue
		}
		_, out := storedOps(t.c.Front.Graphs[i])
		read := out.Of
		if len(out.From) > 0 && name != t.name {
			read = int(out.From[0])
		}
		if read >= t.first && read < t.first+t.n {
			return i
		}
	}
	return -1
}

func (t *inputTable) get(name string) string {
	if i := t.at(name); i >= 0 {
		return t.c.Front.Graphs[i]
	}
	return ""
}

func (t *inputTable) set(name, s string) {
	if i := t.at(name); i >= 0 {
		t.c.Front.Graphs[i] = s
	}
}

func (t *inputTable) Entry() string            { return t.get(t.name) }
func (t *inputTable) SetEntry(s string)        { t.set(t.name, s) }
func (t *inputTable) Head() string             { return t.get(jlm.FrontRows) }
func (t *inputTable) SetHead(s string)         { t.set(jlm.FrontRows, s) }
func (t *inputTable) Readout() string          { return t.get(jlm.FrontReadout) }
func (t *inputTable) SetReadout(s string)      { t.set(jlm.FrontReadout, s) }
func (t *inputTable) Video() string            { return t.get(jlm.FrontInputFrames) }
func (t *inputTable) SetVideo(s string)        { t.set(jlm.FrontInputFrames, s) }
func (t *inputTable) Block(j int) string       { return t.c.Blocks.Graph(t.first + j) }
func (t *inputTable) SetBlock(j int, s string) { t.c.Blocks.SetBlock(t.first+j, s) }

// Blocks is how many blocks the input's rows run through.
func (t *inputTable) Blocks() int { return t.n }

// Kept is a function putting back every stored program the input runs as
// it is now.
func (t *inputTable) Kept() func() {
	front, of, gs := slices.Clone(t.c.Front.Graphs), slices.Clone(t.c.Blocks.Of), slices.Clone(t.c.Blocks.Graphs)
	return func() { t.c.Front.Graphs, t.c.Blocks.Of, t.c.Blocks.Graphs = front, of, gs }
}

// spanRange is input tr's blocks: those its rows run through in a prefill,
// or the blocks it runs as forms over their own rows.
func spanRange(s *Instance, tr *rowsEntry) (int, int) {
	if len(tr.chainAt) > 0 {
		lo := s.rowParts[tr.chainAt[0]].block
		return lo, lo + len(tr.chainAt)
	}
	return tr.frame.lo, tr.frame.hi
}

// onDevice says block li runs on a device: placed there, or formed there
// as one form over its own rows.
func onDevice(s *Instance, li int) bool {
	if k := s.formOf(li); k >= 0 {
		return s.rowParts[k].part != nil
	}
	return s.devAt(li)
}

// rangeOn is how many of input tr's blocks a device holds, from its first on:
// the input's seam.
func rangeOn(s *Instance, tr *rowsEntry) int {
	lo, hi := spanRange(s, tr)
	n := 0
	for li := lo; li < hi && onDevice(s, li); li++ {
		n++
	}
	return n
}

// placeRangeOn puts the first n blocks the rows of the input reading k cross
// on the card d
// names name and the rest on the CPU device, the instance attached to d
// with none of its blocks first where it is not: the blocks move as any
// block does (MoveBlocks).
func placeRangeOn(s *Instance, k string, d nn.LayerDevice, name string, n int) error {
	if mt, ok := d.(nn.ModelTier); ok {
		d = mt.ForModel(s.m.Id)
	}
	if s.ldCand != d {
		if err := s.SetDeviceLayers(d, 0); err != nil {
			return err
		}
	}
	tr := inputOf(s, k)
	if tr == nil {
		return fmt.Errorf("the instance runs no input reading %v", k)
	}
	lo, hi := spanRange(s, tr)
	if n > 0 {
		mv, err := s.MoveBlocks(lo, lo+n, name)
		if err != nil {
			return err
		}
		if len(mv.Declined) > 0 {
			return fmt.Errorf("%s declined blocks %v", name, mv.Declined)
		}
	}
	if lo+n < hi {
		if _, err := s.MoveBlocks(lo+n, hi, nn.CPU); err != nil {
			return err
		}
	}
	return nil
}

// chainBlock runs block j of input tr, which runs as one form over its own
// rows, from in into out where it is placed, its tensors w on the CPU
// device.
func chainBlock(tr *rowsEntry, j int, w nn.Tensors, in, out []float32) error {
	g := tr.graphs.Blocks[j]
	return tr.s.runRows(tr.chainAt[j], tr.base+j, g.Values[g.In[0]].Rows, w, nil, out, 0, [][]float32{in})
}

// inCall runs the instance at input tr's geometry, as its prefill runs the
// blocks its rows cross, until the function it returns.
func inCall(s *Instance, tr *rowsEntry) func() {
	s.geo = 1 + tr.i
	return func() { s.geo = 0 }
}
