package engine

import (
	"fmt"
	"image"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// segOf is the model's segment reading inputs of kind k, nil for none.
func segOf(m *model.Model, k jlm.Reads) *model.Run {
	if i := m.RunOf(k); i >= 0 {
		return &m.Runs[i]
	}
	return nil
}

func graphsOf(m *model.Model, k jlm.Reads) *model.RunGraphs {
	if sg := segOf(m, k); sg != nil {
		return sg.Graphs
	}
	return nil
}

// What a run IS, asked of the run: the statement it carries and the counts
// beside it. Until version 36 these came from a record named for one kind of
// input; a container holds no such record now, and a test that reads one
// reads nil.
func statedOf(m *model.Model, k jlm.Reads) *jlm.Statement {
	if sg := segOf(m, k); sg != nil {
		return sg.Stated
	}
	return nil
}

func blocksOf(m *model.Model, k jlm.Reads) uint32 {
	if sg := segOf(m, k); sg != nil {
		return sg.Blocks
	}
	return 0
}

func embdOf(m *model.Model, k jlm.Reads) uint32 {
	if sg := segOf(m, k); sg != nil {
		return sg.NEmbd
	}
	return 0
}

func outOf(m *model.Model, k jlm.Reads) uint32 {
	if sg := segOf(m, k); sg != nil {
		return sg.Out
	}
	return 0
}

// pixelSquare is the fixed square a picture's entry is formed for, in
// pixels: the patches across it times the patch, both of which the run's
// graphs hold.
func pixelSquare(m *model.Model) uint32 {
	tg := pixelGraphs(m)
	if tg == nil {
		return 0
	}
	return uint32(tg.Side * tg.Patch)
}

func pixelSeg(m *model.Model) *model.Run          { return segOf(m, jlm.ReadsPixels) }
func pixelGraphs(m *model.Model) *model.RunGraphs { return graphsOf(m, jlm.ReadsPixels) }
func pcmGraphs(m *model.Model) *model.RunGraphs   { return graphsOf(m, jlm.ReadsSamples) }
func rowsGraphs(m *model.Model) *model.RunGraphs  { return graphsOf(m, jlm.ReadsRows) }

// runOf is the instance's run of the segment reading inputs of kind k, nil
// for none.
func runOf(s *Instance, k jlm.Reads) *runState {
	if i := s.m.RunOf(k); i >= 0 && i < len(s.encoders) {
		return s.encoders[i].run
	}
	return nil
}

// readyOf is why the instance cannot run the segment reading inputs of kind
// k, nil when it can.
func readyOf(s *Instance, k jlm.Reads) error {
	_, err := s.readyFor(k)
	return err
}

// testEncodePicture is img's rows through the instance's segment reading
// pixels (Instance.Encode), into buffers of their own.
func testEncodePicture(s *Instance, img image.Image) ([]float32, error) {
	rows, _, err := testEncodePictureTaps(s, img)
	return rows, err
}

// testEncodePictureTaps is testEncodePicture and the picture's taps' rows,
// [taps][rows][width].
func testEncodePictureTaps(s *Instance, img image.Image) ([]float32, []float32, error) {
	return (&inputEncoder{s: s}).picture(img)
}

// testEncodeClip is clip's rows through the instance's segment reading PCM
// (Instance.Encode), into a buffer of its own.
func testEncodeClip(s *Instance, clip model.Clip) ([]float32, error) {
	sp, err := s.m.ClipSpan(clip)
	if err != nil {
		return nil, err
	}
	rows, _, err := (&inputEncoder{s: s}).encode(*sp.Input)
	return rows, err
}

// inputEncoder encodes inputs through an instance's segments into buffers
// it keeps from one encode to the next, as the prefill keeps its own
// (runState.buffers): a warm encode's allocations are the engine's.
type inputEncoder struct {
	s         *Instance
	pic       model.PictureInput
	dst, deep []float32
}

// picture is img's rows and its taps' rows, the encoder's until its next
// encode.
func (e *inputEncoder) picture(img image.Image) ([]float32, []float32, error) {
	i, err := e.s.readyFor(jlm.ReadsPixels)
	if err != nil {
		return nil, nil, err
	}
	tr := e.s.encoders[i].run
	b := img.Bounds()
	if _, err := tr.squares.Of(tr.run.Graphs, b.Dx(), b.Dy()); err != nil {
		return nil, nil, err
	}
	rows, err := tr.squares.Rows()
	if err != nil {
		return nil, nil, err
	}
	e.pic = model.PictureInput{Img: img}
	return e.encode(model.Input{Seg: i, Src: &e.pic, Rows: rows})
}

// encode is in's rows and its taps' rows, the encoder's until its next
// encode.
func (e *inputEncoder) encode(in model.Input) ([]float32, []float32, error) {
	if err := e.s.ready(in.Seg); err != nil {
		return nil, nil, err
	}
	run := &e.s.m.Runs[in.Seg]
	n := in.Rows * run.Dims().Out
	k := 0
	if run.Graphs != nil {
		k = len(run.Graphs.Taps) * n
	}
	if cap(e.dst) < n {
		e.dst = make([]float32, n)
	}
	if cap(e.deep) < k {
		e.deep = make([]float32, k)
	}
	if err := e.s.Encode(in, e.dst[:n], e.deep[:k]); err != nil {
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

// inRows is the rows an input span's segment writes, 0 for any other span.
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

// decodePicture is img's words and layout in tr's scratch.
func decodePicture(tr *runState, img image.Image) ([]uint32, model.PictureLayout, error) {
	if err := (&model.PictureInput{Img: img}).Decode(&tr.in); err != nil {
		return nil, model.PictureLayout{}, err
	}
	return tr.in.Words, tr.in.Layout, nil
}

// statedRun is the statement the run reading r carries on a source being
// restated, nil where it states none; runBlocksSet puts the blocks that run
// covers back. A restate reaches the runs, since the record it used to reach
// is not written from version 36 on.
func statedRun(s *jlm.Source, r jlm.Reads) *jlm.Statement {
	if s.Config == nil {
		return nil
	}
	for i := range s.Config.Runs {
		if s.Config.Runs[i].Use == jlm.UseReads && s.Config.Runs[i].Decodes() == r {
			return s.Config.Runs[i].Stated
		}
	}
	return nil
}

func runBlocksSet(s *jlm.Source, r jlm.Reads, n uint32) {
	if s.Config == nil {
		return
	}
	for i := range s.Config.Runs {
		if s.Config.Runs[i].Use == jlm.UseReads && s.Config.Runs[i].Decodes() == r {
			s.Config.Runs[i].Blocks = n
		}
	}
}

// tableOf is the one table of graphs the run reading k carries: every program
// it runs -- its entry, its head, its readout, a video's own entry, its
// blocks' graphs and its taps'.
func tableOf(m *model.Model, k jlm.Reads) *jlm.BlockGraphs {
	if sg := segOf(m, k); sg != nil {
		return sg.BlockRun.Graphs
	}
	return nil
}

// runBlockGraphSet states the program the run's jth block runs, in that run's
// one table: a restatement that builds a block's ops has to put them where a
// reader looks for them, which is the run's table and not the chain record.
func runBlockGraphSet(s *jlm.Source, r jlm.Reads, j int, enc string) {
	if s.Config == nil {
		return
	}
	for i := range s.Config.Runs {
		run := &s.Config.Runs[i]
		if run.Use != jlm.UseReads || run.Decodes() != r {
			continue
		}
		if run.Graphs == nil {
			run.Graphs = &jlm.BlockGraphs{}
		}
		run.Graphs.SetBlock(j, enc)
	}
}

// runBlocks is run tr's blocks: its call's, or the blocks it runs as forms
// over their own rows.
func runBlocks(s *Instance, tr *runState) (int, int) {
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

// runOn is how many of run tr's blocks a device holds, from its first on:
// the run's seam.
func runOn(s *Instance, tr *runState) int {
	lo, hi := runBlocks(s, tr)
	n := 0
	for li := lo; li < hi && onDevice(s, li); li++ {
		n++
	}
	return n
}

// placeRunOn puts the first n blocks of the run reading k on the card d
// names name and the rest on the CPU device, the instance attached to d
// with none of its blocks first where it is not: the blocks move as any
// block does (MoveBlocks).
func placeRunOn(s *Instance, k jlm.Reads, d nn.LayerDevice, name string, n int) error {
	if mt, ok := d.(nn.ModelTier); ok {
		d = mt.ForModel(s.m.Id)
	}
	if s.ldCand != d {
		if err := s.SetDeviceLayers(d, 0); err != nil {
			return err
		}
	}
	tr := runOf(s, k)
	if tr == nil {
		return fmt.Errorf("the instance runs no run reading %v", k)
	}
	lo, hi := runBlocks(s, tr)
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

// chainBlock runs block j of run tr, which runs as one form over its own
// rows, from in into out where it is placed, its tensors w on the CPU
// device.
func chainBlock(tr *runState, j int, w nn.Tensors, in, out []float32) error {
	g := tr.run.Graphs.Blocks[j]
	return tr.inst.runRows(tr, tr.chainAt[j], tr.base+j, g.Values[g.In[0]].Rows, w, nil, out, 0, [][]float32{in})
}

// inCall runs the instance in run tr's call until the function it returns.
func inCall(s *Instance, tr *runState) func() {
	s.enterCall(tr)
	return func() { s.leaveCall(tr) }
}
