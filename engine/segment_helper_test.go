package engine

import (
	"image"

	"github.com/jitllm/jitllm/model"
)

// segOf is the model's segment reading inputs of kind k, nil for none.
func segOf(m *model.Model, k model.InputKind) *model.Segment {
	if i := m.SegmentOf(k); i >= 0 {
		return &m.Segments[i]
	}
	return nil
}

func graphsOf(m *model.Model, k model.InputKind) *model.SegmentGraphs {
	if sg := segOf(m, k); sg != nil {
		return sg.Graphs
	}
	return nil
}

func pixelSeg(m *model.Model) *model.Segment          { return segOf(m, model.InputPixels) }
func pixelGraphs(m *model.Model) *model.SegmentGraphs { return graphsOf(m, model.InputPixels) }
func pcmGraphs(m *model.Model) *model.SegmentGraphs   { return graphsOf(m, model.InputPCM) }
func rowsGraphs(m *model.Model) *model.SegmentGraphs  { return graphsOf(m, model.InputRows) }

// runOf is the instance's run of the segment reading inputs of kind k, nil
// for none.
func runOf(s *Instance, k model.InputKind) *segmentRun {
	if i := s.m.SegmentOf(k); i >= 0 && i < len(s.encoders) {
		return s.encoders[i].run
	}
	return nil
}

// readyOf is why the instance cannot run the segment reading inputs of kind
// k, nil when it can.
func readyOf(s *Instance, k model.InputKind) error {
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
// (segmentRun.buffers): a warm encode's allocations are the engine's.
type inputEncoder struct {
	s         *Instance
	pic       model.PictureInput
	dst, deep []float32
}

// picture is img's rows and its taps' rows, the encoder's until its next
// encode.
func (e *inputEncoder) picture(img image.Image) ([]float32, []float32, error) {
	i, err := e.s.readyFor(model.InputPixels)
	if err != nil {
		return nil, nil, err
	}
	tr := e.s.encoders[i].run
	b := img.Bounds()
	if _, err := tr.squares.Of(tr.seg.Graphs, b.Dx(), b.Dy()); err != nil {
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
	seg := &e.s.m.Segments[in.Seg]
	n := in.Rows * seg.Dims.Out
	k := 0
	if seg.Graphs != nil {
		k = len(seg.Graphs.Taps) * n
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
func decodePicture(tr *segmentRun, img image.Image) ([]uint32, model.PictureLayout, error) {
	if err := (&model.PictureInput{Img: img}).Decode(&tr.in); err != nil {
		return nil, model.PictureLayout{}, err
	}
	return tr.in.Words, tr.in.Layout, nil
}
