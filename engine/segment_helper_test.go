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

func graphsOf(m *model.Model, k model.InputKind) *model.TowerGraphs {
	if sg := segOf(m, k); sg != nil {
		return sg.Graphs
	}
	return nil
}

func pixelSeg(m *model.Model) *model.Segment        { return segOf(m, model.InputPixels) }
func pixelGraphs(m *model.Model) *model.TowerGraphs { return graphsOf(m, model.InputPixels) }
func pcmGraphs(m *model.Model) *model.TowerGraphs   { return graphsOf(m, model.InputPCM) }
func rowsGraphs(m *model.Model) *model.TowerGraphs  { return graphsOf(m, model.InputRows) }

// runOf is the instance's run of the segment reading inputs of kind k, nil
// for none.
func runOf(s *Instance, k model.InputKind) *towerRun {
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
	i, err := s.readyFor(model.InputPixels)
	if err != nil {
		return nil, nil, err
	}
	tr := s.encoders[i].run
	b := img.Bounds()
	if _, err := tr.squares.Of(tr.seg.Graphs, b.Dx(), b.Dy()); err != nil {
		return nil, nil, err
	}
	rows, err := tr.squares.Rows()
	if err != nil {
		return nil, nil, err
	}
	n := rows * tr.seg.Dims.Out
	dst, deep := make([]float32, n), make([]float32, len(tr.seg.Graphs.Taps)*n)
	if err := s.Encode(model.Input{Seg: i, Src: &model.PictureInput{Img: img}, Rows: rows}, dst, deep); err != nil {
		return nil, nil, err
	}
	return dst, deep, nil
}

// testEncodeClip is clip's rows through the instance's segment reading PCM
// (Instance.Encode), into a buffer of their own.
func testEncodeClip(s *Instance, clip model.Clip) ([]float32, error) {
	sp, err := s.m.ClipSpan(clip)
	if err != nil {
		return nil, err
	}
	i, err := s.readyFor(model.InputPCM)
	if err != nil {
		return nil, err
	}
	dst := make([]float32, sp.Input.Rows*s.m.Segments[i].Dims.Out)
	if err := s.Encode(*sp.Input, dst, nil); err != nil {
		return nil, err
	}
	return dst, nil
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
func decodePicture(tr *towerRun, img image.Image) ([]uint32, model.PictureLayout, error) {
	if err := (&model.PictureInput{Img: img}).Decode(&tr.in); err != nil {
		return nil, model.PictureLayout{}, err
	}
	return tr.in.Words, tr.in.Layout, nil
}
