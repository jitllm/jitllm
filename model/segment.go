package model

import (
	"fmt"
	"image"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
)

// InputKind is what a segment's entry reads: the kind of input a prompt
// hands the segment that runs it.
type InputKind uint8

const (
	InputNone InputKind = iota
	// InputPixels is a picture's samples.
	InputPixels
	// InputPixelPair is two frames of a video read as one square, by a
	// segment reading pixels that states a video (jlm.Video).
	InputPixelPair
	// InputPCM is a clip's samples as its container stores them.
	InputPCM
	// InputRows is a request's own rows: a denoiser's step input.
	InputRows
	InputKinds
)

func (k InputKind) String() string {
	switch k {
	case InputPixels:
		return "pixels"
	case InputPixelPair:
		return "pixel pairs"
	case InputPCM:
		return "PCM"
	case InputRows:
		return "rows"
	}
	return fmt.Sprintf("input kind %d", uint8(k))
}

// Segment is one stated range of the model's block space after the text's:
// the kind of input its entry reads, its first block, its graphs, the
// container's statement of it and the sizes of its blocks.
type Segment struct {
	Input  InputKind
	Base   int
	Graphs *TowerGraphs
	Stated *jlm.Tower
	Dims   SegmentDims
}

// Accepts says whether the segment reads inputs of kind k.
func (sg *Segment) Accepts(k InputKind) bool {
	return k == sg.Input || k == InputPixelPair && sg.Input == InputPixels && sg.Graphs != nil && sg.Graphs.Video != nil
}

// SegmentOf is the index of the segment reading inputs of kind k, -1 where
// none does.
func (m *Model) SegmentOf(k InputKind) int {
	for i := range m.Segments {
		if m.Segments[i].Accepts(k) {
			return i
		}
	}
	return -1
}

// Accepts says whether a segment of the model reads inputs of kind k.
func (m *Model) Accepts(k InputKind) bool { return m.SegmentOf(k) >= 0 }

// SegmentBase is the first block of the segments' block space: every block
// from it on is a segment's, past every text and prediction block.
func (m *Model) SegmentBase() int { return m.segBase }

// segmentAt is the segment block li is one of, nil for a block of none.
func (m *Model) segmentAt(li int) *Segment {
	for i := range m.Segments {
		if sg := &m.Segments[i]; li >= sg.Base && li < sg.Base+len(sg.Graphs.Blocks) {
			return sg
		}
	}
	return nil
}

// SegmentBaseAt is the first block of the segment block li is one of, which
// names that segment (nn.LayerPlan.Segment), and 0 for a block of the
// model's own block space. A block past the segments' base that no stated
// segment covers takes that base: it is of the segments' space, and there is
// no other call it can be of.
func (m *Model) SegmentBaseAt(li int) int {
	if sg := m.segmentAt(li); sg != nil {
		return sg.Base
	}
	if li >= m.segBase && m.segBase < len(m.Layers) {
		return m.segBase
	}
	return 0
}

// pixels is the graphs of the segment reading pixels, nil for a model with
// none.
func (m *Model) pixels() *TowerGraphs {
	if i := m.SegmentOf(InputPixels); i >= 0 {
		return m.Segments[i].Graphs
	}
	return nil
}

// buildSegments lowers every segment the container states, in the order
// their blocks follow each other in the block space.
func (m *Model) buildSegments() error {
	at := 0
	for k := InputPixels; k < InputKinds; k++ {
		sg, n, err := m.buildSegment(k, at)
		if err != nil {
			return err
		}
		if sg != nil {
			m.Segments = append(m.Segments, *sg)
		}
		at += n
	}
	return nil
}

// buildSegment is the segment reading inputs of kind k, its blocks off
// blocks into the segments' block space, and the blocks the container holds
// for it; nil where the container states none.
func (m *Model) buildSegment(k InputKind, off int) (*Segment, int, error) {
	v := m.Container.Vision()
	if v == nil {
		return nil, 0, nil
	}
	var n int
	var d SegmentDims
	var t *jlm.Tower
	switch k {
	case InputPixels:
		n = int(v.NLayer)
		if v.Tower == nil && v.Motion != nil {
			return nil, n, nil
		}
		d, t = SegmentDims{int(v.NLayer), int(v.NEmbd), int(v.NFFN), int(v.ProjDim)}, v.Tower
	case InputPCM:
		a := v.Audio
		if a == nil {
			return nil, 0, nil
		}
		n = int(a.NLayer)
		if a.Tower == nil || v.Tower == nil && v.Motion != nil {
			return nil, n, nil
		}
		d, t = SegmentDims{int(a.NLayer), int(a.NEmbd), int(a.NFFN), int(a.ProjDim)}, a.Tower
	case InputRows:
		mo := v.Motion
		if mo == nil {
			return nil, 0, nil
		}
		n = mo.MotionBlocks()
		d, t = SegmentDims{int(mo.NLayer), int(mo.NEmbd), int(mo.NFFN), int(mo.Dim)}, mo.Tower
	default:
		return nil, 0, nil
	}
	g, err := m.BuildSegment(k, off)
	if err != nil {
		return nil, 0, err
	}
	return &Segment{Input: k, Base: m.segBase + off, Graphs: g, Stated: t, Dims: d}, n, nil
}

// BuildSegment lowers the container's stated segment reading inputs of kind
// k, its blocks off blocks into the segments' block space, verifying each
// graph against the tensors it binds.
func (m *Model) BuildSegment(k InputKind, off int) (*TowerGraphs, error) {
	switch k {
	case InputPixels:
		return m.buildPixelGraphs()
	case InputPCM:
		return m.buildPCMGraphs(off)
	case InputRows:
		return m.buildRowsGraphs(off)
	}
	return nil, fmt.Errorf("model: no segment reads %v", k)
}

// Input is one input of a prompt as a span holds it: the segment that runs
// it, its source and the rows the segment writes for it.
type Input struct {
	Seg  int
	Src  InputSource
	Rows int
}

// InputShape is an input's size as a segment's geometry reads it: a
// picture's sides, or a pair's frames' as both are resized; Last says the
// picture is read as its geometry's last square alone (a video's frame read
// whole, jlm.Video.AsPictures).
type InputShape struct {
	W, H int
	Last bool
}

// InputSource is an input as the API handed it, and the boundary decoder
// that turns it into the words a segment's entry reads.
type InputSource interface {
	Kind() InputKind
	Shape() InputShape
	// Decode writes the input's words and their layout into sc, over its
	// buffers: a warm decode allocates nothing.
	Decode(sc *InputScratch) error
}

// InputScratch is a decoded input: its words, as the step's picture table
// holds them, laid out as Layout (a pair's second frame as Second, SecondAt
// words on), Px their sample format's key. Rate and MaxSamples are what the
// segment resamples a clip to and reads of it, which the caller sets, and
// Samples the samples a clip made at that rate. The buffers are kept from
// one input to the next.
type InputScratch struct {
	Words            []uint32
	Layout, Second   PictureLayout
	SecondAt         int
	Px               uint8
	Rate, MaxSamples int
	Samples          int
	pad              []uint32
	ent, ent2        [4 * 256]byte
	sound            []uint32
	swr              composer.SWR
	mix              []float32
	mixOf            [2]uint64
}

// PictureInput is a picture as a prompt's input; Last reads it as its last
// square alone.
type PictureInput struct {
	Img  image.Image
	Last bool
}

func (p *PictureInput) Kind() InputKind { return InputPixels }

func (p *PictureInput) Shape() InputShape {
	b := p.Img.Bounds()
	return InputShape{W: b.Dx(), H: b.Dy(), Last: p.Last}
}

func (p *PictureInput) Decode(sc *InputScratch) error {
	words, pl, err := PictureWords(p.Img, &sc.pad, &sc.ent)
	if err != nil {
		return err
	}
	sc.Words, sc.Layout, sc.Px = words, pl, pl.Px
	return nil
}

// PairInput is two frames of a video as one input, both resized to W x H.
type PairInput struct {
	First, Second image.Image
	W, H          int
}

func (p *PairInput) Kind() InputKind { return InputPixelPair }

func (p *PairInput) Shape() InputShape { return InputShape{W: p.W, H: p.H} }

func (p *PairInput) Decode(sc *InputScratch) error {
	words, pl, pl1, off, err := PairWords(p.First, p.Second, &sc.pad, &sc.ent, &sc.ent2)
	if err != nil {
		return err
	}
	sc.Words, sc.Layout, sc.Second, sc.SecondAt, sc.Px = words, pl, pl1, off, PairKey(pl.Px, pl1.Px)
	return nil
}

func (c *Clip) Kind() InputKind { return InputPCM }

func (c *Clip) Shape() InputShape { return InputShape{W: c.Frames()} }

// Decode is the clip's PCM as it lies and its plan as the step's picture
// table (composer.SoundTable): mixed to mono and resampled to sc.Rate as
// ffmpeg does, cut to sc.MaxSamples.
func (c *Clip) Decode(sc *InputScratch) error {
	if composer.SoundBytes(c.Format) == 0 || c.Frames() == 0 {
		return fmt.Errorf("model: a clip of sample format %d and %d frames", c.Format, c.Frames())
	}
	if sc.swr.In != c.Rate || sc.swr.Out != sc.Rate {
		swr, err := composer.NewSWR(c.Rate, sc.Rate)
		if err != nil {
			return err
		}
		sc.swr = swr
	}
	if sc.mixOf != [2]uint64{uint64(c.Channels), c.Mask} {
		mix, err := composer.MonoMix(c.Channels, c.Mask)
		if err != nil {
			return err
		}
		sc.mix, sc.mixOf = mix, [2]uint64{uint64(c.Channels), c.Mask}
	}
	if sc.swr.Taps*c.Channels > composer.SoundTapsMax {
		return fmt.Errorf("model: a clip of %d channel(s) at %d Hz resamples through %d taps of each, past the sound op's %d",
			c.Channels, c.Rate, sc.swr.Taps, composer.SoundTapsMax)
	}
	sc.sound, sc.Samples = composer.SoundTable(sc.sound, c.PCM, c.Channels, c.Frames(), sc.mix, sc.swr, sc.MaxSamples)
	sc.Words, sc.Px = sc.sound, c.Format
	return nil
}
