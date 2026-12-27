package model

import (
	"fmt"
	"image"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
)

// Run is one stated range of the model's block space after the text's:
// the kind of input its entry reads, its first block, its graphs, the
// container's statement of it and the sizes of its blocks.
type Run struct {
	// BlockRun is the container's own record of the run, read as it was
	// written: where its blocks begin, how many, and their sizes. What it
	// reads is its statement's (BlockRun.Decodes), not a field beside it.
	// Nothing here restates it.
	jlm.BlockRun
	// Base is the block its first block sits at in the model's block space,
	// which is RunBase past the run's own First.
	Base   int
	Graphs *RunGraphs
	// Convs are the strided convolutions of its entry, read once at Open
	// (readStridedConvs): what its rows come out of. Empty for a run whose
	// entry strides nothing.
	Convs []StridedConv
}

// Dims is the sizes of the run's blocks, as the container's own record
// states them: derived, never stored a second time.
func (r *Run) Dims() RunDims {
	return RunDims{int(r.Blocks), int(r.NEmbd), int(r.NFFN), int(r.Out)}
}

// otherRunBlocks is the blocks every run past the model's own covers, as the
// container states them: the question "has this model anything besides its
// trunk" asked of the runs rather than of a record named for one kind of
// input, so a run of a kind nothing here knows is counted too.
func otherRunBlocks(c *jlm.File) int {
	n := 0
	for _, in := range c.BlockRuns() {
		if in.Owner == jlm.OwnerOther {
			n += int(in.Blocks)
		}
	}
	return n
}

// runReading is the container's run reading r, and whether one does.
func runReading(c *jlm.File, r jlm.Reads) (jlm.BlockRun, bool) {
	for _, in := range c.BlockRuns() {
		if in.Owner == jlm.OwnerOther && in.Decodes() == r {
			return in, true
		}
	}
	return jlm.BlockRun{}, false
}

// statedReading is the statement of the container's run reading r, nil where
// no run reads it. It asks the container rather than the built runs, so a

// runStating is the first run whose statement f holds, nil where none does:
// what a caller means by "the model's stated run" without naming a section.
func runStating(c *jlm.File) *jlm.Statement {
	for _, in := range c.BlockRuns() {
		if in.Owner == jlm.OwnerOther && in.Stated != nil {
			return in.Stated
		}
	}
	return nil
}

// RunOf is the index of the run reading r, -1 where none does.
func (m *Model) RunOf(r jlm.Reads) int {
	for i := range m.Runs {
		if m.Runs[i].Decodes() == r {
			return i
		}
	}
	return -1
}

// Accepts says whether a run of the model reads r.
func (m *Model) Accepts(r jlm.Reads) bool { return m.RunOf(r) >= 0 }

// RunBase is the first block of the segments' block space: every block
// from it on is a segment's, past every text and prediction block.
func (m *Model) RunBase() int { return m.runBase }

// runAt is the segment block li is one of, nil for a block of none.
func (m *Model) runAt(li int) *Run {
	for i := range m.Runs {
		if sg := &m.Runs[i]; li >= sg.Base && li < sg.Base+len(sg.Graphs.Blocks) {
			return sg
		}
	}
	return nil
}

// RunBaseAt is the first block of the segment block li is one of, which
// names that segment (nn.LayerPlan.Run), and 0 for a block of the
// model's own block space. A block past the segments' base that no stated
// segment covers takes that base: it is of the segments' space, and there is
// no other call it can be of.
func (m *Model) RunBaseAt(li int) int {
	if sg := m.runAt(li); sg != nil {
		return sg.Base
	}
	if li >= m.runBase && m.runBase < len(m.Layers) {
		return m.runBase
	}
	return 0
}

// pixels is the graphs of the segment reading pixels, nil for a model with
// none.
func (m *Model) pixels() *RunGraphs {
	if i := m.RunOf(jlm.ReadsPixels); i >= 0 {
		return m.Runs[i].Graphs
	}
	return nil
}

// ReadsAPromptInput says whether any run of the model is one the prompt's
// inputs go through -- a picture's, a clip's, a denoiser's or a kind nothing
// here knows. It is the question "does running this model's prompt encode
// anything outside a step", asked of the runs rather than of one kind of
// input, so a model carrying a kind this build has never heard of answers
// yes like any other.
func (m *Model) ReadsAPromptInput() bool {
	for i := range m.Runs {
		if m.Runs[i].Use == jlm.UseReads {
			return true
		}
	}
	return false
}

// buildRuns lowers every run of blocks the container states, in the order
// their blocks sit in the array. A run the container holds blocks for but
// states no graphs for is not lowered and is not skipped over: the blocks
// after it begin where they were written.
func (m *Model) buildRuns() error {
	if m.Container == nil {
		return nil
	}
	for _, in := range m.Container.BlockRuns() {
		// Where a run begins is what it states, never how many blocks the
		// runs before it turned out to state graphs for: a run the container
		// holds blocks for and states none of is still in its place.
		if in.Owner != jlm.OwnerOther {
			continue
		}
		if in.Decodes() == jlm.ReadsNothing {
			continue
		}
		at := int(in.First)
		g, err := m.buildRun(in)
		if err != nil {
			return err
		}
		r := Run{BlockRun: in, Base: m.runBase + at, Graphs: g}
		m.Runs = append(m.Runs, r)
		m.Cfg.Runs = append(m.Cfg.Runs, RunConfig(r.Base, g.Rows, r.Dims(), in))
	}
	return nil
}

// buildRun lowers in, its blocks off blocks into the runs' block space,
// verifying each graph against the tensors it binds. Everything the pipelines
// below need of the run comes from the run: its statement, the blocks it
// covers and where they begin.
//
// What the run READS does not select a builder. The statement does: one that
// says how a picture becomes the run's rows (jlm.Statement.Geometry) is lowered
// through that, and one whose rows are handed to it or decoded from a buffer
// whose bounds it states goes through the one generic builder.
func (m *Model) buildRun(in jlm.BlockRun) (*RunGraphs, error) {
	t, at, blocks := in.Stated, int(in.First), int(in.Blocks)
	if t == nil {
		return nil, fmt.Errorf("model: the run of %d blocks at %d states nothing to run: "+
			"convert the model again", blocks, at)
	}
	if err := shortStatement(t, in.Graphs, blocks, at); err != nil {
		return nil, err
	}
	if t.Geometry != nil {
		return m.buildPictureGraphs(in)
	}
	return m.buildStatedGraphs(in, t, blocks, at)
}

// shortStatement is why the statement of a run of blocks at at says too
// little, or too much, to be built from, nil when it says enough. It reads
// the statement alone, so a container is held to it without a model.
//
// A statement that says two things is refused rather than silently taking
// one: a geometry with a readout took the picture's path and never built
// that readout. A statement that says how its blocks run and not what they
// run over is refused too: its input became no rows, and that reached the
// caller as a run writing none. A stepped run's rows are the frames its
// request names (Statement.Asks), so it states them.
func shortStatement(t *jlm.Statement, gs *jlm.BlockGraphs, blocks, at int) error {
	switch {
	case t.Geometry != nil && gs.Readout() != "":
		return fmt.Errorf("model: the run of %d blocks at %d states both a picture's geometry and a "+
			"readout, and runs one or the other: convert the model again", blocks, at)
	case t.Hop != 0 && t.MostSamples == 0:
		return fmt.Errorf("model: the run of %d blocks at %d frames its input every %d and bounds it "+
			"at none: convert the model again", blocks, at, t.Hop)
	case t.Geometry == nil && len(t.Chain) != 0 && t.Hop == 0 && t.Asks == nil:
		return fmt.Errorf("model: the run of %d blocks at %d chains %d block(s) over the rows its "+
			"input brings and states no geometry, no framing and no request, so the input becomes "+
			"no rows: convert the model again", blocks, at, len(t.Chain))
	}
	return nil
}

// BuildRun lowers the run reading r, for a caller that has the kind and not
// the run.
func (m *Model) BuildRun(r jlm.Reads, off int) (*RunGraphs, error) {
	for _, in := range m.Container.BlockRuns() {
		if in.Owner == jlm.OwnerOther && in.Decodes() == r {
			return m.buildRun(in)
		}
	}
	return nil, fmt.Errorf("model: no run reads %v", r)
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
	// Sources is how many sources the input carries -- two for a pair of
	// frames read as one input, one for everything else. A reader asks this
	// instead of asking what KIND of input it is: the input states it.
	Sources int
}

// InputSource is an input as the API handed it, and the boundary decoder
// that turns it into the words a segment's entry reads.
type InputSource interface {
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

func (p *PictureInput) Shape() InputShape {
	b := p.Img.Bounds()
	return InputShape{W: b.Dx(), H: b.Dy(), Last: p.Last, Sources: 1}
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

func (p *PairInput) Shape() InputShape { return InputShape{W: p.W, H: p.H, Sources: 2} }

func (p *PairInput) Decode(sc *InputScratch) error {
	words, pl, pl1, off, err := PairWords(p.First, p.Second, &sc.pad, &sc.ent, &sc.ent2)
	if err != nil {
		return err
	}
	sc.Words, sc.Layout, sc.Second, sc.SecondAt, sc.Px = words, pl, pl1, off, PairKey(pl.Px, pl1.Px)
	return nil
}

func (c *Clip) Shape() InputShape { return InputShape{W: c.Frames(), Sources: 1} }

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
