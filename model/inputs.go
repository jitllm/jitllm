package model

import (
	"fmt"
	"image"
	"slices"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// The model's inputs as the container's front table states them: each input
// program (jlm.FrontInputPixels and its kind) begins with the op stating what
// it reads and ends with the op naming the block its rows enter; the programs
// over the rows the blocks after it leave -- the rows written into the
// prompt, a readout, taps -- name the blocks they read. Open reads the edges
// off those ops and lowers each input with the programs reading its rows.

// fed is one input as Open reads it off the front table: its input op's and
// its programs' output ops' facts, the programs as stored, the blocks its
// rows run through and their records.
type fed struct {
	name                     string
	in                       graph.Input
	enter, rowsAt, readoutAt graph.Output
	entry, frames            string
	rows, readout            string
	taps                     []string
	tapFrom, tapInto         []int
	first, n                 int
	geom                     jlm.Geom
	rope                     jlm.StatedRope
	whole                    []int
	chain                    []jlm.Geom
}

// stored is a front program's statement ops: the op stating its input, nil
// for a program reading blocks' rows, and the op stating where its rows go.
func stored(enc string) (in, out *graph.Op, err error) {
	g, err := graph.DecodeUnverified([]byte(enc), -1)
	if err != nil {
		return nil, nil, err
	}
	if err := graph.ProgramValid(g); err != nil {
		return nil, nil, err
	}
	if g.WriteOp() == nil {
		return nil, nil, fmt.Errorf("it states no place its rows go: convert the model again")
	}
	return g.InputOp(), g.WriteOp(), nil
}

// feds is every input the front table states, with the programs over the
// rows of the blocks each feeds, in the order their blocks follow the token
// blocks.
func feds(c *jlm.File) ([]fed, error) {
	cfg := c.Config()
	front := &cfg.Front
	blocks, hist := len(cfg.Geoms), cfg.HistoryBlocks()
	var out []fed
	for i, name := range front.Names {
		switch name {
		case jlm.FrontInputPixels, jlm.FrontInputSamples, jlm.FrontInputRows:
		default:
			continue
		}
		in, w, err := stored(front.Graphs[i])
		if err != nil {
			return nil, fmt.Errorf("model: the %s program: %w", name, err)
		}
		wo := w.Attr.Out()
		if in == nil || wo.To != graph.WriteBlock || wo.Of < hist || wo.Of >= blocks {
			return nil, fmt.Errorf("model: the %s program reads nothing a request brings or enters no block past the %d that keep a history",
				name, hist)
		}
		out = append(out, fed{name: name, in: in.Attr.In(), enter: wo, entry: front.Graphs[i], first: wo.Of})
	}
	slices.SortFunc(out, func(a, b fed) int { return a.first - b.first })
	for k := range out {
		end := blocks
		if k+1 < len(out) {
			end = out[k+1].first
		}
		f := &out[k]
		if f.n = end - f.first; f.n <= 0 {
			return nil, fmt.Errorf("model: two input programs enter block %d", f.first)
		}
		f.geom = cfg.Geoms[f.first]
		if f.geom.Rotary > 0 {
			f.rope = cfg.Rotaries[f.geom.Rotary-1]
		}
		for j := range f.n {
			g := cfg.Geoms[f.first+j]
			if g.Whole {
				f.whole = append(f.whole, j)
			}
			if g.Rows > 0 {
				f.chain = append(f.chain, g)
			}
		}
		if len(f.chain) != 0 && len(f.chain) != f.n {
			return nil, fmt.Errorf("model: %d of the %d blocks entered at block %d run programs of their own", len(f.chain), f.n, f.first)
		}
	}
	at := func(b int) *fed {
		for k := range out {
			if b >= out[k].first && b < out[k].first+out[k].n {
				return &out[k]
			}
		}
		return nil
	}
	for i, name := range front.Names {
		switch name {
		case jlm.FrontInputFrames, jlm.FrontRows, jlm.FrontReadout, jlm.FrontTap:
		default:
			continue
		}
		_, w, err := stored(front.Graphs[i])
		if err != nil {
			return nil, fmt.Errorf("model: the %s program: %w", name, err)
		}
		a := w.Attr.Out()
		read := a.Of
		if len(a.From) > 0 {
			read = int(a.From[0])
		}
		f := at(read)
		if f == nil {
			return nil, fmt.Errorf("model: the %s program reads block %d, past which no input's rows run", name, read)
		}
		enc := front.Graphs[i]
		switch name {
		case jlm.FrontInputFrames:
			if read != f.first || f.frames != "" {
				return nil, fmt.Errorf("model: a video's frames enter block %d, where no picture's do", read)
			}
			f.frames = enc
		case jlm.FrontRows:
			if f.rows != "" {
				return nil, fmt.Errorf("model: two programs write the rows of the input entering block %d", f.first)
			}
			f.rows, f.rowsAt = enc, a
		case jlm.FrontReadout:
			if f.readout != "" {
				return nil, fmt.Errorf("model: two programs read out the input entering block %d", f.first)
			}
			f.readout, f.readoutAt = enc, a
		case jlm.FrontTap:
			f.taps, f.tapFrom, f.tapInto = append(f.taps, enc), append(f.tapFrom, read), append(f.tapInto, a.Of)
		}
	}
	return out, nil
}

// headFrom is the blocks besides the last whose rows f's rows program reads,
// counted from f's first, jlm.ChainBounds naming itself.
func (f *fed) headFrom() []int32 {
	if len(f.rowsAt.From) < 2 {
		return nil
	}
	return f.local(f.rowsAt.From[1:])
}

// local is from, blocks of the one block space, counted from f's first.
func (f *fed) local(from []int32) []int32 {
	out := make([]int32, len(from))
	for i, b := range from {
		out[i] = b
		if b != jlm.ChainBounds {
			out[i] = b - int32(f.first)
		}
	}
	return out
}

// InputOf is the index in Inputs of the input program named name
// (jlm.FrontInputPixels and its kind), -1 where the model states none.
func (m *Model) InputOf(name string) int {
	for i, in := range m.Inputs {
		if in.Reads == name {
			return i
		}
	}
	return -1
}

// Accepts says whether the model states an input program named name.
func (m *Model) Accepts(name string) bool { return m.InputOf(name) >= 0 }

// HistoryBlocks is how many blocks keep a history, the blocks a token's
// rows run through; every block from it on runs over the rows an input
// brings.
func (m *Model) HistoryBlocks() int { return m.history }

// inputAt is the input whose rows block li runs over, nil for a block that
// keeps a history.
func (m *Model) inputAt(li int) *InputGraphs {
	for _, in := range m.Inputs {
		if li >= in.First && li < in.First+in.NBlocks {
			return in
		}
	}
	return nil
}

// EntersAt is the block the rows block li runs over enter by
// (nn.LayerPlan.Enters), 0 for a block that keeps a history.
func (m *Model) EntersAt(li int) int {
	if in := m.inputAt(li); in != nil {
		return in.First
	}
	return 0
}

// pixels is the lowered picture input, nil for a model with none.
func (m *Model) pixels() *InputGraphs {
	if i := m.InputOf(jlm.FrontInputPixels); i >= 0 {
		return m.Inputs[i]
	}
	return nil
}

// promptSpan is how a picture's rows stand in a prompt, the zero span for
// a model reading no pictures.
func (m *Model) promptSpan() jlm.PromptSpan {
	if tg := m.pixels(); tg != nil {
		return tg.Prompt
	}
	return jlm.PromptSpan{}
}

// ReadsAPromptInput says whether the model states any input program: a
// picture's, a clip's, a denoiser's or a kind nothing here knows.
func (m *Model) ReadsAPromptInput() bool { return len(m.Inputs) > 0 }

// buildInputs lowers every input the front table states, in the order their
// blocks follow the token blocks, each with its config (Config.Inputs).
func (m *Model) buildInputs() error {
	if m.Container == nil {
		return nil
	}
	fs, err := feds(m.Container)
	if err != nil {
		return err
	}
	for k := range fs {
		g, err := m.buildInput(&fs[k])
		if err != nil {
			return err
		}
		m.Inputs = append(m.Inputs, g)
		m.Cfg.Inputs = append(m.Cfg.Inputs, inputConfig(&fs[k], g))
	}
	return nil
}

// BuildInput lowers the input program named name again, for a caller that
// has the name and not the input.
func (m *Model) BuildInput(name string) (*InputGraphs, error) {
	fs, err := feds(m.Container)
	if err != nil {
		return nil, err
	}
	for k := range fs {
		if fs[k].name == name {
			return m.buildInput(&fs[k])
		}
	}
	return nil, fmt.Errorf("model: no input program is %s", name)
}

// buildInput lowers f, verifying each graph against the tensors it binds. An
// input op stating how a picture becomes squares selects the picture's
// lowering; every other input goes through the one generic one.
func (m *Model) buildInput(f *fed) (*InputGraphs, error) {
	if err := shortInput(f); err != nil {
		return nil, err
	}
	var g *InputGraphs
	var err error
	if f.in.Geometry != nil {
		g, err = m.buildPictureGraphs(f)
	} else {
		g, err = m.buildStatedGraphs(f)
	}
	if err != nil {
		return nil, err
	}
	g.Reads, g.First, g.NBlocks, g.NEmbd = f.name, f.first, f.n, int(f.geom.NEmbd)
	g.Rate, g.Hop, g.MostSamples, g.EntryDrop = f.in.Rate, f.in.Hop, f.in.MostSamples, f.in.EntryDrop
	g.Asks, g.CondWidth, g.CondRows = f.in.Asks, f.in.CondWidth, f.in.CondRows
	g.RowParts, g.ReadoutRows = f.readoutAt.RowParts, f.readoutAt.ReadoutRows
	g.Rotary = inputRotary(f)
	if f.rowsAt.Prompt != nil {
		g.Prompt = *f.rowsAt.Prompt
	}
	if g.Head != nil {
		g.Width = g.Head.Values[g.Head.Out[0]].Width
	}
	if g.Convs, err = stridedConvs(f.entry); err != nil {
		return nil, fmt.Errorf("model: the input entering block %d: %w", f.first, err)
	}
	return g, nil
}

// shortInput is why what f states is too little, or too much, to be built
// from, nil when it says enough. A statement that says two things is refused
// rather than silently taking one, and one that says how its blocks run and
// not what they run over became no rows.
func shortInput(f *fed) error {
	switch {
	case f.in.Geometry != nil && f.readout != "":
		return fmt.Errorf("model: the input entering block %d states both a picture's geometry and a "+
			"readout, and runs one or the other: convert the model again", f.first)
	case f.in.Hop != 0 && f.in.MostSamples == 0:
		return fmt.Errorf("model: the input entering block %d frames its samples every %d and bounds them "+
			"at none: convert the model again", f.first, f.in.Hop)
	case f.in.Geometry == nil && len(f.chain) != 0 && f.in.Hop == 0 && f.in.Asks == nil:
		return fmt.Errorf("model: the input entering block %d chains %d block(s) over the rows it "+
			"brings and states no geometry, no framing and no request, so it becomes no rows: "+
			"convert the model again", f.first, len(f.chain))
	case f.in.Video != nil && len(f.chain) != 0:
		return fmt.Errorf("model: the input entering block %d states a video, and its %d block(s) run "+
			"over rows a program of their own, not each picture's of a size of its own: convert the model again",
			f.first, len(f.chain))
	}
	return nil
}

// inputConfig is the config the blocks over f's rows run at: the record of
// the block its rows enter, its rotary, and the most rows they run over.
func inputConfig(f *fed, g *InputGraphs) *Config {
	ge := f.geom
	return &Config{First: f.first, NLayer: f.first + f.n, NEmbd: int(ge.NEmbd), NHead: int(ge.NHead),
		NKVHead: int(ge.NKVHead), HeadDim: int(ge.HeadDim), NFFN: int(ge.NFFN), NCtx: g.Rows,
		RMSEps: float64(ge.Eps), EmbdScale: 1, AttnFactor: 1, NoPosEnc: g.Rotary.NRot == 0,
		NRot: g.Rotary.NRot, RopeBase: g.Rotary.Base, RopeNeox: f.rope.Neox, LayerNorm: ge.Norm == jlm.NormLayer}
}

// inputRotary is the rotary f's blocks turn by, as their table turns it.
func inputRotary(f *fed) graph.Rotary {
	g := graph.Rotary{Base: float64(f.rope.Base), Grid: true, Origin: int(f.rope.Origin)}
	for _, run := range f.rope.Runs {
		g.NRot += 2 * int(run.Pairs)
	}
	if sh := f.rowsAt.Shape; sh != nil {
		g.Lead, g.Merge, g.Window = int(sh.Lead), int(sh.Merge), int(sh.Window)
	}
	return g
}

// stridedConvs is the strided convolutions of a stored entry program, what
// its rows come out of: none for an entry that strides nothing.
func stridedConvs(enc string) ([]StridedConv, error) {
	g, err := graph.DecodeUnverified([]byte(enc), -1)
	if err != nil {
		return nil, err
	}
	var out []StridedConv
	for j := range g.Ops {
		o := &g.Ops[j]
		if (o.Kind == graph.OpUnfold || o.Kind == graph.OpConv) && o.Attr.Stride > 1 {
			out = append(out, StridedConv{Taps: o.Attr.Taps, Stride: o.Attr.Stride, Offset: o.Attr.Offset})
		}
	}
	return out, nil
}

// Input is one input of a prompt as a span holds it: the model's input
// program that reads it (Model.Inputs), its source and the rows it writes.
type Input struct {
	Of   int
	Src  InputSource
	Rows int
}

// InputShape is an input's size as its input program's geometry reads it: a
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
// that turns it into the words its input program reads.
type InputSource interface {
	Shape() InputShape
	// Decode writes the input's words and their layout into sc, over its
	// buffers: a warm decode allocates nothing.
	Decode(sc *InputScratch) error
}

// InputScratch is a decoded input: its words, as the step's picture table
// holds them, laid out as Layout (a pair's second frame as Second, SecondAt
// words on), Px their sample format's key. Rate and MaxSamples are what the
// input program resamples a clip to and reads of it, which the caller sets, and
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
