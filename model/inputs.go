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
// reading the rows the blocks after it leave -- the rows written into the
// prompt, a readout, taps -- name the blocks they read. Open reads the edges
// off those ops and lowers each input with the programs reading its rows.

// fed is one input as Open reads it off the front table: its input op's and
// its programs' output ops' facts, the programs themselves, the block its
// rows enter and the blocks that run over them.
type fed struct {
	name                    string
	in, enter               graph.Attrs
	rowsAt, readoutAt       graph.Attrs
	entry, frames, rows     string
	readout                 string
	taps                    []string
	tapFrom                 []int
	first, n                int
	geom                    jlm.Geom
	rope                    jlm.StatedRope
	whole                   []int
	chain                   []jlm.Geom
}

// program is a stored program's graph and its input and output ops.
type program struct {
	enc     string
	in, out *graph.Op
}

func readProgram(enc string) (program, error) {
	g, err := graph.DecodeUnverified([]byte(enc), -1)
	if err != nil {
		return program{}, err
	}
	p := program{enc: enc, in: g.InputOp(), out: g.WriteOp()}
	if p.out == nil {
		return program{}, fmt.Errorf("model: a front program states no place its rows go: convert the model again")
	}
	if err := graph.ProgramValid(g); err != nil {
		return program{}, err
	}
	return p, nil
}

// feds is every input the front table states, with the programs reading the
// rows of the blocks each feeds, in the order their blocks follow the token
// blocks.
func feds(c *jlm.File) ([]fed, error) {
	cfg := c.Config()
	front := &cfg.Front
	blocks := len(cfg.Geoms)
	var out []fed
	for i, name := range front.Names {
		switch name {
		case jlm.FrontInputPixels, jlm.FrontInputSamples, jlm.FrontInputRows:
		default:
			continue
		}
		p, err := readProgram(front.Graphs[i])
		if err != nil {
			return nil, fmt.Errorf("model: the %s program: %w", name, err)
		}
		if p.in == nil || p.out.Attr.To != graph.WriteBlock || p.out.Attr.Of < cfg.HistoryBlocks() || p.out.Attr.Of >= blocks {
			return nil, fmt.Errorf("model: the %s program reads nothing a request brings or writes no block that keeps no history", name)
		}
		out = append(out, fed{name: name, in: p.in.Attr, enter: p.out.Attr, entry: p.enc, first: p.out.Attr.Of})
	}
	slices.SortFunc(out, func(a, b fed) int { return a.first - b.first })
	for k := range out {
		end := blocks
		if k+1 < len(out) {
			end = out[k+1].first
		}
		f := &out[k]
		f.n = end - f.first
		if f.n <= 0 {
			return nil, fmt.Errorf("model: two input programs write block %d", f.first)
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
		p, err := readProgram(front.Graphs[i])
		if err != nil {
			return nil, fmt.Errorf("model: the %s program: %w", name, err)
		}
		w := &p.out.Attr
		read := w.Of
		if len(w.From) > 0 {
			read = int(w.From[0])
		}
		f := at(read)
		if f == nil {
			return nil, fmt.Errorf("model: the %s program reads block %d, which no input's rows reach", name, read)
		}
		switch name {
		case jlm.FrontInputFrames:
			if read != f.first || f.frames != "" {
				return nil, fmt.Errorf("model: a video's frames enter block %d, not where its pictures do", read)
			}
			f.frames = p.enc
		case jlm.FrontRows:
			if f.rows != "" {
				return nil, fmt.Errorf("model: two programs write the rows of the input entering block %d", f.first)
			}
			f.rows, f.rowsAt = p.enc, *w
		case jlm.FrontReadout:
			if f.readout != "" {
				return nil, fmt.Errorf("model: two programs read out the input entering block %d", f.first)
			}
			f.readout, f.readoutAt = p.enc, *w
		case jlm.FrontTap:
			f.taps, f.tapFrom = append(f.taps, p.enc), append(f.tapFrom, read)
		}
	}
	return out, nil
}

// InputOf is the index of the input program named name (jlm.FrontInputPixels
// and its kind), -1 where the model states none.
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

// HistoryBlocks is how many blocks keep a history: the blocks a token's rows
// run through. Every block from it on runs over the rows an input brings.
func (m *Model) HistoryBlocks() int { return m.historyBlocks }

// InputAt is the input whose rows block li runs over, -1 for a block that
// keeps a history.
func (m *Model) InputAt(li int) int {
	for i, in := range m.Inputs {
		if li >= in.First && li < in.First+in.NBlocks {
			return i
		}
	}
	return -1
}

// EntersAt is the block the rows block li runs over enter by
// (nn.LayerPlan.Enters), 0 for a block that keeps a history.
func (m *Model) EntersAt(li int) int {
	if i := m.InputAt(li); i >= 0 {
		return m.Inputs[i].First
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

// ReadsAPromptInput says whether the model states any input program: a
// picture's, a clip's, a denoiser's or a kind nothing here knows.
func (m *Model) ReadsAPromptInput() bool { return len(m.Inputs) > 0 }

// buildInputs lowers every input the front table states, in the order their
// blocks follow the token blocks, and gives each block that runs over an
// input's rows its input's config.
func (m *Model) buildInputs() error {
	if m.Container == nil {
		return nil
	}
	fs, err := feds(m.Container)
	if err != nil {
		return err
	}
	m.Cfg.blocks = make([]*Config, len(m.Layers))
	for k := range fs {
		f := &fs[k]
		g, err := m.buildInput(f)
		if err != nil {
			return err
		}
		m.Inputs = append(m.Inputs, g)
		c := inputConfig(f, g)
		for li := f.first; li < f.first+f.n; li++ {
			m.Cfg.blocks[li] = c
		}
	}
	return nil
}

// buildInput lowers f, verifying each graph against the tensors it binds. A
// picture input's statement of how a picture becomes squares selects the
// picture's lowering; every other input goes through the one generic one.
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
	g.Reads, g.First, g.NBlocks = f.name, f.first, f.n
	g.NEmbd, g.Asks = int(f.geom.NEmbd), f.in.Asks
	g.Rate, g.Hop, g.MostSamples, g.EntryDrop = f.in.Rate, f.in.Hop, f.in.MostSamples, f.in.EntryDrop
	g.CondWidth, g.CondRows = f.in.CondWidth, f.in.CondRows
	g.RowParts, g.ReadoutRows = f.readoutAt.RowParts, f.readoutAt.ReadoutRows
	if g.Out == 0 {
		g.Out = f.outWidth()
	}
	g.Convs = stridedConvs(f.entry)
	return g, nil
}

// outWidth is the width of the rows f's rows program writes, its readout's
// where it states none.
func (f *fed) outWidth() int {
	for _, enc := range []string{f.rows, f.readout} {
		if enc == "" {
			continue
		}
		if g, err := graph.DecodeUnverified([]byte(enc), -1); err == nil && len(g.Out) == 1 {
			return g.Values[g.Out[0]].Width
		}
	}
	return 0
}

// shortInput is why what f states is too little, or too much, to be built
// from, nil when it says enough.
func shortInput(f *fed) error {
	switch {
	case f.in.Geometry != nil && f.readout != "":
		return fmt.Errorf("model: the input entering block %d states both a picture's geometry and a "+
			"readout, and runs one or the other: convert the model again", f.first)
	case f.in.Geometry == nil && len(f.chain) != 0 && f.in.Hop == 0 && f.in.Asks == nil:
		return fmt.Errorf("model: the input entering block %d chains %d block(s) over the rows it "+
			"brings and states no geometry, no framing and no request, so it becomes no rows: "+
			"convert the model again", f.first, len(f.chain))
	}
	return nil
}

// inputConfig is the config the blocks over f's rows run at: the record of
// the block its rows enter, its rotary, and the most rows they run over.
func inputConfig(f *fed, g *InputGraphs) *Config {
	nrot := 0
	for _, run := range f.rope.Runs {
		nrot += 2 * int(run.Pairs)
	}
	ge := f.geom
	return &Config{NLayer: f.first + f.n, NEmbd: int(ge.NEmbd), NHead: int(ge.NHead),
		NKVHead: int(ge.NKVHead), HeadDim: int(ge.HeadDim), NFFN: int(ge.NFFN), NCtx: g.Rows,
		RMSEps: float64(ge.Eps), EmbdScale: 1, AttnFactor: 1, NoPosEnc: nrot == 0,
		NRot: nrot, RopeBase: float64(f.rope.Base), RopeNeox: f.rope.Neox, LayerNorm: ge.Norm == jlm.NormLayer}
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
