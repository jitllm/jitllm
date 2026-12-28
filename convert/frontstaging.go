package convert

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
)

// What a source says about the runs of blocks the prompt's inputs go through,
// while the conversion is still building them. It is the CONVERTER's record
// and never reaches a container: what lands there is one run per input, each
// carrying the statement its blocks run (jlm.BlockRun.Stated), in one block
// space with the model's own runs.
//
// It exists because a source states these numbers in pieces -- a config's
// key here, a processor's file there, a projector's shape later still -- and
// the run they make cannot be assembled until the last of them is read. The
// records below are that staging, and the runs are made from them once
// (runsOf).

// source is the conversion in progress: what the container will hold
// (jlm.Source) and what the converter is still assembling about the runs the
// prompt's inputs go through, which never reaches it.
type source struct {
	*jlm.Source
	front *vision
}

// newSource wraps a container's source for the conversion to build on.
func newSource(s *jlm.Source) *source { return &source{Source: s} }

// stated is the container's source with the conversion's runs assembled onto
// it: the ONE place a conversion's runs are finished, just before the
// container is written or planned. Every stage before it states pieces --
// counts, a tower, a run's block graphs -- and none of them states where a
// run begins.
func (s *source) stated() *jlm.Source {
	if s.Config != nil {
		// What the stages before this one stated is read BEFORE the runs are
		// taken afresh: runsOf clears Config.Runs, and Go does not order a
		// sibling operand against a call beside it, so reading it in the
		// argument list hands this nil and drops every graph stated so far.
		prev := s.Config.Runs
		s.Config.Runs = withGraphsOf(runsOf(s.Config, s.front), prev)
	}
	return s.Source
}

// withGraphsOf is out with the block graphs an earlier stage attached kept: a
// conversion states a run's graphs before the counts beside them are known.
// The Nth run of a kind takes the Nth one's graphs, because two runs may read
// the same thing and the pair alone would give both the first one's.
func withGraphsOf(out, prev []jlm.BlockRun) []jlm.BlockRun {
	jlm.CarryRunGraphs(out, prev)
	return out
}

// vision is a source's picture front: the blocks a picture's rows run
// through, the sizes its entry reads, and the tower the family states for
// them.
type vision struct {
	NLayer    uint32
	NEmbd     uint32
	NHead     uint32
	NFFN      uint32
	ImageSize uint32
	PatchSize uint32
	ProjDim   uint32
	Scale     uint32 // pixel-shuffle factor: Scale*Scale patches become one token
	Eps       float32
	Projector Projector
	Mean, Std [3]float32
	Flags     jlm.Flags
	// MinTiles and MaxTiles bound a tiling preprocessor's crop count: a
	// picture is cut into between them ImageSize squares on the grid closest
	// to its aspect ratio, plus a thumbnail. Zero for a front that takes one
	// square.
	MinTiles, MaxTiles uint32
	// MinPixels and MaxPixels bound a picture read at its own size where the
	// source states the bounds, zero otherwise.
	MinPixels, MaxPixels uint32
	// WinPattern and WinSize are window attention: every block attends inside
	// windows of WinSize x WinSize pixels except each WinPattern'th, which
	// attends to the whole picture. Zero where every block sees every patch.
	WinPattern, WinSize uint32
	// TileSize and Tolerance are tiling by a pixel budget: a picture whose
	// rounded size holds more than Tolerance times MaxPixels is cut into
	// TileSize squares. Zero where the source states neither.
	TileSize  uint32
	Tolerance float32
	// Audio and Motion are the source's other fronts, nil for none. They are
	// nested here because a source states them beside the picture's, not
	// because one contains another.
	Audio  *audioFront
	Motion *denoiser
	// Blocks is what the picture run states its blocks from, as the run
	// carries it (jlm.BlockRun's block fields); the zero value for a run
	// whose statement chains its blocks, each a program of its own.
	Blocks jlm.BlockRun
	// Statement is the statement the picture's run carries (jlm.Statement), nil until
	// it is stated.
	Statement *jlm.Statement
}

// audioFront is a source's clip front: the blocks a clip's frames run
// through, the framing its entry reads the samples at, and the tower stated
// for them.
type audioFront struct {
	NLayer, NEmbd, NHead, NFFN uint32
	ConvKernel                 uint32 // the convolution module's depthwise taps
	MelBins                    uint32 // log-mel features per frame
	SubChannels                uint32 // the subsampling's channels
	ProjDim                    uint32 // the adapter's output: the text model's width
	ResWidth                   uint32 // the residual correction's bottleneck
	Eps                        float32
	Projector                  Projector
	// The framing: a window of Window samples every Hop, padded to NFFT, at
	// SampleRate.
	SampleRate, NFFT, Window, Hop uint32
	// MaxSamples is the longest clip the reference reads; the blocks are
	// formed for its rows.
	MaxSamples uint32
	Statement  *jlm.Statement
	// Graphs is the one table of the programs its run runs -- its blocks'
	// graphs and, beside them, its entry, head and readout. Attached to the
	// run below.
	Graphs *jlm.BlockGraphs
}

// denoiser is a source's denoising front: the blocks one step runs, the
// geometry of a frame it writes, and the tower stated for them.
type denoiser struct {
	NLayer, NEmbd, NHead, NFFN uint32
	Eps                        float32
	TextWidth, TextRows        uint32 // the pooled text feature's width; the text rows a window
	Dim, RootDim, LocalDim     uint32 // a frame's features; its global root's; its local root's
	RowParts, FPS, MaxFrames   uint32
	// Steps is the base schedule's steps and DefaultSteps the sampler's
	// unless the call says; CFG the guidance weights, text then constraint.
	Steps, DefaultSteps uint32
	CFG                 [2]float32
	// Windows is the guidance branches a step runs, a window each: the
	// text's, the constraint's and the unconditioned. FreeWindows is the
	// windows a step with no constraint runs.
	Windows, FreeWindows uint32
	// Parents is each joint's parent, the root its own.
	Parents   []int32
	Statement *jlm.Statement
	// Graphs is the one table of the programs its run runs -- its blocks'
	// graphs and, beside them, its entry, head and readout. Attached to the
	// run below.
	Graphs *jlm.BlockGraphs
}

// StepBlocks is the blocks one denoising step runs: both stages of each
// layer.
func (m *denoiser) StepBlocks() int { return 2 * int(m.NLayer) }

// Valid checks the record's geometry and its programs.
func (m *denoiser) Valid() error {
	switch {
	case m.NLayer == 0 || m.NEmbd == 0 || m.NHead == 0 || m.NEmbd%m.NHead != 0 || m.NFFN == 0 || !(m.Eps > 0):
		return fmt.Errorf("convert: a denoiser of %d blocks a stage %d wide in %d heads, FFN %d, epsilon %v",
			m.NLayer, m.NEmbd, m.NHead, m.NFFN, m.Eps)
	case m.TextWidth == 0 || m.TextRows == 0 || m.Dim == 0 || m.RootDim == 0 || m.LocalDim == 0 || m.RootDim >= m.Dim:
		return fmt.Errorf("convert: a denoiser reading a text feature %d wide in %d rows, frames of %d features, a root of %d and %d",
			m.TextWidth, m.TextRows, m.Dim, m.RootDim, m.LocalDim)
	case m.RowParts == 0 || int(m.RowParts) != len(m.Parents) || m.FPS == 0 || m.MaxFrames == 0 || m.Steps == 0 ||
		m.DefaultSteps == 0 || m.DefaultSteps > m.Steps:
		return fmt.Errorf("convert: a denoiser of %d joints (%d parents) at %d fps, at most %d frames, %d steps of %d",
			m.RowParts, len(m.Parents), m.FPS, m.MaxFrames, m.DefaultSteps, m.Steps)
	case m.FreeWindows < 2 || m.FreeWindows > m.Windows:
		return fmt.Errorf("convert: a denoiser of %d guidance windows, %d with no constraint", m.Windows, m.FreeWindows)
	case m.Statement == nil || len(m.Statement.Chain) != m.StepBlocks():
		return fmt.Errorf("convert: a denoiser of %d blocks states no chained tower of them", m.StepBlocks())
	}
	for j, p := range m.Parents {
		if p < 0 || int(p) >= len(m.Parents) || int(p) >= j && j != int(p) {
			return fmt.Errorf("convert: joint %d's parent is %d", j, p)
		}
	}
	if err := m.Statement.Valid(); err != nil {
		return fmt.Errorf("convert: the denoiser: %w", err)
	}
	return nil
}

// Activation is the front's MLP activation its flags state.
func (v *vision) Activation(gated bool) (jlm.Expr, error) {
	return jlm.FlaggedActivation(v.Flags, gated)
}

// runsOf is the runs of blocks a conversion states, in the order their blocks
// sit in the container's one block space: the model's own first, then one per
// thing the prompt carries, each beginning where the one before it ended and
// carrying the statement its blocks run.
//
// Where a run begins is computed HERE and nowhere else, as a running sum over
// the runs before it, so no stage of the conversion can state an offset that
// the counts beside it disagree with.
func runsOf(c *jlm.Config, v *vision) []jlm.BlockRun {
	c.Runs = nil
	out := jlm.ModelRuns(c)
	if v == nil {
		return out
	}
	at := uint32(0)
	// No run is labelled with what it reads: the statement attached here says
	// it (jlm.BlockRun.Decodes), and writing it twice let the two disagree.
	// b carries what the run states its blocks from; a chained run states
	// each block as a program of its own and leaves it zero.
	add := func(b jlm.BlockRun, blocks, embd, ffn, outw uint32, st *jlm.Statement) {
		b.Use, b.Owner, b.Stated = jlm.UseReads, jlm.OwnerOther, st
		b.First, b.Blocks, b.NEmbd, b.NFFN, b.Out = at, blocks, embd, ffn, outw
		out = append(out, b)
		at += blocks
	}
	if v.NLayer > 0 || v.Statement != nil {
		add(v.Blocks, v.NLayer, v.NEmbd, v.NFFN, v.ProjDim, v.Statement)
	}
	if a := v.Audio; a != nil {
		add(jlm.BlockRun{Graphs: a.Graphs}, a.NLayer, a.NEmbd, a.NFFN, a.ProjDim, a.Statement)
	}
	if mo := v.Motion; mo != nil {
		add(jlm.BlockRun{Graphs: mo.Graphs}, uint32(mo.StepBlocks()), mo.NEmbd, mo.NFFN, mo.Dim, mo.Statement)
	}
	return out
}
