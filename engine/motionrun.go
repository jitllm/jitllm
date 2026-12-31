package engine

import (
	"fmt"
	"math"
	"strings"
	"unsafe"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/tok/jinja"
)

// MotionRequest is a motion for GenerateMotion to make: Text's motion over
// Frames frames, from Noise (Frames rows of the denoiser's frame features,
// the sampler's start) through Steps denoising steps (0: the container's
// default) guided by CFG's text and constraint weights (nil: the
// container's), the first frame facing Heading radians about the vertical.
// EveryWindow runs the constraint branch in a window of its own, as a step
// with a constraint does; with none, its answer is the unconditioned
// branch's, which a step otherwise runs once (jlm.Statement.Asks.FreeWindows).
type MotionRequest struct {
	Text        string
	Frames      int
	Steps       int
	CFG         []float32
	Heading     float32
	Noise       []float32
	EveryWindow bool
}

// SteppedRows is a generated motion: a row a frame, each the arrays of
// jlm.RowArray side by side, for RowParts joints.
type SteppedRows struct {
	Frames, RowParts int
	Rows             []float32
}

// Of is output o of frame f.
func (r SteppedRows) Of(o jlm.RowArray, f int) []float32 {
	w := jlm.RowArrays.Offset(r.RowParts)
	at := f*w + o.Offset(r.RowParts)
	return r.Rows[at : at+o.Width(r.RowParts)]
}

// motionRun is an instance's motion denoiser: the input seg whose blocks
// run as forms over a step's rows, and a request's step input as the
// picture table holds it -- the noisy frames, the text feature, the first
// heading and the guidance weights, a float a word -- with the head's rows
// and the readout's, each row's place in its window (pos, as a part reads
// it), and the template a request's text is rendered through
// (jlm.StepPromptTemplate).
type motionRun struct {
	s      *Instance
	seg    int
	pos    []uint32
	prompt *jinja.Template
	mo     *jlm.Statement
	outw   int
	in     []float32
	words  []uint32
	out    []float32
	rows   []float32
	// frames, steps and live are the request's: its frames, its denoising
	// steps, and the rows of a step, windows windows of them each.
	frames, steps, live, windows int
	// blockReq is the request words a step's blocks read.
	blockReq int
}

// newMotionRun is the step loop of input i, the model's motion denoiser.
func (s *Instance) newMotionRun(i int) (*motionRun, error) {
	// Everything this loop needs of the input is on its own statement: the
	// rows it writes, the width it writes them at, the parts a row is laid
	// out over, and what a request may name (jlm.Statement.Asks).
	run := &s.m.Runs[i]
	mo := run.Stated
	out := int(run.Out)
	src, ok := s.m.ChatTemplate(jlm.StepPromptTemplate)
	if !ok {
		return nil, fmt.Errorf("model: the container states no template for the motion's prompt; convert the model again")
	}
	prompt, err := jinja.Compile(src)
	if err != nil {
		return nil, fmt.Errorf("model: the motion's prompt template: %w", err)
	}
	tg := run.Graphs
	n := tg.Classes[0].Rows
	// The blocks' attention reads each row's key range from request slots
	// 1 and 2 (OpRowsAttend's Offset).
	if len(s.ops.req) < composer.RequestRows+3*n {
		s.ops.req = append(s.ops.req, make([]uint32, composer.RequestRows+3*n-len(s.ops.req))...)
	}
	F, D := int(mo.ReadoutRows), int(uint32(out))
	mr := &motionRun{s: s, seg: i, pos: make([]uint32, 1+n), prompt: prompt, mo: mo, outw: out, in: make([]float32, F*D+int(mo.CondWidth)+3), out: make([]float32, tg.Out*D),
		rows: make([]float32, F*jlm.RowArrays.Offset(int(mo.RowParts)))}
	for k := range n {
		mr.pos[1+k] = uint32(k)
	}
	mr.words = unsafe.Slice((*uint32)(unsafe.Pointer(&mr.in[0])), len(mr.in))
	if tg.Out < F {
		return nil, fmt.Errorf("model: the motion denoiser's head writes %d frames of %d", tg.Out, F)
	}
	return mr, nil
}

// motionRun is the instance's motion run, or why it cannot make a motion.
func (s *Instance) motionRun() (*motionRun, error) {
	if _, err := s.inputOf(jlm.ReadsRows); err != nil {
		return nil, err
	}
	if s.ops.motion == nil {
		return nil, fmt.Errorf("model: the input reading %v states no steps a request asks", jlm.ReadsRows)
	}
	return s.ops.motion, nil
}

// GenerateMotion makes req's motion: its text rendered through the
// container's prompt template and embedded by the instance's blocks, then
// each denoising step through the denoiser's entry, its chained blocks
// (each on the device it was placed or moved to) and its head, then the
// readout of the last step's frames on the CPU device. The rows are the
// instance's until its next motion.
func (s *Instance) GenerateMotion(req MotionRequest) (SteppedRows, error) {
	mr, err := s.motionBegin(&req)
	if err != nil {
		return SteppedRows{}, err
	}
	defer s.fr.Enter()()
	for i := mr.steps - 1; i >= 0; i-- {
		if err := mr.step(i); err != nil {
			return SteppedRows{}, err
		}
	}
	return mr.readout()
}

// motionBegin checks req and writes its step input: the noise, the text's
// feature, the heading and the guidance weights, and each row's place in
// its window with its window's key range; it is the instance's motion run.
func (s *Instance) motionBegin(req *MotionRequest) (*motionRun, error) {
	mr, err := s.motionRun()
	if err != nil {
		return nil, err
	}
	mo := mr.mo
	F, D, T := int(mo.ReadoutRows), mr.outw, req.Frames
	steps := req.Steps
	if steps == 0 {
		steps = int(mo.Asks.DefaultSteps)
	}
	cfg := mo.Asks.Guidance
	if req.CFG != nil {
		if len(req.CFG) != 2 {
			return nil, fmt.Errorf("model: %d guidance weights, and a motion takes the text's and the constraint's", len(req.CFG))
		}
		cfg = [2]float32{req.CFG[0], req.CFG[1]}
	}
	switch {
	case T < 2 || T > F:
		return nil, fmt.Errorf("model: a motion of %d frames, and the denoiser makes 2 to %d", T, F)
	case steps < 1 || steps > int(mo.Asks.Steps):
		return nil, fmt.Errorf("model: %d denoising steps, and the denoiser's schedule has 1 to %d", steps, mo.Asks.Steps)
	case len(req.Noise) != T*D:
		return nil, fmt.Errorf("model: %d noise values for %d frames of %d features", len(req.Noise), T, D)
	}
	feat := mr.in[F*D : F*D+int(mo.CondWidth)]
	text, err := mr.promptOf(req.Text)
	if err != nil {
		return nil, err
	}
	// An empty text is the unconditioned feature, zero, as the publisher
	// sets it.
	if strings.TrimSpace(text) == "" {
		clear(feat)
	} else {
		if s.poolWidth() != len(feat) {
			return nil, fmt.Errorf("model: the text model pools %d features, and the denoiser reads %d", s.poolWidth(), len(feat))
		}
		if s.m.Vocab == nil {
			return nil, fmt.Errorf("model: no tokenizer: %v", s.m.TokErr)
		}
		if err := s.embedPrefill(s.m.EmbedIDs(text), feat, false, -1); err != nil {
			return nil, fmt.Errorf("model: the motion's text: %w", err)
		}
	}
	clear(mr.in[:F*D])
	copy(mr.in, req.Noise)
	at := F*D + int(mo.CondWidth)
	mr.in[at], mr.in[at+1], mr.in[at+2] = req.Heading, cfg[0], cfg[1]
	mr.windows = int(mo.Asks.FreeWindows)
	if req.EveryWindow {
		mr.windows = int(mo.Asks.Windows)
	}
	R := int(mo.CondRows) + 2 + T
	mr.frames, mr.steps, mr.live = T, steps, mr.windows*R
	ops := &s.ops
	ops.req[composer.RequestWindow] = uint32(R)
	mr.blockReq = composer.RequestRows + 3*mr.live
	for r := range mr.live {
		w := r / R
		mr.pos[1+r] = uint32(r - w*R)
		ops.req[composer.RequestRows+mr.live+r] = uint32(w * R)
		ops.req[composer.RequestRows+2*mr.live+r] = uint32((w + 1) * R)
	}
	return mr, nil
}

// promptOf is text as the denoiser's text model reads it, rendered through
// the container's prompt template.
func (mr *motionRun) promptOf(text string) (string, error) {
	p, err := mr.prompt.Render(map[string]any{"text": text})
	if err != nil {
		return "", fmt.Errorf("model: the motion's prompt: %w", err)
	}
	return p, nil
}

// step runs denoising step i of the request's: the schedule's
// timestep at i and at the step before it as the request's step words, the
// entry, the chained blocks and the head over the step input, the head's
// frames the next step's.
func (mr *motionRun) step(i int) error {
	mr.enter()
	defer mr.leave()
	mr.stepWords(i)
	if err := mr.s.formsRows(mr.seg, mr.words, 0, mr.out, mr.live, mr.live); err != nil {
		return fmt.Errorf("model: the motion denoiser's step %d: %w", i, err)
	}
	n := mr.frames * mr.outw
	copy(mr.in[:n], mr.out[:n])
	return nil
}

// enter makes the frame's rows the loop's: their places in their windows
// and the request words its blocks read.
func (mr *motionRun) enter() {
	ops := &mr.s.ops
	ops.posOwn, ops.tapsOf, ops.tapsW, ops.blockReq = mr.pos, -1, 0, mr.blockReq
}

// leave gives the frame's rows back (enter).
func (mr *motionRun) leave() {
	ops := &mr.s.ops
	ops.posOwn, ops.blockReq = nil, composer.RequestPicTaps
}

// stepWords writes step i's request words: the schedule's rows of its
// timestep and of the step before it, the first row (one) before step 0.
func (mr *motionRun) stepWords(i int) {
	req := mr.s.ops.req
	req[composer.RequestStep] = uint32(mr.timestep(i)) + 1
	req[composer.RequestStepPrev] = 0
	if i > 0 {
		req[composer.RequestStepPrev] = uint32(mr.timestep(i-1)) + 1
	}
}

// timestep is the base schedule's step the request's step i takes: the
// steps spaced evenly over the schedule, rounded half to even in f32, as
// the publisher's space_timesteps rounds them.
func (mr *motionRun) timestep(i int) int {
	last := int(mr.mo.Asks.Steps) - 1
	stride := float32(float64(last) / float64(max(1, mr.steps-1)))
	return min(int(math.RoundToEven(float64(float32(i)*stride))), last)
}

// readout is the motion of the request's last step: the readout's
// rows on the CPU device, the request's frames of them.
func (mr *motionRun) readout() (SteppedRows, error) {
	mr.enter()
	defer mr.leave()
	ops := &mr.s.ops
	ops.posTab = mr.pos
	ops.posTab[0], ops.cols = uint32(mr.frames), false
	if err := mr.s.inputEntry(mr.seg, nil, model.StatedReadout, 0, mr.words, int(mr.mo.ReadoutRows), mr.rows); err != nil {
		return SteppedRows{}, fmt.Errorf("model: the motion's readout: %w", err)
	}
	J := int(mr.mo.RowParts)
	return SteppedRows{Frames: mr.frames, RowParts: J, Rows: mr.rows[:mr.frames*jlm.RowArrays.Offset(J)]}, nil
}
