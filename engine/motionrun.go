package engine

import (
	"fmt"
	"math"
	"strings"
	"unsafe"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/tok/jinja"
)

// MotionRequest is a motion for GenerateMotion to make: Text's motion over
// Frames frames, from Noise (Frames rows of the denoiser's frame features,
// the sampler's start) through Steps denoising steps (0: the container's
// default) guided by CFG's text and constraint weights (nil: the
// container's), the first frame facing Heading radians about the vertical.
// EveryWindow runs the constraint branch in a window of its own, as a step
// with a constraint does; with none, its answer is the unconditioned
// branch's, which a step otherwise runs once (jlm.Motion.FreeWindows).
type MotionRequest struct {
	Text        string
	Frames      int
	Steps       int
	CFG         []float32
	Heading     float32
	Noise       []float32
	EveryWindow bool
}

// MotionRows is a generated motion: a row a frame, each the arrays of
// jlm.MotionOutput side by side, for Joints joints.
type MotionRows struct {
	Frames, Joints int
	Rows           []float32
}

// Of is output o of frame f.
func (r MotionRows) Of(o jlm.MotionOutput, f int) []float32 {
	w := jlm.MotionOutputs.Offset(r.Joints)
	at := f*w + o.Offset(r.Joints)
	return r.Rows[at : at+o.Width(r.Joints)]
}

// motionRun is an instance's motion denoiser: a tower run over its chained
// blocks, and a request's step input as the picture table holds it -- the
// noisy frames, the text feature, the first heading and the guidance
// weights, a float a word -- with the head's rows and the readout's, and
// the template a request's text is rendered through (jlm.MotionTemplate).
type motionRun struct {
	tr     *towerRun
	prompt *jinja.Template
	mo     *jlm.Motion
	in     []float32
	words  []uint32
	out    []float32
	rows   []float32
	// frames, steps and live are the request's: its frames, its denoising
	// steps, and the rows of a step, windows windows of them each.
	frames, steps, live, windows int
}

// newMotionRun is the instance's run of its model's motion denoiser, its
// blocks the model's after the vision and audio towers'.
func (s *Instance) newMotionRun() (*motionRun, error) {
	v := s.m.Container.Vision()
	mo := v.Motion
	base := s.m.TowerBase + int(v.NLayer)
	if v.Audio != nil {
		base += int(v.Audio.NLayer)
	}
	src, ok := s.m.ChatTemplate(jlm.MotionTemplate)
	if !ok {
		return nil, fmt.Errorf("model: the container states no template for the motion's prompt; convert the model again")
	}
	prompt, err := jinja.Compile(src)
	if err != nil {
		return nil, fmt.Errorf("model: the motion's prompt template: %w", err)
	}
	tg := s.m.Motion.TowerGraphs
	tr, err := s.newTowerRun(s.motionSegment(), base)
	if err != nil {
		return nil, err
	}
	n := tg.Classes[0].Rows
	tr.size(n, 0)
	// The blocks' attention reads each row's key range from request slots
	// 1 and 2 (OpRowsAttend's Offset).
	tr.req = make([]uint32, max(len(tr.req), composer.RequestRows+3*n))
	F, D := int(mo.MaxFrames), int(mo.Dim)
	mr := &motionRun{tr: tr, prompt: prompt, mo: mo, in: make([]float32, F*D+int(mo.TextWidth)+3), out: make([]float32, tg.Out*D),
		rows: make([]float32, F*jlm.MotionOutputs.Offset(int(mo.Joints)))}
	mr.words = unsafe.Slice((*uint32)(unsafe.Pointer(&mr.in[0])), len(mr.in))
	if tg.Out < F {
		tr.close()
		return nil, fmt.Errorf("model: the motion denoiser's head writes %d frames of %d", tg.Out, F)
	}
	return mr, nil
}

func (mr *motionRun) close() {
	if mr != nil {
		mr.tr.close()
	}
}

// motionReady is why the instance cannot make a motion, nil when it can.
func (s *Instance) motionReady() error {
	switch {
	case s.motion != nil:
		return nil
	case s.motionErr != nil:
		return fmt.Errorf("model: the motion denoiser did not compose: %w", s.motionErr)
	}
	return fmt.Errorf("model: the model has no motion denoiser")
}

// GenerateMotion makes req's motion: its text rendered through the
// container's prompt template and embedded by the instance's blocks, then
// each denoising step through the denoiser's entry, its chained blocks
// (each on the device PlaceMotionChain put it on) and its head, then the
// readout of the last step's frames on the CPU device. The rows are the
// instance's until its next motion.
func (s *Instance) GenerateMotion(req MotionRequest) (MotionRows, error) {
	if err := s.motionBegin(&req); err != nil {
		return MotionRows{}, err
	}
	defer s.fr.Enter()()
	mr := s.motion
	for i := mr.steps - 1; i >= 0; i-- {
		if err := s.motionStep(i); err != nil {
			return MotionRows{}, err
		}
	}
	return s.motionReadout()
}

// motionBegin checks req and writes its step input: the noise, the text's
// feature, the heading and the guidance weights, and each row's place in
// its window with its window's key range.
func (s *Instance) motionBegin(req *MotionRequest) error {
	if err := s.motionReady(); err != nil {
		return err
	}
	mr := s.motion
	mo := mr.mo
	F, D, T := int(mo.MaxFrames), int(mo.Dim), req.Frames
	steps := req.Steps
	if steps == 0 {
		steps = int(mo.DefaultSteps)
	}
	cfg := mo.CFG
	if req.CFG != nil {
		if len(req.CFG) != 2 {
			return fmt.Errorf("model: %d guidance weights, and a motion takes the text's and the constraint's", len(req.CFG))
		}
		cfg = [2]float32{req.CFG[0], req.CFG[1]}
	}
	switch {
	case T < 2 || T > F:
		return fmt.Errorf("model: a motion of %d frames, and the denoiser makes 2 to %d", T, F)
	case steps < 1 || steps > int(mo.Steps):
		return fmt.Errorf("model: %d denoising steps, and the denoiser's schedule has 1 to %d", steps, mo.Steps)
	case len(req.Noise) != T*D:
		return fmt.Errorf("model: %d noise values for %d frames of %d features", len(req.Noise), T, D)
	}
	feat := mr.in[F*D : F*D+int(mo.TextWidth)]
	text, err := mr.promptOf(req.Text)
	if err != nil {
		return err
	}
	// An empty text is the unconditioned feature, zero, as the publisher
	// sets it.
	if strings.TrimSpace(text) == "" {
		clear(feat)
	} else {
		if s.poolWidth() != len(feat) {
			return fmt.Errorf("model: the text model pools %d features, and the denoiser reads %d", s.poolWidth(), len(feat))
		}
		if s.m.Vocab == nil {
			return fmt.Errorf("model: no tokenizer: %v", s.m.TokErr)
		}
		if err := s.embedPrefill(s.m.EmbedIDs(text), feat, false, -1); err != nil {
			return fmt.Errorf("model: the motion's text: %w", err)
		}
	}
	clear(mr.in[:F*D])
	copy(mr.in, req.Noise)
	at := F*D + int(mo.TextWidth)
	mr.in[at], mr.in[at+1], mr.in[at+2] = req.Heading, cfg[0], cfg[1]
	mr.windows = int(mo.FreeWindows)
	if req.EveryWindow {
		mr.windows = int(mo.Windows)
	}
	R := int(mo.TextRows) + 2 + T
	mr.frames, mr.steps, mr.live = T, steps, mr.windows*R
	tr := mr.tr
	tr.req[composer.RequestWindow] = uint32(R)
	tr.blockReq = composer.RequestRows + 3*mr.live
	for r := range mr.live {
		w := r / R
		tr.posTab[1+r] = uint32(r - w*R)
		tr.req[composer.RequestRows+mr.live+r] = uint32(w * R)
		tr.req[composer.RequestRows+2*mr.live+r] = uint32((w + 1) * R)
	}
	return nil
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

// motionStep runs denoising step i of the request's: the schedule's
// timestep at i and at the step before it as the request's step words, the
// entry, the chained blocks and the head over the step input, the head's
// frames the next step's.
func (s *Instance) motionStep(i int) error {
	mr := s.motion
	tr := mr.tr
	mr.stepWords(i)
	if err := tr.s.chainRun(tr, s.m.Motion.TowerGraphs, mr.words, 0, mr.out, mr.live, mr.live); err != nil {
		return fmt.Errorf("model: the motion denoiser's step %d: %w", i, err)
	}
	n := mr.frames * int(mr.mo.Dim)
	copy(mr.in[:n], mr.out[:n])
	return nil
}

// stepWords writes step i's request words: the schedule's rows of its
// timestep and of the step before it, the first row (one) before step 0.
func (mr *motionRun) stepWords(i int) {
	req := mr.tr.req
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
	last := int(mr.mo.Steps) - 1
	stride := float32(float64(last) / float64(max(1, mr.steps-1)))
	return min(int(math.RoundToEven(float64(float32(i)*stride))), last)
}

// motionReadout is the motion of the request's last step: the readout's
// rows on the CPU device, the request's frames of them.
func (s *Instance) motionReadout() (MotionRows, error) {
	mr := s.motion
	tr := mr.tr
	tr.posTab[0] = uint32(mr.frames)
	if err := tr.entry(nil, model.MotionReadout, 0, mr.words, int(mr.mo.MaxFrames), mr.rows); err != nil {
		return MotionRows{}, fmt.Errorf("model: the motion's readout: %w", err)
	}
	J := int(mr.mo.Joints)
	return MotionRows{Frames: mr.frames, Joints: J, Rows: mr.rows[:mr.frames*jlm.MotionOutputs.Offset(J)]}, nil
}

// PlaceMotionChain puts the motion denoiser's first n blocks on dev and the
// rest on the CPU device, as PlaceTowerChain does the vision tower's.
func (s *Instance) PlaceMotionChain(dev nn.PictureRowsDevice, n int) error {
	if err := s.motionReady(); err != nil {
		return err
	}
	return s.placeChain(s.motion.tr, s.m.Motion.TowerGraphs, dev, n)
}
