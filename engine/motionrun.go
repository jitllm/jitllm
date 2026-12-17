package engine

import (
	"fmt"
	"math"
	"strings"
	"unsafe"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/npz"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/tok/jinja"
)

// MotionRequest is a motion for GenerateMotion to make: Text's motion over
// Frames frames, from Noise (Frames rows of the denoiser's frame features,
// the sampler's start) through Steps denoising steps (0: the container's
// default) guided by CFG's text and constraint weights (nil: the
// container's), the first frame facing Heading radians about the vertical.
// With no Noise the start is the container's noise (jlm.Motion.Noise) drawn
// under Seed: element e of frame f the same number whatever device draws
// it and whatever runs beside it.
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
	Seed        uint32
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

// Arrays is the motion as a motion file's arrays: each output, its frames
// first, in the order a motion file writes them (posed joints first).
func (r MotionRows) Arrays() []npz.Array {
	order := []jlm.MotionOutput{jlm.MotionPosedJoints, jlm.MotionGlobalRots, jlm.MotionLocalRots, jlm.MotionFootContacts,
		jlm.MotionSmoothRoot, jlm.MotionRootPosition, jlm.MotionHeading}
	out := make([]npz.Array, len(order))
	for i, o := range order {
		w := o.Width(r.Joints)
		a := npz.Array{Name: o.Name(), Shape: append([]int{r.Frames}, o.Shape(r.Joints)...), Data: make([]float32, 0, r.Frames*w)}
		for f := range r.Frames {
			a.Data = append(a.Data, r.Of(o, f)...)
		}
		out[i] = a
	}
	return out
}

// motionState is a motion request's request-lived tensors and progress:
// its step input as the picture table holds it -- the frames being
// denoised, the text's feature (encoded once, read by every step), the
// first heading, the guidance weights and the noise's counter, a float a
// word -- its frames, its denoising steps, the rows of its step (windows
// windows of them) and next, the step it runs next, counting down to 0,
// -1 once every one has run. A session holds one (Session.BeginMotion);
// the instance one of its own (GenerateMotion).
type motionState struct {
	in                           []float32
	words                        []uint32
	frames, steps, live, windows int
	next                         int
}

// newMotionState is a motion request's state for denoiser mo, begun by
// none.
func newMotionState(mo *jlm.Motion) motionState {
	in := make([]float32, mo.NoiseWords()+2)
	return motionState{in: in, words: unsafe.Slice((*uint32)(unsafe.Pointer(&in[0])), len(in)), next: -1}
}

// motionRun is an instance's motion denoiser: a tower run over its chained
// blocks, the instance's own request (motionState), the head's rows and
// the readout's, the template a request's text is rendered through
// (jlm.MotionTemplate), and the forward-lived rows a step carrying several
// requests copies each one's through: ent one request's entry rows, hin
// its rows the head reads (the last block's, then each kept block's). group
// is the requests a step carries; batched counts the passes that carried
// more than one, mixed those whose requests were of more than one frame
// count, and mixFrames holds the last such pass's frame counts.
type motionRun struct {
	tr     *towerRun
	prompt *jinja.Template
	mo     *jlm.Motion
	motionState
	out, rows []float32
	ent       []float32
	hin       [][]float32
	group     []*motionState
	batched   int
	mixed     int
	mixFrames []int
	// passOf and taken are stepAll's: a pass's requests, and which have
	// had theirs.
	passOf []*motionState
	taken  []bool
}

// newMotionRun is the step loop of tr, the instance's run of its model's
// motion denoiser.
func (s *Instance) newMotionRun(tr *towerRun) (*motionRun, error) {
	mo := s.m.Container.Vision().Motion
	src, ok := s.m.ChatTemplate(jlm.MotionTemplate)
	if !ok {
		return nil, fmt.Errorf("model: the container states no template for the motion's prompt; convert the model again")
	}
	prompt, err := jinja.Compile(src)
	if err != nil {
		return nil, fmt.Errorf("model: the motion's prompt template: %w", err)
	}
	tg := tr.seg.Graphs
	n := tg.Classes[0].Rows
	tr.size(n, 0)
	// The blocks' attention reads each row's key range from request slots
	// 1 and 2 (OpRowsAttend's Offset).
	tr.req = make([]uint32, max(len(tr.req), composer.RequestRows+3*n))
	F, D := int(mo.MaxFrames), int(mo.Dim)
	e := tg.Classes[0].Entry[0]
	mr := &motionRun{tr: tr, prompt: prompt, mo: mo, motionState: newMotionState(mo), out: make([]float32, tg.Out*D),
		rows: make([]float32, F*jlm.MotionOutputs.Offset(int(mo.Joints))),
		ent:  make([]float32, e.Values[e.Out[0]].Rows*e.Values[e.Out[0]].Width), hin: make([][]float32, len(tr.headIn))}
	mr.hin[0] = make([]float32, len(tr.act[0]))
	for k := range tr.kept {
		mr.hin[1+k] = make([]float32, len(tr.kept[k]))
	}
	if tg.Out < F {
		return nil, fmt.Errorf("model: the motion denoiser's head writes %d frames of %d", tg.Out, F)
	}
	return mr, nil
}

// motionRun is the instance's motion run, or why it cannot make a motion.
func (s *Instance) motionRun() (*motionRun, error) {
	i, err := s.readyFor(model.InputRows)
	if err != nil {
		return nil, err
	}
	return s.encoders[i].run.steps, nil
}

// GenerateMotion makes req's motion: its text rendered through the
// container's prompt template and embedded by the instance's blocks, then
// each denoising step through the denoiser's entry, its chained blocks
// (each on the device PlaceMotionChain put it on) and its head, then the
// readout of the last step's frames on the CPU device. The rows are the
// instance's until its next motion.
func (s *Instance) GenerateMotion(req MotionRequest) (MotionRows, error) {
	mr, err := s.motionBegin(&req)
	if err != nil {
		return MotionRows{}, err
	}
	defer s.fr.Enter()()
	for i := mr.steps - 1; i >= 0; i-- {
		if err := mr.step(i); err != nil {
			return MotionRows{}, err
		}
	}
	return mr.readout()
}

// motionBegin is motionBeginOn the instance's own request; it is the
// instance's motion run.
func (s *Instance) motionBegin(req *MotionRequest) (*motionRun, error) {
	mr, err := s.motionRun()
	if err != nil {
		return nil, err
	}
	return mr, s.motionBeginOn(mr, &mr.motionState, req)
}

// motionBeginOn checks req and writes its step input into st: the noise,
// the text's feature, the heading and the guidance weights; st's next step
// is its first.
func (s *Instance) motionBeginOn(mr *motionRun, st *motionState, req *MotionRequest) error {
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
	case req.Noise != nil && len(req.Noise) != T*D:
		return fmt.Errorf("model: %d noise values for %d frames of %d features", len(req.Noise), T, D)
	case req.Noise == nil && len(mr.tr.seg.Graphs.Classes) <= model.MotionNoise:
		return fmt.Errorf("model: the container states no noise for a motion: bring the noise, or convert the model again")
	}
	feat := st.in[F*D : F*D+int(mo.TextWidth)]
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
	at := F*D + int(mo.TextWidth)
	st.in[at], st.in[at+1], st.in[at+2] = req.Heading, cfg[0], cfg[1]
	if err := mr.start(st, req.Noise, req.Seed, T); err != nil {
		return err
	}
	st.windows = int(mo.FreeWindows)
	if req.EveryWindow {
		st.windows = int(mo.Windows)
	}
	st.frames, st.steps, st.live, st.next = T, steps, st.windows*(int(mo.TextRows)+2+T), steps-1
	return nil
}

// start writes the sampler's start into the step input's frames: noise
// where it is given, the container's noise drawn under seed where it is
// not -- the start's draw, the counter's second word 0 -- on the CPU
// device, its first t frames.
func (mr *motionRun) start(st *motionState, noise []float32, seed uint32, t int) error {
	F, D := int(mr.mo.MaxFrames), int(mr.mo.Dim)
	clear(st.in[:F*D])
	if noise != nil {
		copy(st.in, noise)
		return nil
	}
	tr, nw := mr.tr, mr.mo.NoiseWords()
	st.words[nw], st.words[nw+1] = seed, 0
	tr.posTab[0] = uint32(F)
	defer tr.s.fr.Enter()()
	if err := tr.entry(nil, model.MotionNoise, 0, st.words, F, mr.out[:F*D]); err != nil {
		return fmt.Errorf("model: the motion's noise: %w", err)
	}
	copy(st.in[:t*D], mr.out)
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

// step runs denoising step i of the instance's own request (stepAll).
func (mr *motionRun) step(i int) error {
	mr.next = i
	mr.group = append(mr.group[:0], &mr.motionState)
	return mr.stepAll(mr.group)
}

// stepAll runs each request of ss's next denoising step, its frames the
// next step's: as many requests a pass as the denoiser's form has rows for,
// their frame counts their own -- each row reads the end of its own window
// from the call's row slots (graph.GatherRunEnd), not a word the pass holds
// once -- each in order.
func (mr *motionRun) stepAll(ss []*motionState) error {
	form := mr.tr.seg.Graphs.Classes[0].Rows
	if cap(mr.taken) < len(ss) {
		mr.taken = make([]bool, len(ss))
	}
	taken := mr.taken[:len(ss)]
	clear(taken)
	for i, st := range ss {
		if taken[i] {
			continue
		}
		mr.passOf = append(mr.passOf[:0], st)
		taken[i] = true
		rows := st.live
		for j := i + 1; j < len(ss); j++ {
			if o := ss[j]; !taken[j] && rows+o.live <= form {
				mr.passOf = append(mr.passOf, o)
				taken[j] = true
				rows += o.live
			}
		}
		if err := mr.pass(mr.passOf); err != nil {
			return fmt.Errorf("model: the motion denoiser's step %d: %w", st.next, err)
		}
	}
	return nil
}

// pass is one denoising step of each request of group, each at its own
// step and of its own frame count: each one's entry over its own step
// input, its rows after the rows of the ones before it; the chained blocks
// once over every request's rows, each row attending and gathering only
// inside its own window; then each one's head over its rows, the schedule
// at its step, its frames its next step's.
func (mr *motionRun) pass(group []*motionState) error {
	tr := mr.tr
	tg := tr.seg.Graphs
	cl := tg.Classes[0]
	e := cl.Entry[0]
	o := e.Values[e.Out[0]]
	cur := tr.act[0][:o.Rows*o.Width]
	one := len(group) == 1
	total, at := 0, 0
	for _, st := range group {
		total += st.live
	}
	for _, st := range group {
		mr.bind(st)
		dst := cur
		if !one {
			dst = mr.ent
		}
		if err := tr.entry(cl.BandRuns[0], 0, 0, st.words, cl.Rows, dst); err != nil {
			return err
		}
		if !one {
			copy(cur[at*o.Width:(at+st.live)*o.Width], mr.ent[:st.live*o.Width])
		}
		at += st.live
	}
	if !one {
		mr.batched++
		for _, st := range group[1:] {
			if st.live/st.windows != group[0].live/group[0].windows {
				mr.mixed++
				mr.mixFrames = mr.mixFrames[:0]
				for _, o := range group {
					mr.mixFrames = append(mr.mixFrames, o.frames)
				}
				break
			}
		}
		at = 0
		for _, st := range group {
			mr.rowsOf(st, at, total)
			at += st.live
		}
		tr.blockReq = composer.RequestRows + 3*total
	}
	last, err := tr.chainBlocks(tg, cur, total)
	if err != nil {
		return err
	}
	ch := tr.parts.(nn.TowerChain)
	D := int(mr.mo.Dim)
	lg := tg.Blocks[len(tg.Blocks)-1]
	lw := lg.Values[lg.Out[0]].Width
	at = 0
	for _, st := range group {
		head := tr.headIn
		if one {
			head[0] = last
			copy(head[1:], tr.kept)
		} else {
			copy(mr.hin[0], last[at*lw:(at+st.live)*lw])
			head[0] = mr.hin[0]
			for k, kept := range tr.kept {
				kg := tg.Blocks[tg.HeadFrom[k]]
				kw := kg.Values[kg.Out[0]].Width
				copy(mr.hin[1+k], kept[at*kw:(at+st.live)*kw])
				head[1+k] = mr.hin[1+k]
			}
		}
		mr.bind(st)
		if err := ch.ChainHead(tr.req, tr.posTab, st.words, mr.out, head...); err != nil {
			return err
		}
		copy(st.in[:st.frames*D], mr.out[:st.frames*D])
		st.next--
		at += st.live
	}
	return nil
}

// bind writes st's request words for a call over its rows alone: each
// row's place in its window and its window's key range, the rows of a
// window as one word -- which st's entry and head read
// (graph.GatherWindow) and the shared blocks do not -- and the schedule's
// rows of its step's timestep and of the step before it, the first row
// (one) before step 0.
func (mr *motionRun) bind(st *motionState) {
	req := mr.tr.req
	mr.rowsOf(st, 0, st.live)
	mr.tr.posTab[0] = uint32(st.live)
	mr.tr.blockReq = composer.RequestRows + 3*st.live
	req[composer.RequestWindow] = uint32(st.live / st.windows)
	i := st.next
	req[composer.RequestStep] = uint32(timestepOf(mr.mo, st.steps, i)) + 1
	req[composer.RequestStepPrev] = 0
	if i > 0 {
		req[composer.RequestStepPrev] = uint32(timestepOf(mr.mo, st.steps, i-1)) + 1
	}
}

// rowsOf writes st's rows' places in their windows and their windows' key
// ranges as rows at to at+st.live of a call over total rows: the ranges the
// blocks' attention reads as each row's keys and their gathers as the end
// of each row's own window (composer.RequestRowLo, composer.RequestRowHi).
func (mr *motionRun) rowsOf(st *motionState, at, total int) {
	tr := mr.tr
	R := st.live / st.windows
	for r := range st.live {
		w := r / R
		tr.posTab[1+at+r] = uint32(r - w*R)
		tr.req[composer.RequestRows+composer.RequestRowLo*total+at+r] = uint32(at + w*R)
		tr.req[composer.RequestRows+composer.RequestRowHi*total+at+r] = uint32(at + (w+1)*R)
	}
}

// stepWords binds the instance's own request at step i (bind).
func (mr *motionRun) stepWords(i int) {
	mr.next = i
	mr.bind(&mr.motionState)
}

// timestep is the base schedule's step the instance's own request's step i
// takes (timestepOf).
func (mr *motionRun) timestep(i int) int { return timestepOf(mr.mo, mr.steps, i) }

// timestepOf is the base schedule's step a request of steps steps takes at
// its step i: the steps spaced evenly over mo's schedule, rounded half to
// even in f32, as the publisher's space_timesteps rounds them.
func timestepOf(mo *jlm.Motion, steps, i int) int {
	last := int(mo.Steps) - 1
	stride := float32(float64(last) / float64(max(1, steps-1)))
	return min(int(math.RoundToEven(float64(float32(i)*stride))), last)
}

// readout is the motion of the instance's own request (readoutOf).
func (mr *motionRun) readout() (MotionRows, error) { return mr.readoutOf(&mr.motionState) }

// readoutOf is the motion of st's last step: the readout's rows on the CPU
// device, its frames of them, the run's until the next readout.
func (mr *motionRun) readoutOf(st *motionState) (MotionRows, error) {
	tr := mr.tr
	tr.posTab[0] = uint32(st.frames)
	if err := tr.entry(nil, model.MotionReadout, 0, st.words, int(mr.mo.MaxFrames), mr.rows); err != nil {
		return MotionRows{}, fmt.Errorf("model: the motion's readout: %w", err)
	}
	J := int(mr.mo.Joints)
	return MotionRows{Frames: st.frames, Joints: J, Rows: mr.rows[:st.frames*jlm.MotionOutputs.Offset(J)]}, nil
}

// PlaceMotionChain puts the motion denoiser's first n blocks on dev and the
// rest on the CPU device, as PlaceTowerChain does the vision tower's.
func (s *Instance) PlaceMotionChain(dev nn.PictureRowsDevice, n int) error {
	return s.placeChainOf(model.InputRows, dev, n)
}
