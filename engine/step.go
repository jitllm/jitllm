package engine

import (
	"fmt"
	"math"
	"slices"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/nn"
)

// Step decodes one token for each instance at once, tokens[i] for states[i], and
// returns each session's logits, which stay valid until that instance's next step.
// It is StepRuns with every run one token long and every run's logits wanted.
// The returned slice is states[0]'s, as StepRuns' is its first run's.
func Step(states []*Instance, tokens []int32) ([][]float32, error) {
	if len(states) != len(tokens) {
		return nil, fmt.Errorf("model: %d states and %d tokens", len(states), len(tokens))
	}
	if len(states) == 0 {
		return StepRuns(nil)
	}
	s0 := states[0]
	s0.stepRuns = slices.Grow(s0.stepRuns[:0], len(states))[:len(states)]
	runs := s0.stepRuns
	for i, st := range states {
		runs[i] = Run{Instance: st, Tokens: tokens[i : i+1], Logits: true}
	}
	out, err := StepRuns(runs)
	clear(runs)
	return out, err
}

// Run is one instance's part of a step across sessions (StepRuns): Tokens are
// the instance's next len(Tokens) positions -- one token for a session that is
// decoding, a chunk of its prompt for one being admitted -- and Logits says
// whether the caller wants the logits after the last of them. A decoding
// session does; a prompt chunk that does not end its prompt does not, and its
// rows then cost no projection of the head.
//
// Spans, in place of Tokens, is a chunk of a mixed prompt (tokens and
// embedding rows) the instance prefills in this step.
//
// A run names its session (Session), which holds a lease on the instance
// the step runs on (Session.Acquire); every session of one StepRuns leases
// the same instance, and StepRuns sets the run's instance to it. A run of an
// instance's own session names the instance (instance) instead.
type Run struct {
	Instance *Instance
	Session  *Session
	Tokens   []int32
	Spans    []model.Span
	Logits   bool
	// Argmax says a run that wants its logits takes their largest alone: a
	// joint step whose every such run says so, on a device whose head sets
	// each row's greedy token (nn.RowTokens), reads no logits back, hands
	// back nil for the run and leaves the token in the session
	// (Session.StepArgmax). A run of one token that steps alone does the
	// same through Instance.ForwardGreedy.
	Argmax bool
	// Draw, on a run that wants its logits for its next token alone, is the
	// sampler that draws it, in the step, and the token is left as Argmax
	// leaves it. A run of one token that steps alone draws it through
	// Instance.ForwardSample; in a joint step a device that sets each row's
	// token (nn.RowTokens) draws each row by its own sampler
	// (nn.Head.RowDraws) and reads back only the logits of the rows that
	// want them, and a draw it does not serve is drawn on the host over the
	// row's logits. Draw takes the call's uniform only where it draws.
	Draw *Sampler
	// RowLogits, on a run of tokens, is where every row's logits go, row-major
	// (len(Tokens)*NVocab floats): a prompt's own distribution, the run's last
	// row's being the logits the run returns where Logits. Such a run prefills
	// as its own (Instance.PrefillLogits) before the step's token rows run, as
	// a run of spans does, and no Argmax or Draw applies to it.
	RowLogits []float32
}

// StepArgmax is the token the session's last step left in place of its
// logits (Run.Argmax, Run.Draw), false where that step read its logits back.
func (s *Session) StepArgmax() (int32, bool) { return s.argmax, s.argmaxSet }

// MaxStepRows is the most rows -- every run's tokens together -- one joint
// step carries; a StepRuns over more goes one instance after another.
const MaxStepRows = nn.MaxDevicePrefillChunk

// StepRuns runs one step for several instances, each taking its run of tokens at
// its own next positions, and returns, run by run, the session's logits after
// the run's last token where the run wants them and nil where it does not. The
// logits stay valid until that instance's next step. Each session's position moves
// on by its run's length.
//
// instances are separate sessions -- separate users -- and by themselves they
// take the device one after another, each reading every block's weights for
// its own tokens. When they share a model and a device that holds every block
// and the head, the runs go as rows of one ragged step (nn.SessionStepper):
// the weights are read once for every row, each row's history -- its attention
// pages, and a hybrid's recurrent state -- stays its own instance's, and a
// session's chunk sees its own earlier rows causally, as its prefill would.
// So a server can admit a new session's prompt in chunks inside the steps the
// other sessions decode in, and none of them waits for the whole prompt.
//
// A run's Spans prefill a mixed chunk, before the token runs step together.
// Each answer is the one the run would have had alone.
//
// The slice StepRuns returns is its first run's instance's and is reused by the
// next StepRuns that instance leads; the logits in it are each instance's own, as
// above. A step allocates nothing once its sessions are warm.
//
// An instance appears in at most one run, and every run has at least one token, a
// span or a picture. Anything that cannot step jointly -- one instance, an instance
// on the host, a batched instance, more rows than its devices run in one pass
// (StepRows) -- runs one instance after another (Prefill for a chunk, Forward for one token), which is the
// same answer.
func StepRuns(runs []Run) ([][]float32, error) {
	return stepRuns(runs, false, nil)
}

// StepJoint is StepRuns for runs a caller grouped itself -- the server's
// decode groups: a lone Steppable session's tokens go through the joint arm too,
// as a step of one session, where StepRuns runs it on the one-at-a-time arm.
// A row then takes the same step in a group of one as among others.
//
// The run-by-run list is out, the caller's own, reused from its length 0:
// a leased instance's result list is its next step's, so a group holding
// its results while another group steps the instance would read the other
// group's logits. out is filled before the instance is let go; nil returns
// the instance's own list, as StepRuns does.
func StepJoint(runs []Run, out [][]float32) ([][]float32, error) {
	return stepRuns(runs, true, out)
}

func stepRuns(runs []Run, lone bool, out [][]float32) ([][]float32, error) {
	in, err := leasedOn(runs)
	if err != nil {
		return nil, err
	}
	if in != nil {
		for i := range runs {
			runs[i].Session.leave(in)
		}
		in.mu.Lock()
		defer in.mu.Unlock()
		for i := range runs {
			if err := in.useRoom(runs[i].Session); err != nil {
				return nil, err
			}
			runs[i].Instance = in
		}
		if err := in.use(runs[0].Session); err != nil {
			return nil, err
		}
		in.stepFrom, in.stepDecode = time.Now(), decodeRows(runs)
		lg, err := stepRunsOn(runs, lone)
		if err == nil {
			// A step is every session's token: the seam's tuner and the grow
			// path count it as Forward counts its own.
			in.growStep()
			in.seamStep()
		}
		return ownList(lg, err, out)
	}
	return ownList(stepRunsOn(runs, lone))
}

// decodeRows is the rows of a step whose every run is its session's next
// token, 0 for any other.
func decodeRows(runs []Run) int {
	for i := range runs {
		if len(runs[i].Tokens) != 1 || runs[i].Spans != nil {
			return 0
		}
	}
	return len(runs)
}

// ownList is a step's run-by-run logits in out where the caller gave one.
func ownList(lg [][]float32, err error, out ...[][]float32) ([][]float32, error) {
	if err != nil || len(out) == 0 || out[0] == nil {
		return lg, err
	}
	return append(out[0][:0], lg...), nil
}

// leasedOn is the instance the runs' sessions lease, nil for runs of
// instances' own sessions.
func leasedOn(runs []Run) (*Instance, error) {
	var in *Instance
	for i, r := range runs {
		if r.Session == nil {
			if in != nil || i > 0 && runs[0].Session != nil {
				return nil, fmt.Errorf("model: run %d names no session beside runs that do", i)
			}
			continue
		}
		if i > 0 && runs[0].Session == nil {
			return nil, fmt.Errorf("model: run %d names a session beside runs that do not", i)
		}
		l := r.Session.lease
		if l == nil {
			return nil, fmt.Errorf("model: run %d's session holds no lease (Session.Acquire)", i)
		}
		if in != nil && l.Instance != in {
			return nil, fmt.Errorf("model: run %d's session leases another instance: a step runs on one", i)
		}
		in = l.Instance
	}
	return in, nil
}

// reserveRuns gives every run's session room on its device for the positions
// its run reaches: a session stepping alone reserves its next position every
// token (relocateFor), and a step across sessions runs every row through its
// own session's history there. A session asks only when its run passes what
// it holds, and then a page of positions ahead.
func reserveRuns(runs []Run) error {
	// A room report brings back the blocks relocation took off, every
	// session's history with them, as far as each fits.
	if in := runs[0].Instance; in.ld != nil && in.moved != nil && in.roomGen() != in.roomSeen {
		in.relocateUntil(in.pos, func() bool { return in.settleHist() == nil })
		in.settleHist()
	}
	for i := range runs {
		r := &runs[i]
		se := r.sess()
		if se.ld == nil || r.Instance.devCount() == 0 {
			continue
		}
		n := len(r.Tokens)
		if r.Spans != nil {
			n = model.SpanPositions(r.Spans, r.Instance.c.NEmbd)
		}
		need := se.bpos[0] + n
		if need <= se.kvRoom {
			continue
		}
		room := min((need+63)&^63, se.limit)
		if in := r.Instance; !in.reserveKV(se, room) {
			if room = need; !in.reserveKV(se, room) && !in.reserveMoving(se, need) {
				return fmt.Errorf("%w: run %d's %d positions%s", ErrNoRoom, i, need, r.Instance.roomAdvice())
			}
		}
		se.kvRoom = room
	}
	return nil
}

// roomRuns gives the runs' step room on the card holding their instance's
// blocks (nn.RowsRoomer): each session's view is asked for the step's rows,
// its own recurrent seat and, where the step wants logits from the card's
// head, the per-row head; where one has no room, blocks move to the CPU,
// every session's history with them, until it has (relocateUntil). A step
// whose scratch does not build is that step's error. rows is the most the
// step submits at once: a step of more than its devices run in one pass
// (stepFit) runs one instance after another, each prefill in chunks of at
// most that many.
func roomRuns(runs []Run, rows int) error {
	in := runs[0].Instance
	in.rowsN, in.rowsErr = rows, nil
	if in.ld == nil || in.devCount() == 0 {
		return nil
	}
	end := 0
	for i := range runs {
		end = max(end, runs[i].sess().bpos[0]+len(runs[i].Tokens))
	}
	if !in.rowsFit() {
		in.noRoom++
		in.relocateUntil(end, in.rowsFit)
		// Every other session's history follows the blocks that moved.
		if err := in.settleHist(); err != nil {
			return err
		}
	}
	return in.rowsErr
}

// rowsDone ends the step's ask for its rows' room.
func (s *Instance) rowsDone() { s.rowsRuns = nil }

// rowsFit reports whether the step under way (rowsRuns, set for its
// whole run) has its rows' room on every session's view, true where none
// is; a scratch that does not build is rowsErr.
func (s *Instance) rowsFit() bool {
	var head *nn.Head
	for i := range s.rowsRuns {
		if s.rowsRuns[i].Logits {
			head = s.head
		}
	}
	for i := range s.rowsRuns {
		rr, ok := s.rowsRuns[i].sess().ld.(nn.RowsRoomer)
		if !ok || s.rowsErr != nil || s.rowsRuns[i].Instance.devCount() == 0 {
			continue
		}
		ok, err := rr.RowsRoom(s.rowsN, 1, head)
		if err != nil {
			s.rowsErr = err
			continue
		}
		if !ok {
			return false
		}
	}
	return true
}

// reserveMoving reserves need positions of se's history on s's device,
// moving blocks to the CPU, every session's history of each with it, until
// they fit (relocateUntil); false where they do not.
func (s *Instance) reserveMoving(se *Session, need int) bool {
	fits := func() bool { return s.settleHist() == nil && s.reserveKV(se, need) }
	s.relocateHistory(need, fits)
	return fits()
}

// sess is the session whose history the run reads and writes.
func (r *Run) sess() *Session {
	if r.Session != nil {
		return r.Session
	}
	return r.Instance.Session
}

// full is the error a run past its session's room is.
func (r *Run) full() error {
	if r.Session != nil {
		return errFull{r.Session.limit, r.Session.limit}
	}
	return errFull{r.Instance.maxSeq, r.Instance.reqSeq}
}

// stepRunsOn is StepRuns with every run's instance its instance and every
// session where the instance places its blocks.
func stepRunsOn(runs []Run, lone bool) ([][]float32, error) {
	rows, pictures := 0, false
	for i := range runs {
		r := &runs[i]
		if r.Instance == nil || (len(r.Tokens) == 0 && r.Spans == nil) {
			return nil, fmt.Errorf("model: run %d has no instance, or no tokens or spans", i)
		}
		for j := range runs[:i] {
			if runs[j].sess() == r.sess() {
				return nil, fmt.Errorf("model: run %d's session is in an earlier run: a session takes one run a step", i)
			}
		}
		if r.Spans != nil && len(r.Tokens) > 0 {
			return nil, fmt.Errorf("model: run %d carries tokens and spans; a chunk is one or the other", i)
		}
		if r.RowLogits != nil && (r.Spans != nil || len(r.RowLogits) < len(r.Tokens)*r.Instance.c.NVocab) {
			return nil, fmt.Errorf("model: run %d wants every row's logits into %d floats for %d tokens of a %d vocabulary",
				i, len(r.RowLogits), len(r.Tokens), r.Instance.c.NVocab)
		}
		if err := r.sess().needsLogits(); err != nil {
			return nil, fmt.Errorf("run %d: %w", i, err)
		}
		rows += len(r.Tokens)
		pictures = pictures || r.Spans != nil || r.RowLogits != nil
	}
	// Every run's instance is decoding now, as a token alone records it
	// (forward): an instance made beside it lends it its cores.
	for i := range runs {
		runs[i].Instance.touch()
	}
	// A block coming back through the step leaves its rows their room too
	// (reclaim).
	in := runs[0].Instance
	// A step wider than its devices run one in goes one instance after
	// another, each prefill in the chunks its device takes.
	fit := in.stepFit(min(rows, MaxStepRows))
	in.rowsRuns, in.rowsN, in.rowsErr = runs, fit, nil
	defer in.rowsDone()
	if err := reserveRuns(runs); err != nil {
		return nil, err
	}
	if err := roomRuns(runs, fit); err != nil {
		return nil, err
	}
	if pictures {
		return stepPictures(runs)
	}
	if ss, ok := stepper(runs, rows, fit); ok {
		return stepTogether(runs, rows, ss)
	}
	if lone && len(runs) == 1 && rows <= fit && runs[0].Instance.Steppable() {
		return stepTogether(runs, rows, runs[0].Instance.ldStep)
	}
	if routedStepper(runs, rows) {
		return stepRouted(runs, rows)
	}
	if len(runs) == 0 {
		return nil, nil
	}
	out := runs[0].Instance.stepOut(len(runs))
	for i, r := range runs {
		var lg []float32
		var err error
		if r.Session != nil {
			if err := r.Instance.use(r.Session); err != nil {
				return nil, err
			}
		}
		se := r.sess()
		se.argmaxSet = false
		switch one := len(r.Tokens) == 1 && !r.Instance.restoredTail(); {
		case one && r.Logits && (r.Draw != nil || r.Argmax):
			// The token alone, left as a joint step's head leaves it: where
			// the device holds the head, the logits stay there.
			var tok int32
			if r.Draw != nil {
				tok, err = r.Instance.ForwardSample(r.Tokens[0], r.Draw)
			} else {
				tok, err = r.Instance.ForwardGreedy(r.Tokens[0])
			}
			if err != nil {
				return nil, err
			}
			se.argmax, se.argmaxSet = tok, true
			continue
		case one:
			lg, err = r.Instance.Forward(r.Tokens[0])
		default:
			lg, err = r.Instance.Prefill(r.Tokens)
		}
		if err != nil {
			return nil, err
		}
		if r.Logits {
			out[i] = lg
		}
	}
	return out, nil
}

// stepPictures is StepRuns for a step that holds pictures: each mixed chunk
// prefills, its pictures encoded there, and the token runs then step as
// StepRuns steps them.
func stepPictures(runs []Run) ([][]float32, error) {
	out := make([][]float32, len(runs))
	var toks []Run
	var at []int
	for i, r := range runs {
		if r.Session != nil {
			if err := r.Instance.use(r.Session); err != nil {
				return nil, err
			}
		}
		switch {
		case r.RowLogits != nil:
			in, nv := r.Instance, r.Instance.c.NVocab
			in.runHid = grow32(in.runHid, len(r.Tokens)*in.c.NEmbd)
			if err := in.PrefillLogits(r.Tokens, r.RowLogits, in.runHid); err != nil {
				return nil, err
			}
			if r.Logits {
				out[i] = r.RowLogits[(len(r.Tokens)-1)*nv : len(r.Tokens)*nv]
			}
		case r.Spans != nil:
			lg, err := r.Instance.PrefillMixed(r.Spans...)
			if err != nil {
				return nil, err
			}
			if r.Logits {
				out[i] = lg
			}
		case len(r.Tokens) > 0:
			toks = append(toks, Run{Instance: r.Instance, Session: r.Session, Tokens: r.Tokens, Logits: r.Logits})
			at = append(at, i)
		}
	}
	if len(toks) == 0 {
		return out, nil
	}
	lg, err := stepRunsOn(toks, false)
	if err != nil {
		return nil, err
	}
	for j, i := range at {
		out[i] = lg[j]
	}
	return out, nil
}

// stepper is the device that can take the runs as one step of at most fit
// rows, when there is one.
func stepper(runs []Run, rows, fit int) (nn.SessionStepper, bool) {
	if len(runs) < 2 || rows > fit {
		return nil, false
	}
	s0 := runs[0].Instance
	for _, r := range runs {
		if st := r.Instance; !st.Steppable() || st.m != s0.m || st.ldCand != s0.ldCand {
			return nil, false
		}
	}
	return s0.ldStep, true
}

// Steppable reports whether this instance can take a run of StepRuns' joint arm:
// a single sequence whose every block and head run on a device that steps rows
// of different sessions together. Steppable instances of one Model on one device
// step as one; StepRuns runs any other instance alone. A caller batching sessions
// asks it per instance, so one instance placed differently does not send the whole
// step down the one-at-a-time arm. StepRefusal says why an instance is not.
func (s *Instance) Steppable() bool { return s.StepRefusal() == nil }

// StepRefusal is why this instance cannot take a run of StepRuns' joint arm, nil
// when it can (Steppable). StepRuns runs a refused instance alone, which is the
// same answer at a pass over the weights per session; this names which
// condition put it there, so a model that never steps as rows says so rather
// than reading as one that does. It allocates nothing: a step asks it of every
// Instance.
func (s *Instance) StepRefusal() error {
	switch {
	case s.ldStep == nil:
		return errStepNoDevice
	case s.emb != nil:
		return errStepEmbedder
	}
	return s.rowsRefusal()
}

// The conditions StepRefusal names.
const (
	errStepNoDevice modelError = "model: the instance's device does not step rows of different sessions (no nn.SessionStepper)"
	errStepEmbedder modelError = "model: an embedder runs no decode step"
	errStepNoRows   modelError = "model: the instance's device runs no ragged rows (no nn.RowsDevice)"
	errStepNoHead   modelError = "model: the head is not on a device"
	errStepSplit    modelError = "model: not every block of the instance is on the device"
	errStepCut      modelError = "model: a block runs cut, its routed experts on the CPU device: its rows take the routed step"
)

// routedStepper reports whether the runs can go as one routed step across
// their sessions (stepRouted): two or more instances of one model on one
// engine's devices, each RoutedSteppable, the rows within the widest batch.
// The step runs every row through each run of blocks on that run's device;
// instances of different engines run alone, which is the same answer.
func routedStepper(runs []Run, rows int) bool {
	if len(runs) < 2 || rows > MaxPrefillChunk {
		return false
	}
	s0 := runs[0].Instance
	for _, r := range runs {
		if !r.Instance.RoutedSteppable() || r.Instance.m != s0.m || r.Instance.eng.dev != s0.eng.dev {
			return false
		}
	}
	return true
}

// RoutedSteppable reports whether this instance can take a run of StepRuns'
// routed arm: a single sequence whose every block and head run on a device
// that steps rows of different sessions. Such instances of one Model step as
// rows of one pass over the weights (stepRouted),
// each row reading and writing its own session's history and recurrent state;
// StepRuns runs any other instance alone, which is the same answer. RoutedRefusal
// says why an instance is not. It allocates nothing.
func (s *Instance) RoutedSteppable() bool { return s.RoutedRefusal() == nil }

// RoutedRefusal is why this instance cannot take a run of StepRuns' routed
// arm, nil when it can (RoutedSteppable).
func (s *Instance) RoutedRefusal() error {
	c := s.c
	switch {
	case s.emb != nil:
		return errStepEmbedder
	case (s.devCount() > 0 || s.head != nil) && s.ldStep == nil:
		return errRoutedNoStepper
	case s.lo != 0 || s.hi != c.NLayer:
		return errRoutedPartial
	}
	return nil
}

// The conditions RoutedRefusal names beside StepRefusal's.
const (
	errRoutedNoStepper modelError = "model: a device that steps no rows of different sessions runs some of the instance's blocks or its head"
	errRoutedPartial   modelError = "model: the instance runs part of the model (a prediction block)"
)

// StepRows is the most rows one step of this instance's carries in one pass:
// MaxStepRows, or the narrower width the devices holding its blocks run a
// step in (nn.RowsWidther), where a card the blocks filled narrowed it. A
// wider step runs one session after another, each prefill in the chunks its
// device takes, so a caller filling steps keeps under it.
func (s *Instance) StepRows() int { return s.stepFit(MaxStepRows) }

// stepFit is how many of a step's rows, at most MaxStepRows, one pass of the
// instance's devices runs: rows, or fewer where a device holds a narrower
// width (RowsWidth asked for the rows alone, so a device builds nothing a
// step of them would not).
func (s *Instance) stepFit(rows int) int {
	if s.devCount() == 0 {
		return rows
	}
	if rw, ok := s.ld.(nn.RowsWidther); ok {
		if w := rw.RowsWidth(rows); w > 0 {
			return w
		}
	}
	return rows
}

// PromptChunk is how many prompt tokens this instance's Prefill takes in one
// chunk: a pipelined chunk when every block is on a device that crosses
// several cards (chunkOn), a device chunk on a device, the CPU's chunk
// otherwise. A caller feeding a prompt in pieces feeds pieces this wide to
// keep the path Prefill would take on the whole prompt.
func (s *Instance) PromptChunk() int {
	if s.devCount() > 0 {
		return s.chunkOn(routeView)
	}
	return s.chunkOn(routeLanes)
}

// RoutedStepRows is the rows StepRuns has run as routed steps across sessions,
// which says whether sessions really shared passes over the weights.
func (s *Instance) RoutedStepRows() int64 { return atomic.LoadInt64(&s.eng.routedStepRows) }

// stepRouted is StepRuns' routed arm: the runs' rows as one ragged pass over
// the weights (rowsRouted, the batch's own step), each row embedded and rotated at
// its own session's next position, its K and V written into and its attention
// and recurrent state read from that session's Instance. Each session's logits and
// position then move on as Prefill and Forward move them. The rows whose
// logits are wanted lead, so the head projects only them.
func stepRouted(runs []Run, rows int) ([][]float32, error) {
	s0 := runs[0].Instance
	c := s0.c
	defer s0.fr.Enter()()
	toks, pos, own, win, seq := s0.stepTok[:0], s0.stepPos[:0], s0.rowOwn[:0], s0.rowWin[:0], s0.rowSeq[:0]
	ins := s0.rowInst[:0]
	// The lists keep their capacity; the sessions are let go of, so a step
	// pins no instance past it.
	defer func() {
		clear(own)
		clear(ins)
		s0.stepTok, s0.stepPos, s0.rowOwn, s0.rowWin, s0.rowSeq = toks[:0], pos[:0], own[:0], win[:0], seq[:0]
		s0.rowInst = ins[:0]
	}()
	addRow := func(r *Run, j int) error {
		se, tok, in := r.sess(), r.Tokens[j], r.Instance
		p := se.bpos[0] + j
		if f := s0.opt.stepPosFault; f != nil {
			p = f(se.bpos[0], j, len(r.Tokens))
		}
		if int(tok) < 0 || int(tok) >= c.NVocab {
			return errToken{tok, c.NVocab}
		}
		if p >= se.limit {
			return r.full()
		}
		if s0.opt.stepShareFault {
			se, in = runs[0].sess(), runs[0].Instance
		}
		toks, pos, own, ins = append(toks, tok), append(pos, p), append(own, se), append(ins, in)
		win, seq = append(win, j == len(r.Tokens)-1), append(seq, 0)
		return nil
	}
	nlogit := 0
	for i := range runs {
		if r := &runs[i]; r.Logits {
			if err := addRow(r, len(r.Tokens)-1); err != nil {
				return nil, err
			}
			nlogit++
		}
	}
	for i := range runs {
		r := &runs[i]
		for j := range r.Tokens {
			if r.Logits && j == len(r.Tokens)-1 {
				continue
			}
			if err := addRow(r, j); err != nil {
				return nil, err
			}
		}
	}
	s0.rowOwn, s0.rowWin, s0.rowInst = own, win, ins
	// The step's scratch is the model's, lent to whichever instance leads.
	s0.borrowStep()
	defer s0.returnStep()
	lg, err := s0.rowsRouted(toks, seq, pos, nlogit, len(runs))
	if err != nil {
		return nil, err
	}
	if s0.embStep.outs != nil {
		if err := s0.embStep.pool(s0, runs); err != nil {
			return nil, err
		}
	}
	atomic.AddInt64(&s0.eng.routedStepRows, int64(rows))
	out := s0.stepOut(len(runs))
	at := 0
	lead := s0.Session
	defer func() { s0.Session = lead }()
	for i, r := range runs {
		st, k := r.Instance, len(r.Tokens)
		st.Session = r.sess()
		st.kv.note(st.bpos[0], r.Tokens...)
		if r.Logits {
			copy(st.logits, lg[at*c.NVocab:(at+1)*c.NVocab])
			out[i] = st.logits
			at++
		}
		st.advance(0, k)
		for range k {
			st.hot.endToken()
		}
		st.reap()
		// A decoding row steps its seam tuner as stepTogether's do. A tuner
		// that moves blocks onto a card takes the instance out of the host
		// step (RoutedRefusal), and StepRuns runs it alone from then on.
		if k == 1 {
			st.seamStep()
		}
		if err := st.kvCheck(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// stepTogether is StepRuns' joint arm: each row embedded and rotated at its
// own position, one device step, and each session's logits and position moved on
// as Prefill and Forward move them. The rows whose logits are wanted -- each
// such run's last -- lead, so the head projects only them (nn.Head.LogitRows).
func stepTogether(runs []Run, rows int, ss nn.SessionStepper) ([][]float32, error) {
	s0 := runs[0].Instance
	c := s0.m.Cfg
	defer s0.fr.Enter()()
	s0.growRows(rows)
	x, cs := s0.bx[:rows*c.ResidW()], s0.batchTables(rows)
	// The step's lists are s0's, reused: its rows' sessions and positions, the
	// wanted rows' logits and the slice handed back.
	sess, pos := s0.stepSess[:0], s0.stepPos[:0]
	s0.stepTok = s0.stepTok[:0]
	defer func() { s0.stepSess, s0.stepPos = clearDevs(sess), pos[:0] }()
	addRow := func(r *Run, j int) error {
		se := r.sess()
		tok, p := r.Tokens[j], se.bpos[0]+j
		if f := s0.opt.stepPosFault; f != nil {
			p = f(se.bpos[0], j, len(r.Tokens))
		}
		if int(tok) < 0 || int(tok) >= c.NVocab {
			return errToken{tok, c.NVocab}
		}
		if p >= se.limit {
			return r.full()
		}
		s0.rowsFresh = false
		sess, pos = append(sess, se.ld), append(pos, p)
		s0.stepTok = append(s0.stepTok, tok)
		return nil
	}
	// The wanted rows lead, those whose logits come back first: a row
	// wanting them, and a draw the device does not serve, which the step
	// draws on the host. The rows the device leaves a token for follow.
	rt, ok := ss.(nn.RowTokens)
	rowToks := ok && rt.RowTokens()
	nlogit, nhost, argmax, draws := 0, 0, true, false
	for i := range runs {
		if r := &runs[i]; r.Logits {
			nlogit++
			argmax = argmax && r.Argmax
			draws = draws || rowToks && !r.Argmax && r.Draw != nil && s0.drawsOnDevice(r.Draw)
		}
	}
	argmax = argmax && rowToks
	s0.stepAt = slices.Grow(s0.stepAt[:0], len(runs))[:len(runs)]
	if draws {
		s0.stepDraws = slices.Grow(s0.stepDraws[:0], nlogit)[:nlogit]
		s0.stepU = slices.Grow(s0.stepU[:0], nlogit)[:nlogit]
		s0.stepRun = slices.Grow(s0.stepRun[:0], len(runs))[:len(runs)]
		s0.stepRunU = slices.Grow(s0.stepRunU[:0], len(runs))[:len(runs)]
		defer clear(s0.stepDraws)
		defer clear(s0.stepRun)
		// Each device row's draw, its uniform taken once: its form orders
		// it among the rows.
		for i := range runs {
			if r := &runs[i]; r.Logits && !s0.rowComesHome(r, draws) {
				s0.stepRun[i], s0.stepRunU[i] = s0.rowDraw(r, false)
			}
		}
	}
	// The host's rows, then the device's by form, the forms' order with the
	// walks last (nn.RowDraw).
	for pass := range int(nn.DrawForms) + 1 {
		for i := range runs {
			r := &runs[i]
			if pass == 0 {
				s0.stepAt[i] = -1
			}
			host := s0.rowComesHome(r, draws)
			if !r.Logits || host != (pass == 0) || !host && s0.stepRun[i].Form != nn.DrawForm(pass%int(nn.DrawForms)) {
				continue
			}
			k := len(s0.stepTok)
			s0.stepAt[i] = k
			if err := addRow(r, len(r.Tokens)-1); err != nil {
				return nil, err
			}
			switch {
			case host:
				nhost++
				if draws {
					s0.stepDraws[k], s0.stepU[k] = s0.rowDraw(r, true)
				}
			default:
				s0.stepDraws[k], s0.stepU[k] = s0.stepRun[i], s0.stepRunU[i]
			}
		}
	}
	if draws && s0.opt.rowDrawFault {
		// The last drawn row of each form by the first's sampler.
		first := nhost
		for j := nhost; j < nlogit; j++ {
			if j+1 < nlogit && s0.stepDraws[j+1].Form == s0.stepDraws[j].Form {
				continue
			}
			s0.stepDraws[j] = s0.stepDraws[first]
			first = j + 1
		}
	}
	for i := range runs {
		r := &runs[i]
		for j := range r.Tokens {
			if r.Logits && j == len(r.Tokens)-1 {
				continue
			}
			if err := addRow(r, j); err != nil {
				return nil, err
			}
		}
	}
	// The rows' input rows, scale, positions and per-layer inputs through the
	// composed graph (cpuembed.go).
	bple := s0.inputSide(rows)
	if why := s0.embedRows(x, bple, s0.stepTok, pos, s0.plane(rows)); why != nn.DeclineServes {
		return nil, s0.embedDeclined(why)
	}
	// The head's Logits is s0's single-sequence destination; the step borrows
	// it for the wanted rows and hands it back. A step no row wants logits
	// from runs no head.
	var h *nn.Head
	var logits []float32
	switch {
	case nlogit > 0 && argmax:
		// Every wanted row takes its greedy token: the device's head sets
		// it, and no row's logits come back.
		h = s0.head
		keep := h.Logits
		h.RowLogits, h.Logits, h.LogitRows = false, nil, nlogit
		defer func() { h.Logits, h.LogitRows = keep, 0 }()
	case nlogit > 0:
		h = s0.head
		s0.stepLogits = slices.Grow(s0.stepLogits[:0], nlogit*c.NVocab)[:nlogit*c.NVocab]
		logits = s0.stepLogits
		keep := h.Logits
		h.RowLogits, h.Logits, h.LogitRows = true, logits, nlogit
		if draws {
			// The device draws the rows past the host's, each by its own
			// sampler, and reads back the host's logits alone.
			h.RowDraws, h.HostRows, h.Sampled = s0.stepDraws, nhost, false
		}
		defer func() {
			h.RowLogits, h.Logits, h.LogitRows = false, keep, 0
			h.RowDraws, h.HostRows, h.Sampled = nil, 0, false
		}()
	}
	s0.layerInputs(s0.bple[:rows*c.SideWidth()])
	if tr, ok := ss.(nn.TokenReader); ok {
		tr.SetTokens(s0.stepTok)
	}
	if !ss.LayersSessions(s0.lo, s0.hi, sess, pos, x, cs, h) {
		why := "no reason given"
		if e, ok := s0.ld.(nn.ErrReporter); ok {
			why = e.Err()
		}
		return nil, fmt.Errorf("model: the device refused a step of %d rows across %d sessions: %s",
			rows, len(runs), why)
	}
	out := s0.stepOut(len(runs))
	drawn := draws && h.Sampled
	lead := s0.Session
	defer func() { s0.Session = lead }()
	for i, r := range runs {
		st, k, at := r.Instance, len(r.Tokens), s0.stepAt[i]
		st.Session = r.sess()
		st.kv.note(st.bpos[0], r.Tokens...)
		st.argmaxSet = false
		switch {
		case !r.Logits:
		case argmax || draws && r.Argmax:
			st.argmax, st.argmaxSet = h.Tokens[at], true
		case drawn && at >= nhost && (h.Tokens[at] < 0 || int(h.Tokens[at]) >= c.NVocab):
			// Handed back: its survivors may pass the candidates the device
			// read, and its logits came back with the host's.
			tok, err := s0.drawReadRow(r.Draw, logits[at*c.NVocab:(at+1)*c.NVocab], true, at)
			if err != nil {
				return nil, err
			}
			st.argmax, st.argmaxSet = tok, true
			st.SampledBack++
		case drawn && at >= nhost:
			st.argmax, st.argmaxSet = h.Tokens[at], true
			s0.SampledOnDevice++
		case r.Draw != nil:
			// The row's draw on the host, in the step: the device's where it
			// was asked for it and did not draw, at the uniform it was given.
			tok, err := s0.drawReadRow(r.Draw, logits[at*c.NVocab:(at+1)*c.NVocab], draws && at >= nhost, at)
			if err != nil {
				return nil, err
			}
			st.argmax, st.argmaxSet = tok, true
		default:
			copy(st.logits, logits[at*c.NVocab:(at+1)*c.NVocab])
			out[i] = st.logits
		}
		st.advance(0, k)
		for range k {
			st.hot.endToken()
		}
		st.reap()
		// A decoding row's token is complete, so it steps the seam tuner as
		// Forward does: a session stepping as a row of a server's step loop
		// would otherwise never measure. A prompt chunk steps it no more than
		// Prefill does.
		if k == 1 {
			st.seamStep()
		}
		if err := st.kvCheck(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// drawsOnDevice reports a draw a joint step's device makes for its row
// (nn.Head.RowDraws), where WithDeviceSample does not keep it home: the
// largest logit after the penalties, a top-k draw the walk serves, or a
// draw with no top-k and no cut past top-p and min-p (nn.DrawRow,
// nn.DrawCut). Top-n-sigma, typical-p, XTC and a dynamic temperature with no
// top-k, a top-k past the walk's, Mirostat, infill, adaptive-p, DRY and a
// chain of the caller's stay home.
func (s *Instance) drawsOnDevice(smp *Sampler) bool {
	if s.opt.devSample == DeviceSampleOff {
		return false
	}
	if smp.Temp <= 0 {
		return !smp.dryOn()
	}
	if smp.Mirostat != 0 || smp.Infill || smp.staged() || smp.adaptive() || smp.TopNSigma > 0 {
		return false
	}
	n := s.c.NVocab
	if smp.TopK > 0 && smp.TopK < n {
		return smp.TopK <= nn.SampleMaxK
	}
	_, xtc := smp.xtc()
	rng, _ := smp.dyn()
	return xtc == 0 && rng <= 0 && math.IsInf(float64(smp.typical()), 1)
}

// rowComesHome reports a joint step's run whose wanted row comes home: every
// run's where nothing draws on the device, else a run wanting its logits
// and a draw the device does not make.
func (s *Instance) rowComesHome(r *Run, draws bool) bool {
	return !draws || !r.Argmax && (r.Draw == nil || !s.drawsOnDevice(r.Draw))
}

// rowDraw is r's wanted row's draw in a joint step that draws on the device,
// and the uniform and XTC chance its sampler gave the step: the largest
// logit for an argmax row and a host row (whose token is not read), else
// its form (nn.DrawArgs.Form) and its walk's words, a whole row's walk's
// at nn.SampleMaxK candidates.
func (s *Instance) rowDraw(r *Run, host bool) (nn.RowDraw, [2]float32) {
	d := nn.RowDraw{K: 1, Penalty: nn.NoPenalties(), Walk: greedyWalk()}
	smp := r.Draw
	if host || r.Argmax {
		return d, [2]float32{}
	}
	if d.Penalty = smp.penalties(); !d.Penalty.Off() {
		d.Window, d.Log = smp.window(s.c.NVocab), smp.wlog
	}
	if smp.Temp <= 0 {
		return d, [2]float32{}
	}
	u := float32(smp.uniform())
	xtc := smp.xtcDraw()
	a := s.drawArgs(smp, xtc, 0)
	d.Form, _ = a.Form(s.c.NVocab)
	d.K, d.Walk = smp.TopK, walkArgs(smp, u, xtc)
	if d.Form != nn.DrawWalk {
		// The whole row's walk over its best.
		d.K, d.Walk[0] = nn.SampleMaxK, nn.SampleMaxK
	}
	return d, [2]float32{u, xtc}
}

// drawReadRow is smp's token over a joint step's row of logits, drawn on the
// host: at the uniform the step gave the device for wanted row at where
// asked says it was asked (stepU), else as Sample draws.
func (s *Instance) drawReadRow(smp *Sampler, logits []float32, asked bool, at int) (int32, error) {
	if !asked || smp.Temp <= 0 {
		return s.Sample(smp, logits)
	}
	if t, ok := s.draw(logits, smp, s.stepU[at][0], s.stepU[at][1]); ok {
		return t, nil
	}
	return 0, s.sampleDeclined("the draw")
}

// stepOut is n nil logits slots in s's reused result slice (StepRuns).
func (s *Instance) stepOut(n int) [][]float32 {
	s.stepRes = slices.Grow(s.stepRes[:0], n)[:n]
	clear(s.stepRes)
	return s.stepRes
}

// clearDevs empties a reused list of sessions, so it pins no device the
// Instance has let go of.
func clearDevs(ds []nn.LayerRunner) []nn.LayerRunner {
	clear(ds)
	return ds[:0]
}
