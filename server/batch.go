package server

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// stepLoop is continuous batching for one loaded model, on its devices or on
// the host.
//
// A generate on a session whose every block and head are on one device, or
// whose every block and head are on the host, does not take the gates for
// itself. It becomes a ROW of the model's step loop: one goroutine that owns
// every live row's engine.Instance, and each step gathers each row's next token
// and runs them through engine.StepRuns -- one device step for all of them
// (nn.SessionStepper), or one host pass over the weights (Instance.RoutedSteppable),
// every block's weights read once, each row's history its own session's. Each
// row then
// samples its own logits with its own sampler, exactly as the one-at-a-time
// path does, and its events go to an outbox its request goroutine drains, so a
// slow client never holds up a step.
//
// The loop is recorded on the model's gates while it has rows. Nothing queues
// on a gate (gate.go), so the loop admits a waiting request as a row whenever
// it has room (Config.MaxBatchRows), and a session on the one-at-a-time path runs
// beside it, the two interleaving a step at a time rather than one waiting for
// the other to finish.
//
// A joint step is not always the faster: for each row count the loop times it
// against running the rows one session after another, in situ, and runs the
// faster (batchchoose.go; Config.JointSteps forces either).
//
// A new row's prompt is fed a chunk at a time inside the same steps
// (promptUnits): its chunk rides beside the decoding rows' tokens, so
// admission never stalls them by more than the rows it adds to a step. A
// prompt whose instance pipelines its prefill across several cards takes that
// path instead, a pipelined chunk at a time, beside the joint step.
//
// The Go work of a step that does not feed it -- each sampled token's text,
// its stop-string check where the row has none, its event -- runs on a helper
// goroutine while the step runs (stepPost), so it leaves the critical path.
type stepLoop struct {
	e  *Engine
	lm *LoadedModel
	// id is what the loop is called in its gates' queues.
	id string

	width       int
	promptChunk int

	ctx  context.Context
	quit context.CancelFunc
	done chan struct{}
	// none is a context already done, which the loop asks for a lease with
	// when its model takes turns (askCtx); turnWaits counts the rows an
	// iteration's turn refused.
	none      context.Context
	turnWaits int
	// hold is read-held while the loop serves; a test write-holds it so the
	// requests it sends pile up and are admitted together.
	hold sync.RWMutex

	mu      sync.Mutex
	waiting []*row
	// rows is every admitted row, prompting or decoding, in admission order.
	// Only the loop goroutine changes it, under mu, so the loop reads it
	// without the lock and telemetry reads it with.
	rows    []*row
	stopped bool
	wake    chan struct{}

	// shape counts admissions and retirements: a joint step the device
	// refused is not retried until the rows it was refused for change.
	shape      uint64
	refusedFor uint64
	refused    bool

	// choice says, per row count, whether a decode step runs joint or one
	// session after another (batchchoose.go).
	choice *jointChoice
	// groupChoice says, per decoding row count, whether the loop's own decode
	// groups (Config.DecodeGroups 0) step those rows or one group does: the
	// same measured choice, one group its incumbent (batchgroups.go).
	groupChoice *jointChoice

	// budget is how many prompt tokens a step carries beside decoding rows
	// (stepBudget), and apartBudget how many its chunks run apart take.
	budget, apartBudget *stepBudget
	// promptArm says whether a step's prompt chunks ride in the joint step or
	// run apart (batchapart.go); apartNs is the last step's time apart.
	promptArm *promptChoice
	apartNs   time.Duration

	// post is the helper that turns the tokens a step feeds into text and
	// events while the step runs.
	post *stepPost
	// The lists an iteration reuses: the rows it walks (finish changes
	// lp.rows), the rows a time slice may park (victimsAt) and the units it
	// steps.
	walk, cand   []*row
	units, joint []unit
	solo         []unit
	runs         []engine.Run
	// The prompting rows promptUnits walks, and their allotments.
	prompts []*row
	alloc   []int
	// sealing is the rows whose prompt a step just completed and whose
	// history the memory cache is yet to be offered (sealPrompts), with the
	// logits the prompt ended on.
	sealing []sealJob

	// chunkOf is how many prompt tokens a row's instance takes in one prefill:
	// its pipelined chunk when the instance pipelines (Instance.PromptChunk). A
	// gate replaces it to drive the pipelined arm without several cards.
	chunkOf func(*row) int

	// A gate's violations, false but in a test: feedNext feeds each decoding
	// row the token sampled for the row after it; dropMaxTokens never
	// retires a row for reaching its max_tokens; admitAll admits every
	// waiting request whatever the card has room for.
	feedNext, dropMaxTokens, admitAll bool
	// parkDropsLogits zeroes the logits a parked row holds, a violation of
	// the time slice's answer; promptsHold never parks a row in its prompt
	// for a time slice; onStarted, when set, sees each row as its prompt is
	// in.
	parkDropsLogits, promptsHold bool
	// sampleTap, when a test sets it, sees the logits a row sampled from and
	// the token that came out, for every row of the step loop. It exists so a
	// gate can compare two engines' distributions where their sampled tokens
	// may part (nothing sets it outside tests; it costs one nil check per
	// token).
	sampleTap func(temp float64, logits []float32, next int32)
	onStarted func(*row)
	// beforeQueueWait, when set, sees each row after it is submitted and
	// before its request waits for admission.
	beforeQueueWait func(*row)
	// parkFault makes every park of a time slice fail, as a device that
	// cannot take a session's history to the CPU does.
	parkFault error

	// fair is the fairness level, 0 to 100 (batchfair.go); rr turns the
	// even split of the prompt budget so its remainder rotates.
	fair, rr int
	// The moving averages of a park's, a resume's and a step's time, in
	// nanoseconds, that bound the quantum from below (stepLoop.quantum).
	parkNs, resumeNs, stepNs float64

	// groupOf is the group a decoding row's leased instance steps in, while
	// the model serves decode groups instances of their own (dealByLease).
	groupOf map[*engine.Instance]int
	// perInst counts the decoding rows each instance holds while dealByLease
	// deals them.
	perInst map[*engine.Instance]int
	// groupsCfg is Config.DecodeGroups; groups the decode groups' long-lived
	// workers, made as a model first needs them, and landed where each tells
	// the loop its step is done (batchgroups.go); refusedGroups those whose
	// step the device refused, held until no group steps. serialGroups, false
	// but in a gate's violation, runs the groups' steps one after another.
	groupsCfg     int
	groups        []*decGroup
	landed        chan *decGroup
	refusedGroups []*decGroup
	serialGroups  bool

	stats batchCounters
}

// batchCounters is what BatchStats reports; see telemetry.proto.
type batchCounters struct {
	steps, rowsStepped, jointSteps, jointRows, soloRows atomic.Int64
	maxRows, maxSessions                                atomic.Int32
	promptChunks, promptSteps                           atomic.Int64
	seals, sealNs                                       atomic.Int64
	admissions, admitWait                               atomic.Int64
	refusals, separateSteps                             atomic.Int64
	// kvWaits counts admissions put off because the card's room for history
	// was promised to the rows already admitted (stepLoop.kvRoom).
	kvWaits atomic.Int64
	// roomParks counts rows parked because their step alone had no room for
	// their history (parkForRoom).
	roomParks atomic.Int64
	// pipelinedChunks is prompt chunks that ran as a pipelined prefill
	// beside the step rather than as rows of it.
	pipelinedChunks atomic.Int64
	// parks and resumes count time slices: rows parked for a waiting
	// request, and parked rows brought back.
	parks, resumes atomic.Int64
	// parkFreed is the card's room for history, in positions, that parking
	// gave back.
	parkFreed atomic.Int64
	// shortResumes counts resumes the card took back only in part, parked
	// again to wait.
	shortResumes atomic.Int64
	// parkRefusals counts time-slice parks the session refused: the row
	// kept its place and its request ran on.
	parkRefusals atomic.Int64
	// promptRowsFed counts, per step, the prompting rows it fed: a gate reads
	// it against the prompting rows the step had.
	promptRowsFed, promptRowsHad atomic.Int64
	// postedTokens is tokens whose text and event the helper (stepPost) was
	// handed beside their step; postedBack is those of them the loop made
	// itself after the step, the helper not having reached them.
	postedTokens, postedBack atomic.Int64
	// tokenSteps counts the decode tokens a step left in place of their
	// logits (engine.Run.Argmax, engine.Run.Draw): none of their logits came
	// home.
	tokenSteps atomic.Int64
	// groupRounds counts the times the decoding rows were dealt into decode
	// groups, groupSteps the steps those groups ran (batchgroups.go).
	groupRounds, groupSteps atomic.Int64
	// maxPromptBeside is the most prompt tokens one step carried beside a
	// decoding row: the bound stepBudget keeps.
	maxPromptBeside atomic.Int64
	// The budget's trajectory over the steps beside decoding rows: how many,
	// its sum, least and most.
	budgetSteps, budgetSum, budgetMin, budgetMax atomic.Int64
	lastRefusal                                  atomic.Pointer[string]
}

// unloadedError ends a request still waiting for a row when its model goes.
// errPromptCancelled ends a row whose request left before its prompt was in
// and whose sequence started with it: no GenerateStarted is sent, the instance
// is reset, and the request returns its context's error, as a prefill
// interrupted alone does (Generate).
const errPromptCancelled serverError = "server: the request left during its prompt"

type unloadedError struct{}

func (unloadedError) Error() string {
	return "server: not found: the model was unloaded before this request got a row"
}

func (unloadedError) Unwrap() error { return ErrNotFound }

// batchWidth is the most requests the loop holds rows for: the configured
// width, bounded by the widest step a device runs across sessions
// (engine.MaxStepRows rows, each decoding session taking one). The KV each row
// needs is not part of it: a session holds its own history from creation, and
// one the device has no room for is not wholly on the device and never
// becomes a row.
func batchWidth(cfg int) int {
	if cfg <= 0 || cfg > engine.MaxStepRows {
		return engine.MaxStepRows
	}
	return cfg
}

func newStepLoop(e *Engine, lm *LoadedModel) *stepLoop {
	ctx, quit := context.WithCancel(context.Background())
	lp := &stepLoop{
		e:           e,
		lm:          lm,
		id:          "batch:" + lm.id,
		width:       batchWidth(e.cfg.MaxBatchRows),
		promptChunk: e.cfg.PromptChunk,
		choice:      newJointChoice(e.cfg.JointSteps),
		groupChoice: newJointChoice(JointMeasured),
		budget:      newStepBudget(e.cfg.StepPromptTokens, e.cfg.PromptChunk, e.cfg.StepCost),
		apartBudget: newStepBudget(e.cfg.StepPromptTokens, e.cfg.PromptChunk, e.cfg.StepCost),
		promptArm:   newPromptChoice(e.cfg.PromptSteps),
		fair:        fairLevel(e.cfg.Fairness),
		groupsCfg:   e.cfg.DecodeGroups,
		groupOf:     map[*engine.Instance]int{},
		perInst:     map[*engine.Instance]int{},
		ctx:         ctx,
		quit:        quit,
		done:        make(chan struct{}),
		wake:        make(chan struct{}, 1),
	}
	none, cancel := context.WithCancel(context.Background())
	cancel()
	lp.none = none
	lp.post = newStepPost(&lp.stats.postedTokens, &lp.stats.postedBack)
	lp.apartBudget.cur = max(lp.apartBudget.cur, lp.apartBudget.ceiling/apartStart)
	lp.chunkOf = func(r *row) int {
		n := 0
		r.s.in().With(func(in *engine.Instance) { n = in.PromptChunk() })
		return n
	}
	go lp.run()
	return lp
}

// row is one generate inside the loop.
type row struct {
	s *Session
	// shared says a step the row ran in carried another row: its decode's
	// time is not one sequence's steps (LoadedModel.observe).
	shared bool
	ids    []int32
	// total is the positions of the row's prompt, the history's unfed token
	// among them: len(ids), or for a prompt of spans (bySpans) what they take,
	// a picture's rows included. rest is the spans not yet fed.
	total     int
	bySpans   bool
	rest      []model.Span
	reset     bool
	echo      bool
	ephemeral bool
	// tools reads the row's tool calls (Started.Tools).
	tools    *model.ToolStream
	sampler  engine.Sampler
	logprobs *engine.Logprobs // nil unless the request asked for logprobs
	// sampled reads them after every sampler (GenerateOptions.PostSampling).
	sampled bool
	// con is the row's place in its grammar and its logit bias, nil for a row
	// with neither: its mask is taken on the logits its step read back, so
	// the row never leaves them on the device. maskSkip, set by a gate,
	// leaves the mask off at that step.
	con      *constraint
	maskSkip int
	// promptLP is the log-probability of each token of the prompt under the
	// rows before it, where the request echoes its prompt with log-probabilities
	// (Echo and Logprobs): the prompt's chunks then run apart, each writing every
	// row's logits into rowBuf (engine.Run.RowLogits).
	promptLP  []*TokenLogprob
	rowBuf    []float32
	maxTokens int
	ignoreEOS bool
	// stops says the row has stop strings, a prediction time or an
	// indentation: a token's text then decides whether it is fed, so it is
	// produced before the step, not beside it.
	stops       bool
	predictTime time.Duration
	indent      indentRule
	// progress has the row's prompt send its EventProgress
	// (GenerateOptions.Progress).
	progress bool
	stream   *streamText
	enqueued time.Time
	depth    int32
	// restored is the prompt positions the memory cache gave the row before
	// it was queued (Instance.RestorePrompt); its prompt is fed from there. seal
	// has the row's prompt offered to the store once it has run.
	restored int
	seal     bool
	// history is how many of ids open the prompt as the history's unfed
	// token (Session.unfed), not the request's; unfed says the row ended
	// keeping its last token unrun.
	history int
	unfed   bool
	// from is the leading positions of the prompt that rebuild a named
	// session's history for one of its choices (GenerateOptions.from): the
	// request's own prompt, and its counts, start after them.
	from int
	// fresh says the row's sequence starts with its prompt (no
	// continue_session), so a prompt cut short is reset rather than kept.
	fresh bool
	// prio is the request's priority (1 for jitllm_priority "high"); since
	// is when it began waiting: its arrival, or when it was last parked.
	prio  int
	since time.Time
	// groups is the request's bound on the loop's decode groups, 0 none
	// (GenerateOptions.DecodeGroups).
	groups int

	// admitted closes when the loop takes the row; done when it lets go of
	// the row for good, after its last event is in the outbox.
	admitted  chan struct{}
	done      chan struct{}
	cancelled atomic.Bool

	// The loop goroutine's own half, written before admitted or done closes
	// and read by the request goroutine only after.
	waited      time.Duration
	fed         int
	begun       bool
	logits      []float32
	next        [1]int32
	out         []int32
	n           int
	promptStart time.Time
	prefill     time.Duration
	decodeStart time.Time
	result      rowResult
	// A time slice's state (batchfair.go): the tokens since the row was
	// admitted or resumed, r.n at its last resume, whether it is parked, and
	// the logits it holds while parked.
	slice, resumedAt int
	parked           bool
	held             []float32
	// tok is the token the row's last step left in place of its logits
	// (engine.Run.Argmax, engine.Run.Draw), set where tokSet: what the next
	// token is taken from when the step read no logits back, held through a
	// park as the logits are.
	tok    int32
	tokSet bool
	// refeed says the row's next token was sampled and sent before a step
	// that had no room for it: the row feeds that token again on resume.
	refeed bool
	// startStep is the loop's step count when the row's prompt was in.
	startStep int64

	omu    sync.Mutex
	events []Event
	notify chan struct{}
}

type rowResult struct {
	reason FinishReason
	stop   string
	n      int
	decode time.Duration
	err    error
}

func (r *row) prompting() bool { return r.fed < r.total }

// progressed sends the row's prompt progress when it asked
// (GenerateOptions.Progress): what it has fed of its prompt, what the memory
// cache restored counted fed.
func (r *row) progressed() {
	if r.progress {
		r.push(Event{Kind: EventProgress, Progress: &Progress{Total: r.total, Cached: r.restored, Done: r.fed,
			Elapsed: time.Since(r.promptStart)}})
	}
}

func (r *row) push(ev Event) {
	r.omu.Lock()
	r.events = append(r.events, ev)
	r.omu.Unlock()
	select {
	case r.notify <- struct{}{}:
	default:
	}
}

func (r *row) take() []Event {
	r.omu.Lock()
	defer r.omu.Unlock()
	evs := r.events
	r.events = nil
	return evs
}

func (r *row) isDone() bool {
	select {
	case <-r.done:
		return true
	default:
		return false
	}
}

// joins says whether a generate on s runs as a row of the model's step loop.
// The caller holds s.mu. A session that is not wholly on one device runs alone
// on its gates as before. One that is, and whose history then outgrows the
// card, is refused the joint step (the tier cannot append its page) and runs
// that token alone, where Instance.Forward hands a block to the host
// (SetRelocate); from then on it is stepped alone.
func (e *Engine) joins(s *Session) *stepLoop {
	lp := s.lm.loop
	if lp == nil || !s.joinable() {
		return nil
	}
	return lp
}

// hasStop says whether stops holds a stop string that can match: an empty
// one never does (streamText.push skips it).
func hasStop(stops []string) bool {
	for _, x := range stops {
		if x != "" {
			return true
		}
	}
	return false
}

// stepsJointly says whether st can take a run of a joint step: wholly on one
// device that steps sessions together, or wholly on the host.
func stepsJointly(st *engine.Instance) bool { return st.Steppable() || st.RoutedSteppable() }

// submit queues r for a row, recording in r.depth how many requests were
// ahead -- under the lock, since the loop may admit r and read it at once.
func (lp *stepLoop) submit(r *row) error {
	lp.mu.Lock()
	if lp.stopped {
		lp.mu.Unlock()
		return unloadedError{}
	}
	lp.waiting = append(lp.waiting, r)
	r.depth = int32(len(lp.waiting) - 1)
	r.s.queuePos.Store(r.depth + 1)
	r.s.queued(v1.QueueState_QUEUE_STATE_WAITING, v1.WaitReason_WAIT_REASON_UNSPECIFIED)
	lp.mu.Unlock()
	select {
	case lp.wake <- struct{}{}:
	default:
	}
	return nil
}

// withdraw takes r back out of the queue, reporting false when the loop has
// already admitted it.
func (lp *stepLoop) withdraw(r *row) bool {
	lp.mu.Lock()
	defer lp.mu.Unlock()
	for i, w := range lp.waiting {
		if w == r {
			lp.waiting = append(lp.waiting[:i], lp.waiting[i+1:]...)
			lp.renumber()
			return true
		}
	}
	return false
}

// renumber republishes every waiting session's queue position. lp.mu held.
func (lp *stepLoop) renumber() {
	for i, w := range lp.waiting {
		w.s.queuePos.Store(int32(i + 1))
	}
}

// queued publishes where s's request stands in the loop and why it waits.
func (s *Session) queued(st v1.QueueState, why v1.WaitReason) {
	s.queueState.Store(int32(st))
	s.waitReason.Store(int32(why))
}

// leftQueue is queued for a request the loop let go of.
func (s *Session) leftQueue() {
	s.queuePos.Store(0)
	s.queued(v1.QueueState_QUEUE_STATE_UNSPECIFIED, v1.WaitReason_WAIT_REASON_UNSPECIFIED)
}

// held publishes why the queue's head r was not admitted, and that every
// request behind it waits on it. lp.mu held.
func (lp *stepLoop) held(why v1.WaitReason) {
	for i, w := range lp.waiting {
		st := v1.QueueState_QUEUE_STATE_WAITING
		if w.parked {
			st = v1.QueueState_QUEUE_STATE_PARKED
		}
		if i > 0 {
			why = v1.WaitReason_WAIT_REASON_BEHIND
		}
		w.s.queued(st, why)
	}
}

// close stops the loop. The model's sessions are closed first (UnloadModel,
// Engine.Close), so no row is live; a request still waiting for one ends with
// unloadedError.
func (lp *stepLoop) close() {
	lp.mu.Lock()
	lp.stopped = true
	waiting := lp.waiting
	lp.waiting = nil
	lp.mu.Unlock()
	lp.quit()
	<-lp.done
	lp.post.close()
	for _, g := range lp.groups {
		close(g.start)
	}
	for _, r := range waiting {
		r.result.err = unloadedError{}
		close(r.done)
	}
}

func (lp *stepLoop) run() {
	defer close(lp.done)
	for lp.awaitWork() {
		gs := lp.e.gatesFor(lp.lm.gateIDs())
		lp.hold.RLock()
		gs.acquire(lp.id)
		lp.serve()
		gs.release()
		lp.hold.RUnlock()
	}
}

// awaitWork blocks until a request is waiting, reporting false when the loop
// is stopping.
func (lp *stepLoop) awaitWork() bool {
	for {
		lp.mu.Lock()
		n := len(lp.waiting)
		lp.mu.Unlock()
		if n > 0 {
			return true
		}
		select {
		case <-lp.wake:
		case <-lp.ctx.Done():
			return false
		}
	}
}

// serve runs steps until no row is left, admitting rows as they come.
func (lp *stepLoop) serve() {
	for {
		if lp.ctx.Err() != nil {
			for len(lp.rows) > 0 {
				lp.finish(lp.rows[0], FinishCancelled, "", nil)
			}
			return
		}
		lp.admit()
		if len(lp.rows) == 0 {
			return
		}
		lp.iterate()
	}
}

// admit moves waiting requests into rows while there is room: a free row,
// and on a device room on the card for the row's history (kvRoom).
func (lp *stepLoop) admit() {
	lp.mu.Lock()
	defer lp.mu.Unlock()
	lp.dropParked()
	lp.order()
	room, page, promised := lp.kvRoom()
	blocked := func(need int) bool {
		return len(lp.rows) >= lp.width || page > 0 && len(lp.rows) > 0 && need > room && !lp.admitAll
	}
	if len(lp.waiting) > 0 {
		why := v1.WaitReason_WAIT_REASON_UNSPECIFIED
		for len(lp.waiting) > 0 {
			r := lp.waiting[0]
			need := rowPages(r, 0, page) * page
			if blocked(need) {
				// A time slice: rows past their quantum make way (batchfair.go).
				vs := lp.victims(r, need, room, page)
				for _, v := range vs {
					if lp.parkRow(v) != nil {
						// The session kept its history where it was, so the
						// row keeps its place and runs another slice before
						// it is asked again; the request waits. A park is a
						// courtesy to the queue, never a reason to fail the
						// request it would have preempted.
						v.slice = 0
						lp.stats.parkRefusals.Add(1)
					}
				}
				if len(vs) > 0 {
					room, page, promised = lp.kvRoom()
					need = rowPages(r, 0, page) * page
				}
			}
			if len(lp.rows) >= lp.width {
				why = lp.waitWhy(need, room, page, v1.WaitReason_WAIT_REASON_NO_ROW)
				break
			}
			if blocked(need) {
				lp.stats.kvWaits.Add(1)
				why = lp.waitWhy(need, room, page, v1.WaitReason_WAIT_REASON_NO_ROOM)
				break
			}
			lp.waiting = lp.waiting[1:]
			r.s.queuePos.Store(0)
			r.s.queued(v1.QueueState_QUEUE_STATE_ADMITTED, v1.WaitReason_WAIT_REASON_UNSPECIFIED)
			if r.parked {
				if err := lp.resumeRow(r); err != nil {
					lp.mu.Unlock()
					lp.finish(r, FinishError, "", err)
					lp.mu.Lock()
					continue
				}
				if !r.s.joinable() && len(lp.rows) > 0 {
					// The card took back fewer of its blocks than it had: a
					// split row steps alone and re-streams its history every
					// token, and holds none of the card's room, so more would
					// be admitted behind it. It parks again and waits for
					// rows to retire; alone on the card it runs split.
					if lp.e.parkLocked(r.s) == nil {
						r.parked = true
						lp.stats.shortResumes.Add(1)
						lp.waiting = append([]*row{r}, lp.waiting...)
						why = v1.WaitReason_WAIT_REASON_NO_ROOM
						break
					}
					// Refused, it runs split rather than fail.
					lp.stats.parkRefusals.Add(1)
				}
			} else {
				r.waited = time.Since(r.enqueued)
				lp.stats.admissions.Add(1)
				lp.stats.admitWait.Add(int64(r.waited))
				close(r.admitted)
				if r.logits != nil {
					// A whole-prompt hit: nothing of the prompt is left to run.
					r.progressed()
					lp.promptIn(r, r.logits)
				}
			}
			room -= need
			promised += need
			r.slice = 0
			lp.rows = append(lp.rows, r)
			lp.shape++
		}
		lp.renumber()
		lp.held(why)
	}
	if page > 0 {
		lp.lm.gpuTier().PromiseKV(promised)
	}
}

// admitLookahead is the most generated positions admission promises a row
// beyond its prompt. A row's max_tokens is a bound, not a forecast (an
// unbounded chat request's is the context), so promising all of it would
// admit one row at a time; past the lookahead a row grows into whatever room
// is left, and on a full card its oldest pages go to host memory and stream back
// (kvevict.go), as before there was admission. Parking the newest rows whole
// when the card fills is the upgrade; a time slice (batchfair.go) parks rows
// only for a request waiting to be admitted.
const admitLookahead = 512

// rowPages is the pages of history row r takes once its prompt and its
// promised generation are in, less those of its first pos positions, which
// it already holds. A page of 0 prices nothing.
func rowPages(r *row, pos, page int) int {
	if page <= 0 {
		return 0
	}
	end := r.total + min(max(r.maxTokens, 0), r.resumedAt+admitLookahead)
	if m := r.s.ms.Limit(); m > 0 {
		end = min(end, m)
	}
	return max((end+page-1)/page-(pos+page-1)/page, 0)
}

// kvRoom is admission's budget, in positions: the card's room for history
// (gpu.GPU.KVRoom) less promised, what the admitted rows are still promised,
// and the page both are counted in. A page of 0 is no bound: a model on the
// host, or no history on the card to price.
//
// Admission keeps the rows' histories on the card. A row admitted past the
// room would send the oldest pages of others to host memory, and every step
// then re-streams the evicted prefixes, a Sync a pass (172 of 256 requests
// failed at 64 concurrent on a V100 when such a step was refused and every row
// ran alone). A row that does not fit waits for the
// rows ahead of it to retire, or above fairness level 0 for rows past their
// time slice to be parked (batchfair.go); the first row is
// always admitted, so nothing waits on a card that holds none. The promise
// goes to the tier too (gpu.GPU.PromiseKV), so a batched scratch built
// after admission does not take the pages it was made on.
func (lp *stepLoop) kvRoom() (room, page, promised int) {
	g := lp.lm.gpuTier()
	if g == nil {
		return 0, 0, 0
	}
	room, page = g.KVRoom()
	if page == 0 {
		return 0, 0, 0
	}
	for _, r := range lp.rows {
		pos := r.s.ms.Pos()
		if r.reset && !r.begun {
			pos = 0 // its instance's old history goes at its first chunk
		}
		promised += rowPages(r, pos, page) * page
	}
	return room - promised, page, promised
}

// started queues a row's GenerateStarted (and its echo) once its prompt is in.
func (r *row) started() {
	lm := r.s.lm
	devBlocks := instBlocks(lm)
	r.push(Event{Kind: EventStarted, Started: &Started{
		SessionID:    r.s.id,
		ModelID:      lm.id,
		Ephemeral:    r.ephemeral,
		PromptTokens: r.total - r.history - r.from,
		Restored:     max(r.restored-r.from, 0),
		QueuedFor:    r.waited,
		QueueDepth:   r.depth,
		DeviceBlocks: devBlocks,
		CPUBlocks:    lm.m.Cfg.NLayer - devBlocks,
		DeviceIDs:    lm.devIDs(),
		Prefill:      r.prefill,
		Execution:    ExecutionParallel,
		Batched:      true,
		Tools:        r.tools,
	}})
	if r.echo {
		r.push(Event{Kind: EventToken, Token: &Token{ID: -1, Text: lm.m.Vocab.Decode(r.ids[r.history+r.from:]), Index: -1}})
		// The prompt's log-probabilities ride on tokens of no text after it.
		if len(r.promptLP) > 0 {
			for _, tl := range r.promptLP[r.from:] {
				r.push(Event{Kind: EventToken, Token: &Token{ID: -1, Index: -1, Logprob: tl}})
			}
		}
	}
	r.decodeStart = time.Now()
}

// unit is one row's part of a step: its next tokens -- the one it sampled, or
// a chunk of its prompt -- and whether the logits after them are wanted.
type unit struct {
	r      *row
	tokens []int32
	// spans is a chunk of a prompt of spans, n the positions it takes: a
	// chunk is one or the other, tokens or spans (engine.Run).
	spans []model.Span
	n     int
	// rows is where the chunk's every row's logits go (engine.Run.RowLogits),
	// for a prompt that reads its own distribution.
	rows   []float32
	logits bool
	// argmax is a decoding row that takes its greedy token alone
	// (stepLoop.argmaxRow): its step may leave the logits on the device.
	argmax bool
	// draw is a decoding row's sampler where its next token is all it reads
	// of the logits (stepLoop.drawRow): a step it takes alone draws it.
	draw   *engine.Sampler
	prompt bool
	// alone is a prompt chunk that runs as its instance's own prefill, never
	// as rows of the joint step: a pipelined chunk (piped), or one the step's
	// prompt arm runs apart.
	alone, piped bool
}

// spanChunk is the first spans of rest that take about k positions, and how
// many they take. A token span is cut where k ends; a span of rows never is
// (its grid, taps and bidirectional run are the span's), so one that does not
// fit goes in the next chunk, and one that starts a chunk goes whole whatever
// k is.
func spanChunk(rest []model.Span, k, nEmbd int) ([]model.Span, int) {
	n := 0
	for i, sp := range rest {
		w := sp.N(nEmbd)
		switch {
		case w == 0:
		case sp.Rows():
			if n > 0 && n+w > k {
				return rest[:i], n
			}
			n += w
		case n >= k:
			return rest[:i], n
		case n+w > k:
			take := k - n
			return append(rest[:i:i], model.Span{Tokens: sp.Tokens[:take]}), k
		default:
			n += w
		}
	}
	return rest, n
}

// width is the positions the unit feeds.
func (u unit) width() int {
	if u.spans != nil {
		return u.n
	}
	return len(u.tokens)
}

// run is the unit as an engine.Run.
func (u unit) run() engine.Run {
	return engine.Run{Session: u.r.s.ms, Tokens: u.tokens, Spans: u.spans, Logits: u.logits, Argmax: u.argmax, Draw: u.draw}
}

// iterate runs one step: every decoding row's next token, and as much of the
// admitted prompts as the step has room for, in one engine.StepRuns.
func (lp *stepLoop) iterate() {
	lp.turnWaits = 0
	// A move between devices a decoding row's session asked for is prepared
	// and committed here, between two steps, as the one-at-a-time path does
	// between two tokens (Engine.MoveBlocks): the loop is what holds the
	// row's Instance.
	for _, r := range lp.rows {
		if !r.prompting() {
			r.s.serveMove(false)
		}
	}
	grouped := 0
	if n := lp.groupCount(); n > 1 {
		if grouped = len(lp.rows); lp.grouping(grouped) {
			lp.sealPrompts()
			lp.decodeGroupedTimed(n, grouped)
			return
		}
	}
	units := lp.decodeUnits()
	decoding := len(units)
	apart := lp.prompting() && lp.promptArm.apart()
	budget, room := lp.promptChunk, engine.MaxStepRows-decoding
	if apart {
		room = lp.promptChunk
	}
	if decoding > 0 {
		bud := lp.budget
		if apart {
			bud = lp.apartBudget
		}
		budget = bud.tokens()
		lp.stats.noteBudget(budget)
	}
	units = lp.promptUnits(units, min(budget, room), apart)
	lp.units = units
	if len(units) == 0 {
		lp.sealPrompts()
		if lp.turnWaits > 0 {
			lp.awaitTurn()
		}
		return
	}
	rows := 0
	for _, u := range units {
		rows += u.width()
	}
	lp.stats.steps.Add(1)
	lp.stats.rowsStepped.Add(int64(rows))
	lp.stats.maxRows.Store(max(lp.stats.maxRows.Load(), int32(rows)))
	lp.stats.maxSessions.Store(max(lp.stats.maxSessions.Load(), int32(len(units))))
	if decoding > 0 && decoding < len(units) {
		lp.stats.promptSteps.Add(1)
	}
	if lp.feedNext && decoding > 1 {
		first := units[0].tokens[0]
		for i := range decoding - 1 {
			units[i].tokens[0] = units[i+1].tokens[0]
		}
		units[decoding-1].tokens[0] = first
	}
	prompt := 0
	for _, u := range units[decoding:] {
		if !u.piped {
			prompt += u.width()
		}
	}
	if decoding > 0 {
		lp.stats.maxPromptBeside.Store(max(lp.stats.maxPromptBeside.Load(), int64(prompt)))
	}
	// The tokens this step feeds become text and events while it runs.
	lp.post.start()
	// A prompt the last step completed is sealed once its first token is
	// sampled and handed to the helper, before this step moves its history.
	lp.sealPrompts()
	t0 := time.Now()
	lp.step(units)
	d := time.Since(t0)
	lp.observePrompt(apart, decoding, prompt, d)
	if decoding > 0 {
		lp.stepNs = ewma(lp.stepNs, float64(d))
	}
	if grouped > 0 {
		lp.groupChoice.observe(grouped, true, d)
	}
	lp.post.wait()
}

// sealJob is a row whose prompt just ran, and the logits it ended on.
type sealJob struct {
	r      *row
	logits []float32
}

// sealPrompts offers each completed prompt's history to the memory cache
// (Instance.SealPrompt). It runs after the rows' first tokens are sampled and
// before the step that moves their history, outside the time the step budget
// and the fairness quantum are fitted to, so the first token is not held
// behind it.
func (lp *stepLoop) sealPrompts() {
	for i, j := range lp.sealing {
		if j.r == nil || j.r.isDone() {
			continue // the loop never touches a retired row's instance
		}
		lp.sealing[i].r = nil
		if err := lp.seal(j); err != nil {
			lp.finish(j.r, FinishError, "", err)
		}
	}
	clear(lp.sealing)
	lp.sealing = lp.sealing[:0]
}

// sealOwed seals r's prompt where its seal is still owed: a row retired at
// its first token is sealed before the loop lets its instance go.
func (lp *stepLoop) sealOwed(r *row) error {
	for i, j := range lp.sealing {
		if j.r == r {
			lp.sealing[i].r = nil
			return lp.seal(j)
		}
	}
	return nil
}

func (lp *stepLoop) seal(j sealJob) error {
	in, err := j.r.s.ms.Hold(lp.ctx, engine.PhasePrefill)
	if err != nil {
		return err
	}
	t0 := time.Now()
	err = in.SealPrompt(j.logits)
	lp.stats.sealNs.Add(int64(time.Since(t0)))
	lp.stats.seals.Add(1)
	j.r.s.ms.Unhold(in)
	return err
}

// decodeUnits samples every decoding row's next token from the logits its
// last step left, retires the rows that end here, and returns the rest's
// tokens to step.
//
// The order per row is the one-at-a-time path's per token, so a batched
// generate stops on the same token, with the same position, as one alone: a
// cancel is honoured before sampling, max_tokens before sampling, an EOG
// token is never fed (unless the row ignores it, and then it is a token like
// any other), and a stop string ends the row before its token is fed.
func (lp *stepLoop) decodeUnits() []unit {
	units := lp.units[:0]
	lp.walk = append(lp.walk[:0], lp.rows...)
	for _, r := range lp.walk {
		if r.prompting() {
			continue
		}
		if r.refeed {
			r.refeed = false
			units = append(units, lp.decodeUnit(r))
			continue
		}
		if lp.nextToken(r) {
			units = append(units, lp.decodeUnit(r))
		}
	}
	return units
}

// nextToken samples decoding row r's next token into r.next from the logits
// its last step left, reporting false when r ends here instead (decodeUnits
// has the order).
func (lp *stepLoop) nextToken(r *row) bool {
	vocab := lp.lm.m.Vocab
	if r.cancelled.Load() {
		lp.finish(r, FinishCancelled, "", nil)
		return false
	}
	if r.n >= r.maxTokens && !lp.dropMaxTokens {
		lp.finish(r, FinishMaxTokens, "", nil)
		return false
	}
	next := r.tok
	var tlp *TokenLogprob
	// A token its step left, with nothing reading the row, needs the
	// instance no more.
	if !r.tokSet || !lp.drawRow(r) {
		in, err := r.s.ms.Hold(lp.askCtx(), engine.PhaseGenerate)
		if err != nil {
			if !lp.notYet(err) {
				lp.finish(r, FinishError, "", err)
			}
			return false
		}
		lg := r.logits
		if r.con != nil && r.n+1 != r.maskSkip {
			lg, err = r.con.mask(in, r.logits)
		}
		if err == nil && !r.tokSet {
			next, err = in.Sample(&r.sampler, lg)
		}
		switch {
		case err == nil && r.sampled:
			// The distribution the draw drew from, the grammar's mask in it.
			tlp, err = takeSampled(in, r.logprobs, vocab, &r.sampler, lg, next)
		case err == nil:
			tlp, err = takeLogprob(in, r.logprobs, vocab, r.logits, next)
		}
		r.s.ms.Unhold(in)
		if err != nil {
			lp.finish(r, FinishError, "", err)
			return false
		}
	}
	if lp.sampleTap != nil {
		lp.sampleTap(r.sampler.Temp, r.logits, next)
	}
	r.sampler.Observe(next)
	if r.con != nil && !r.con.accept(next) {
		if r.n+1 != r.maskSkip {
			lp.finish(r, FinishError, "", fmt.Errorf("server: token %d is outside the grammar its mask allowed", next))
			return false
		}
		r.con.m = nil // the gate's break: the reply leaves its grammar
	}
	if (!r.ignoreEOS || r.con != nil && r.con.m != nil) && vocab.IsEOG(next) {
		lp.finish(r, FinishEOS, "", nil)
		return false
	}
	r.out = append(r.out, next)
	// The reply's last token is kept and not run: no step follows it for
	// the helper to make its text beside.
	last := r.n+1 >= r.maxTokens && !lp.dropMaxTokens
	if !r.stops && !last {
		// No stop string can end the row here, so its text is not
		// needed to decide the step: the helper makes it while the
		// step runs.
		lp.post.add(r, next, r.n, tlp)
	} else {
		chunk, hit, match := r.stream.push(r.out)
		r.push(Event{Kind: EventToken, Token: &Token{ID: next, Text: chunk, Think: r.stream.thought(), Index: r.n,
			Logprob: tlp}})
		if hit {
			r.n++
			lp.finish(r, FinishStop, match, nil)
			return false
		}
		if r.indent.short(chunk) || pastPredictTime(r.predictTime, r.decodeStart, chunk) {
			r.n++
			lp.finish(r, FinishMaxTokens, "", nil)
			return false
		}
	}
	if last {
		// Run only by what continues the history.
		r.n++
		r.unfed = true
		lp.finish(r, FinishMaxTokens, "", nil)
		return false
	}
	r.next[0] = next
	return true
}

// argmaxRow reports a row whose next token is its logits' largest and
// nothing else reads them: a greedy sampler with nothing moving the row, no
// logprobs, no mask or bias and no tap.
func (lp *stepLoop) argmaxRow(r *row) bool {
	return r.sampler.Argmax() && lp.drawRow(r)
}

// drawRow reports a row whose sampler is the only reader of its logits: no
// logprobs, no post-sampling probabilities, no grammar mask or logit bias
// and no tap.
func (lp *stepLoop) drawRow(r *row) bool {
	return r.logprobs == nil && !r.sampled && r.con == nil && lp.sampleTap == nil
}

// decodeUnit is decoding row r's unit for its next token, r.next.
func (lp *stepLoop) decodeUnit(r *row) unit {
	u := unit{r: r, tokens: r.next[:], logits: true, argmax: lp.argmaxRow(r)}
	if lp.drawRow(r) {
		u.draw = &r.sampler
	}
	return u
}

// promptUnits is admission: the admitted prompts' next chunks, the fairness
// level's share of the budget split evenly across a window of them (allot) and the rest oldest first,
// at most budget tokens in all, or a token a prompt of the window when there
// are more prompts than that. They ride in the step the decoding rows take
// (engine.StepRuns), each chunk as rows of its own session at its next
// positions, so a new prompt never holds the decoding rows up by more than the
// rows it adds to one step; where the step's prompt arm runs them apart
// (apart, batchapart.go), each runs as its session's own prefill beside it. A
// chunk that ends its prompt wants its logits --
// the row samples from them at the next step; one that does not costs no head
// projection.
//
// A row whose instance pipelines its prefill across several cards (chunkOf
// wider than a joint step, engine.MaxStepRows) takes a pipelined chunk
// instead, run alone beside the joint step, so its cards overlap as they
// would on the prompt alone; the decoding rows wait one pipelined chunk rather than the prompt.
// One such chunk a step, the oldest.
func (lp *stepLoop) promptUnits(units []unit, budget int, apart bool) []unit {
	piped := false
	lp.walk = append(lp.walk[:0], lp.rows...)
	for _, r := range lp.walk {
		if !r.prompting() {
			continue
		}
		// A request that left mid-prompt is not fed the rest. One whose
		// sequence starts here sends no GenerateStarted and gives its instance
		// back reset, as a prefill interrupted alone does; one that continues
		// a sequence, or never began its prompt, keeps its history as it is.
		if r.cancelled.Load() && (r.fresh || !r.begun) {
			if r.fresh {
				r.s.reset(lp.ctx)
			}
			lp.finish(r, FinishCancelled, "", errPromptCancelled)
			continue
		}
		// A continuing request that left mid-prompt ends here, its history
		// holding what was fed, as a cancel mid-decode leaves it.
		if r.cancelled.Load() {
			if r.begun {
				r.prefill = time.Since(r.promptStart)
			}
			r.started()
			lp.finish(r, FinishCancelled, "", nil)
			continue
		}
		pipe := lp.chunkOf(r)
		k := 0
		if !piped && !r.bySpans && pipe > engine.MaxStepRows && r.total-r.fed > lp.promptChunk {
			piped = true
			k = -min(pipe, r.total-r.fed) // a pipelined chunk, marked negative
		}
		lp.prompts = append(lp.prompts, r)
		lp.alloc = append(lp.alloc, k)
	}
	lp.allot(budget, apart)
	for i, r := range lp.prompts {
		k, pipelined := lp.alloc[i], lp.alloc[i] < 0
		if pipelined {
			k = -k
		}
		if k == 0 {
			continue
		}
		if !r.begun {
			if r.reset {
				r.s.reset(lp.ctx)
			}
			r.begun, r.promptStart = true, time.Now()
			r.progressed()
		}
		if r.bySpans {
			chunk, n := spanChunk(r.rest, k, lp.lm.m.Cfg.NEmbd)
			units = append(units, unit{r: r, spans: chunk, n: n, logits: r.fed+n == r.total, prompt: true, alone: apart})
			continue
		}
		u := unit{r: r, tokens: r.ids[r.fed : r.fed+k], logits: r.fed+k == r.total,
			prompt: true, alone: pipelined || apart, piped: pipelined}
		if r.promptLP != nil {
			// The rows' logits are read back a chunk at a time, a bounded buffer
			// of them, and the chunk runs as its own prefill.
			k = min(k, promptRowsChunk)
			nv := lp.lm.m.Cfg.NVocab
			if len(r.rowBuf) < k*nv {
				r.rowBuf = make([]float32, k*nv)
			}
			u.tokens, u.logits, u.alone, u.rows = r.ids[r.fed:r.fed+k], r.fed+k == r.total, true, r.rowBuf[:k*nv]
		}
		units = append(units, u)
	}
	if n := len(lp.prompts); n > 0 {
		fed := 0
		for _, k := range lp.alloc {
			if k != 0 {
				fed++
			}
		}
		lp.stats.promptRowsHad.Add(int64(n))
		lp.stats.promptRowsFed.Add(int64(fed))
	}
	clear(lp.prompts)
	lp.prompts, lp.alloc = lp.prompts[:0], lp.alloc[:0]
	return units
}

// allot shares budget prompt tokens across lp.prompts into lp.alloc (a
// pipelined chunk, already negative, takes none).
// The fairness level's share (fairShare) goes evenly to the prompts admitted
// after the oldest, as many as its window (fairWindow), at least a token
// each, its remainder turning round from step to step; the rest goes oldest
// first, as at level 0, so a prompt whose rest fits its turn ends at its last
// row. Prompts past the window wait their turn as at level 0. A step whose
// chunks run apart (apart) feeds as at level 0: each chunk apart reads the
// weights again.
func (lp *stepLoop) allot(budget int, apart bool) {
	var plain int
	for _, k := range lp.alloc {
		if k == 0 {
			plain++
		}
	}
	if win := min(plain-1, fairWindow(lp.fair)); win > 0 && !apart {
		share := min(max(fairShare(lp.fair, budget), win), max(budget, win))
		budget = max(budget, win)
		per, rem := share/win, share%win
		j := -1 // the oldest plain prompt is not in the window
		for i, r := range lp.prompts {
			if lp.alloc[i] != 0 {
				continue
			}
			if j++; j == 0 {
				continue
			}
			if j > win {
				break
			}
			k := per
			if (j-1+win-lp.rr%win)%win < rem {
				k++
			}
			k = min(k, r.total-r.fed, budget)
			lp.alloc[i] = k
			budget -= k
		}
		lp.rr++
	}
	for i, r := range lp.prompts {
		if budget <= 0 {
			break
		}
		if lp.alloc[i] < 0 {
			continue
		}
		k := min(budget, r.total-r.fed-lp.alloc[i])
		lp.alloc[i] += k
		budget -= k
	}
}

// step runs the units: those of sessions wholly on the device as one
// engine.StepRuns, any other alone, and moves each row on by what it ran.
func (lp *stepLoop) step(units []unit) {
	joint, solo, npiped := lp.joint[:0], lp.solo[:0], 0
	defer func() { lp.joint, lp.solo = joint[:0], solo[:0] }()
	units = lp.leased(units)
	if len(units) == 0 && lp.turnWaits > 0 {
		lp.awaitTurn()
		return
	}
	if len(units) > 1 {
		for _, u := range units {
			u.r.shared = true
		}
	}
	for _, u := range units {
		switch {
		case u.alone:
			npiped++
		case u.r.s.joinable():
			joint = append(joint, u)
		default:
			solo = append(solo, u)
		}
	}
	// A chunk alone runs first: its prefill is the instance's own path (across
	// the cards, for a pipelined one), and the decoding rows step after it.
	ta := time.Now()
	for _, u := range units {
		if !u.alone {
			continue
		}
		out, err := engine.StepRuns([]engine.Run{{Session: u.r.s.ms, Tokens: u.tokens, Spans: u.spans, Logits: u.logits, RowLogits: u.rows}})
		if err != nil {
			if u.piped || !lp.parkForRoom(u, err) {
				lp.finish(u.r, FinishError, "", err)
			}
			continue
		}
		if u.piped {
			lp.stats.pipelinedChunks.Add(1)
		}
		lp.stats.soloRows.Add(int64(u.width()))
		lp.ran(u, out[0])
	}
	lp.apartNs = time.Since(ta)
	if (lp.refused && lp.refusedFor == lp.shape) || len(joint) < 2 {
		solo, joint = append(solo, joint...), nil
	}
	// A decode step that could go joint asks the measured choice. A step
	// carrying a prompt chunk always goes joint: admission is what keeps a new
	// prompt from holding the decoding rows up, and alone its chunk would.
	chose, timed := true, len(joint) >= 2 && len(solo) == 0 && !anyPrompt(joint)
	if timed {
		if chose = lp.choice.pick(len(joint)); !chose {
			lp.stats.separateSteps.Add(1)
			solo, joint = joint, nil
		}
	}
	t0 := time.Now()
	if len(joint) > 0 && !lp.stepJoint(joint) {
		solo = append(solo, joint...)
	}
	for _, u := range solo {
		out, err := engine.StepRuns([]engine.Run{u.run()})
		if err != nil {
			if !lp.parkForRoom(u, err) {
				lp.finish(u.r, FinishError, "", err)
			}
			continue
		}
		lp.stats.soloRows.Add(int64(u.width()))
		lp.ran(u, out[0])
	}
	// A step the device refused ran its rows alone, which is neither arm.
	if timed && !(lp.refused && lp.refusedFor == lp.shape) {
		lp.choice.observe(len(units)-npiped, chose, time.Since(t0))
	}
}

// parkForRoom parks u's row when its step alone had no room for its history
// (engine.ErrNoRoom) and other rows hold the card: their pages come back as
// they retire, and the row resumes with them, its token fed again. A row
// alone has nothing to wait for; one whose recurrent state the step advanced
// cannot run its tokens twice. Both end with the error.
func (lp *stepLoop) parkForRoom(u unit, err error) bool {
	if !errors.Is(err, engine.ErrNoRoom) || u.r.s.recurrenceAdvanced() {
		return false
	}
	lp.mu.Lock()
	defer lp.mu.Unlock()
	if len(lp.rows) < 2 || lp.parkRow(u.r) != nil {
		return false
	}
	u.r.refeed = !u.prompt
	lp.stats.roomParks.Add(1)
	return true
}

// leased has every unit's session hold a lease for its phase -- a prompt's
// chunk for prefill, a token for generation -- and returns the units whose
// session got one; a unit whose lease fails ends its row.
func (lp *stepLoop) leased(units []unit) []unit {
	live := units[:0]
	for _, u := range units {
		p := engine.PhaseGenerate
		if u.prompt {
			p = engine.PhasePrefill
		}
		if err := u.r.s.ms.Acquire(lp.askCtx(), p); err != nil {
			if lp.notYet(err) {
				u.r.refeed = !u.prompt
				continue
			}
			lp.finish(u.r, FinishError, "", err)
			continue
		}
		live = append(live, u)
	}
	return live
}

func anyPrompt(units []unit) bool {
	for _, u := range units {
		if u.prompt {
			return true
		}
	}
	return false
}

// stepJoint runs units as one engine.StepRuns. It reports false, with no row
// moved, when the device refused the step before running any of it; those
// units then run alone, and the refusal stands until the rows change.
func (lp *stepLoop) stepJoint(units []unit) bool {
	runs := lp.runs[:0]
	defer func() { clear(runs); lp.runs = runs[:0] }()
	rows := 0
	for _, u := range units {
		runs = append(runs, u.run())
		rows += len(u.tokens)
	}
	gpu := lp.lm.gpuTier()
	if gpu == nil {
		return lp.stepRouted(units, runs, rows)
	}
	before := gpu.Stats().SessionRows
	out, err := engine.StepRuns(runs)
	if err != nil {
		// A hybrid's linear block keeps a summary that a step advances in
		// place: once any advanced, running the tokens again would apply them
		// twice, so those rows end with the device's error.
		advanced := false
		for _, u := range units {
			advanced = advanced || u.r.s.recurrenceAdvanced()
		}
		if advanced {
			for _, u := range units {
				lp.finish(u.r, FinishError, "", err)
			}
			return true
		}
		why := err.Error()
		lp.stats.refusals.Add(1)
		lp.stats.lastRefusal.Store(&why)
		lp.refused, lp.refusedFor = true, lp.shape
		return false
	}
	// The tier's own count says whether the rows really shared a step:
	// StepRuns runs instances one after another, correctly, whenever they cannot.
	if gpu.Stats().SessionRows-before == rows {
		lp.stats.jointSteps.Add(1)
		lp.stats.jointRows.Add(int64(rows))
	} else {
		lp.stats.soloRows.Add(int64(rows))
	}
	for i, u := range units {
		lp.ran(u, out[i])
	}
	return true
}

// stepRouted is stepJoint for a model on the host: the runs as one host pass
// (engine.StepRuns' routed arm). The host refuses no step it was offered, so an
// error ends every row in it: a hybrid's rows may have advanced their
// recurrent state, and running them again would apply their tokens twice.
func (lp *stepLoop) stepRouted(units []unit, runs []engine.Run, rows int) bool {
	in := lp.lm.inst
	before := in.RoutedStepRows()
	out, err := engine.StepRuns(runs)
	if err != nil {
		for _, u := range units {
			lp.finish(u.r, FinishError, "", err)
		}
		return true
	}
	if in.RoutedStepRows()-before == int64(rows) {
		lp.stats.jointSteps.Add(1)
		lp.stats.jointRows.Add(int64(rows))
	} else {
		lp.stats.soloRows.Add(int64(rows))
	}
	for i, u := range units {
		lp.ran(u, out[i])
	}
	return true
}

// ran moves u's row on by the tokens it just ran: a decoding row by one
// token, a prompting one by its chunk -- and a prompt that is in becomes a
// decoding row, its GenerateStarted queued.
func (lp *stepLoop) ran(u unit, logits []float32) {
	r := u.r
	r.tok, r.tokSet = 0, false
	if logits == nil && u.logits {
		if r.tok, r.tokSet = r.s.ms.StepArgmax(); r.tokSet {
			lp.stats.tokenSteps.Add(1)
		}
	}
	r.slice++
	if !u.prompt {
		r.logits = logits
		r.n++
		return
	}
	if u.rows != nil {
		if err := lp.promptRows(u); err != nil {
			lp.finish(r, FinishError, "", err)
			return
		}
	}
	r.fed += u.width()
	if r.bySpans {
		r.rest, _ = model.SpansFrom(r.rest, u.n, lp.lm.m.Cfg.NEmbd)
	}
	r.progressed()
	lp.stats.promptChunks.Add(1)
	if r.prompting() {
		return
	}
	lp.promptIn(r, logits)
}

// promptRowsChunk is the most prompt rows of one chunk whose every logits
// row is read back (the echo of a prompt's log-probabilities).
const promptRowsChunk = 64

// promptRows takes the log-probability of each token after the first of u's
// chunk from the logits of the row before it, which the chunk's run wrote into
// u.rows.
func (lp *stepLoop) promptRows(u unit) error {
	r, nv := u.r, lp.lm.m.Cfg.NVocab
	in, err := r.s.ms.Hold(lp.askCtx(), engine.PhasePrefill)
	if err != nil {
		return err
	}
	defer r.s.ms.Unhold(in)
	for j := range u.tokens {
		g := r.fed + j
		if g+1 >= len(r.ids) {
			break
		}
		tl, err := takeLogprob(in, r.logprobs, lp.lm.m.Vocab, u.rows[j*nv:(j+1)*nv], r.ids[g+1])
		if err != nil {
			return fmt.Errorf("server: the log-probability of prompt token %d: %w", g+1, err)
		}
		r.promptLP[g+1] = tl
	}
	return nil
}

// promptIn makes r, whose prompt is in, a decoding row: logits are the ones
// the prompt ended on, offered to the store with its history where r seals,
// and its GenerateStarted is queued.
func (lp *stepLoop) promptIn(r *row, logits []float32) {
	r.logits = logits
	if r.seal {
		// The store gets this prompt as PrefillCached would have left it, once
		// the step is over: sealing reads the whole history back from the card
		// and copies it into the store, which costs several times the prompt's
		// own prefill, and inside the step it was counted as the prompt's
		// time -- stepBudget read prompt tokens as dear and fed every later
		// prompt a handful of tokens a step.
		lp.sealing = append(lp.sealing, sealJob{r: r, logits: logits})
	}
	r.prefill = time.Since(r.promptStart)
	r.s.prefilled.Add(int64(r.total))
	lp.lm.tokensPrefilled.Add(int64(r.total))
	lp.lm.ttft.restored.Add(int64(r.restored))
	lp.lm.ttft.computed.Add(int64(r.total - r.restored))
	r.started()
	r.startStep = lp.stats.steps.Load()
	if lp.onStarted != nil {
		lp.onStarted(r)
	}
}

// finish retires r: its held-back text is flushed as the one-at-a-time path
// flushes it, and from here on the loop never touches its instance again.
func (lp *stepLoop) finish(r *row, reason FinishReason, stop string, err error) {
	// The helper may hold r's last token; its event goes before the end.
	lp.post.wait()
	if serr := lp.sealOwed(r); serr != nil && err == nil {
		reason, err = FinishError, serr
	}
	if err == nil && (reason == FinishMaxTokens || reason == FinishEOS || reason == FinishCancelled) {
		if rest, think := r.stream.flush(); rest != "" || think != "" {
			r.push(Event{Kind: EventToken, Token: &Token{ID: -1, Text: rest, Think: think, Index: r.n}})
		}
	}
	var decode time.Duration
	if !r.decodeStart.IsZero() {
		decode = time.Since(r.decodeStart)
	}
	r.result = rowResult{reason: reason, stop: stop, n: r.n, decode: decode, err: err}
	lp.mu.Lock()
	for i, x := range lp.rows {
		if x == r {
			lp.rows = append(lp.rows[:i], lp.rows[i+1:]...)
			break
		}
	}
	lp.shape++
	lp.mu.Unlock()
	close(r.done)
}

// generateBatched is Generate's arm for a session that runs as a row. The
// caller holds s.mu, so nothing but the loop touches s.st until r.done.
func (e *Engine) generateBatched(ctx context.Context, lp *stepLoop, s *Session, o GenerateOptions,
	ids, tail []int32, held int, ephemeral, store bool, con *constraint, emit func(Event) error) error {
	lm := s.lm
	sampler, err := s.draw(o.Sampling)
	if err != nil {
		return err
	}
	spans := o.Prompt.Kind == PromptSpans
	total := len(ids)
	if spans {
		total = model.SpanPositions(o.Prompt.Spans, lm.m.Cfg.NEmbd)
		sampler.PrimeSpans(o.Prompt.Spans[min(held, 1):])
	} else {
		sampler.Prime(ids[held:])
	}
	// The row's prompt starts where the session is, or at 0 when it resets.
	start := 0
	if o.Continue {
		start = s.ms.Pos()
	}
	maxTokens := tokenLimit(o.MaxTokens, s.ms.Limit()-start-total)
	// The memory cache restores before the row is queued, on this goroutine
	// (the caller reset the instance and attached the store), so the loop feeds
	// only what it did not hold. A whole-prompt hit takes the logits the prompt
	// ended on (Instance.RestorePrompt) and runs nothing: the row decodes from
	// them as the run that stored them did. They are copied out, since another
	// session's step on the instance writes over its own.
	restored := 0
	var whole []float32
	restoreStart := time.Now()
	if store {
		in, err := s.ms.Hold(ctx, engine.PhasePrefill)
		if err != nil {
			return err
		}
		var n int
		var lg []float32
		if spans {
			n, lg, err = in.RestoreSpans(o.Prompt.Spans...)
		} else {
			n, lg, err = in.RestorePrompt(ids)
		}
		whole = slices.Clone(lg)
		s.ms.Unhold(in)
		if err != nil {
			return err
		}
		restored = n
	}
	tools, err := lm.toolStream(o, tail)
	if err != nil {
		return err
	}
	var rest []model.Span
	if spans && whole == nil {
		var ok bool
		if rest, ok = model.SpansFrom(o.Prompt.Spans, restored, lm.m.Cfg.NEmbd); !ok {
			return fmt.Errorf("server: a restore of %d positions ended inside a span of rows", restored)
		}
	}
	var promptLP []*TokenLogprob
	if o.Echo && o.Logprobs && !spans {
		// The first token is nothing's prediction: OpenAI's null.
		promptLP = make([]*TokenLogprob, len(ids))
		promptLP[0] = &TokenLogprob{Text: lm.m.Vocab.Decode(ids[:1]), Null: true}
	}
	now := time.Now()
	r := &row{
		tools:       tools,
		promptLP:    promptLP,
		s:           s,
		ids:         ids,
		total:       total,
		bySpans:     spans,
		rest:        rest,
		history:     held,
		from:        o.from,
		restored:    restored,
		fed:         restored,
		seal:        store && whole == nil,
		logits:      whole,
		begun:       whole != nil,
		promptStart: restoreStart,
		reset:       !o.Continue && restored == 0,
		fresh:       !o.Continue,
		echo:        o.Echo && !spans,
		ephemeral:   ephemeral,
		sampler:     sampler,
		logprobs:    newLogprobs(o),
		sampled:     o.PostSampling,
		con:         con,
		maskSkip:    o.maskSkip,
		maxTokens:   maxTokens,
		ignoreEOS:   o.IgnoreEOS,
		stops:       hasStop(o.Stop) || o.PredictTime > 0 || o.MinIndent > 0,
		predictTime: o.PredictTime,
		indent:      indentRule{min: o.MinIndent},
		progress:    o.Progress,
		stream:      lm.replyText(o, tail),
		enqueued:    now,
		since:       now,
		prio:        rowPriority(o.Priority),
		groups:      o.DecodeGroups,
		admitted:    make(chan struct{}),
		done:        make(chan struct{}),
		notify:      make(chan struct{}, 1),
		out:         make([]int32, 0, maxTokens),
	}
	if err := lp.submit(r); err != nil {
		return err
	}
	defer s.leftQueue()
	if lp.beforeQueueWait != nil {
		lp.beforeQueueWait(r)
	}

	// ---- the queue: until a row is free, the request can still leave.
	var timeout <-chan time.Time
	if o.QueueTimeout > 0 {
		t := time.NewTimer(o.QueueTimeout)
		defer t.Stop()
		timeout = t.C
	}
	select {
	case <-r.admitted:
	case <-r.done:
		// A row the loop admitted and ran to its end before this select
		// looked has both channels closed, and select picks either. Only a
		// row that ended in the queue (the loop closed) ends here; one that
		// ran drains its outbox and ends with its Finished event below.
		select {
		case <-r.admitted:
		default:
			return r.result.err
		}
	case <-ctx.Done():
		if lp.withdraw(r) {
			return ctx.Err()
		}
		r.cancelled.Store(true)
	case <-timeout:
		if lp.withdraw(r) {
			return ErrQueueTimeout
		}
	}
	s.running.Store(true)
	defer s.running.Store(false)
	s.lastUsed.Store(time.Now().UnixMilli())

	// ---- the row: drain its outbox until the loop lets go of it. A cancel or
	// a failed write marks the row, and the loop retires it at its next step.
	// The cancel is marked the moment it happens, not when this drain next
	// selects: the loop does not wait for the client, so while an emit blocks
	// it keeps stepping the row, and a fast device can run the row to
	// max_tokens before the drain would have looked.
	stopMark := context.AfterFunc(ctx, func() { r.cancelled.Store(true) })
	defer stopMark()
	var emitErr error
	cancelled := ctx.Done()
	for {
		fin := r.isDone()
		for _, ev := range r.take() {
			if emitErr != nil {
				break
			}
			if err := emit(ev); err != nil {
				emitErr = err
				r.cancelled.Store(true)
			}
		}
		if fin {
			break
		}
		select {
		case <-r.notify:
		case <-r.done:
		case <-cancelled:
			r.cancelled.Store(true)
			cancelled = nil
		}
	}

	res := r.result
	if r.unfed {
		s.unfed = append(s.unfed[:0], r.out[len(r.out)-1])
	}
	s.generated.Add(int64(res.n))
	lm.finished(res.n, r.prefill, res.decode)
	if !r.shared && res.err == nil {
		lm.observe(res.n, s.ms.Pos(), res.decode)
	}
	s.lastUsed.Store(time.Now().UnixMilli())
	s.refresh()
	// The history grew by what this generate committed. An ephemeral
	// session's release re-divides as it ends (releaseEphemeral).
	if !ephemeral {
		e.applyPageBudget(s.lm, nil)
	}
	if emitErr != nil {
		return emitErr
	}
	if errors.Is(res.err, errPromptCancelled) {
		return context.Cause(ctx)
	}
	if res.err != nil {
		return res.err
	}
	rate := 0.0
	if res.decode > 0 && res.n > 0 {
		rate = float64(res.n) / res.decode.Seconds()
	}
	return emit(Event{Kind: EventFinished, Finished: &Finished{
		Reason:           res.reason,
		StopMatched:      res.stop,
		PromptTokens:     total - held - o.from,
		CompletionTokens: res.n,
		Prefill:          r.prefill,
		Decode:           res.decode,
		TokensPerSecond:  rate,
		BytesPerToken:    lm.m.BytesPerToken(),
		Position:         s.ms.Pos() + len(s.unfed),
		Restored:         max(r.restored-o.from, 0),
		Truncated:        res.reason == FinishMaxTokens && s.ms.Pos()+len(s.unfed) >= s.ms.Limit(),
	}})
}

// snapshot is the loop's queue as GetDeviceQueue reports it: the sessions in
// rows, then the ones waiting for one.
func (lp *stepLoop) snapshot() (live, waiting []string) {
	lp.mu.Lock()
	defer lp.mu.Unlock()
	for _, r := range lp.rows {
		live = append(live, r.s.id)
	}
	for _, r := range lp.waiting {
		waiting = append(waiting, r.s.id)
	}
	return live, waiting
}

// deviceQueue is a device's queue as GetDeviceQueue and ListDevices report it:
// the gate's holders and waiters, with a model's step loop -- one entry in the
// gate's own queue -- expanded into the sessions in its rows and the requests
// waiting for one. key is a gate key (Engine.gateKey), not a device id as
// written.
func (e *Engine) deviceQueue(key string) (queue []string, running, waiting int) {
	g := e.gate(key)
	gq, running, waiting := g.snapshot()
	loops := map[string]*stepLoop{}
	for _, lm := range e.Models() {
		if lm.loop != nil && hasString(lm.gateIDs(), key) {
			loops[lm.loop.id] = lm.loop
		}
	}
	for _, x := range gq {
		lp, ok := loops[x]
		if !ok {
			queue = append(queue, x)
			continue
		}
		delete(loops, x)
		live, wait := lp.snapshot()
		queue = append(append(queue, live...), wait...)
		waiting += len(wait)
		running += len(live) - 1
	}
	// A loop between taking a request and recording itself is in no queue yet;
	// its requests are still waiting.
	for _, lp := range loops {
		_, wait := lp.snapshot()
		queue = append(queue, wait...)
		waiting += len(wait)
	}
	return queue, max(0, running), max(0, waiting)
}

// sessionMode is how a generate on s runs: beside every other session, as a
// row of a step it shares or interleaved a step at a time.
func sessionMode(*Session) ExecutionMode { return ExecutionParallel }

// pb is the loop's BatchStats, or nil for a model with no loop.
func (lp *stepLoop) pb() *v1.BatchStats {
	if lp == nil {
		return nil
	}
	live, wait := lp.snapshot()
	c := &lp.stats
	out := &v1.BatchStats{
		Width:               int32(lp.width),
		LiveRows:            int32(len(live)),
		Waiting:             int32(len(wait)),
		Steps:               c.steps.Load(),
		RowsStepped:         c.rowsStepped.Load(),
		JointSteps:          c.jointSteps.Load(),
		JointRows:           c.jointRows.Load(),
		SoloRows:            c.soloRows.Load(),
		MaxRowsPerStep:      c.maxRows.Load(),
		MaxSessionsPerStep:  c.maxSessions.Load(),
		PromptChunks:        c.promptChunks.Load(),
		PromptSteps:         c.promptSteps.Load(),
		Admissions:          c.admissions.Load(),
		AdmissionWaitMillis: time.Duration(c.admitWait.Load()).Milliseconds(),
		JointRefusals:       c.refusals.Load(),
		SeparateSteps:       c.separateSteps.Load(),
		Seals:               c.seals.Load(),
		SealMillis:          time.Duration(c.sealNs.Load()).Milliseconds(),
		KvWaits:             c.kvWaits.Load(),
		RoomParks:           c.roomParks.Load(),
		Parks:               c.parks.Load(),
		Resumes:             c.resumes.Load(),
		ParkFreedPositions:  c.parkFreed.Load(),
		ParkRefusals:        c.parkRefusals.Load(),
		ShortResumes:        c.shortResumes.Load(),
	}
	for _, ch := range lp.choice.snapshot() {
		out.Choices = append(out.Choices, &v1.JointChoice{
			Rows:    int32(ch.rows),
			Settled: ch.settled,
			Joint:   ch.joint,
			// The medians are per row; a step of the bucket's widest count
			// is what the fields report.
			JointStepMillis:    float64(ch.jointMedian) * float64(ch.rows) / float64(time.Millisecond),
			SeparateStepMillis: float64(ch.separateMedian) * float64(ch.rows) / float64(time.Millisecond),
			Probes:             int32(ch.probes),
		})
	}
	if why := c.lastRefusal.Load(); why != nil {
		out.LastRefusal = *why
	}
	return out
}

// noteBudget records the budget of one step beside decoding rows.
func (c *batchCounters) noteBudget(b int) {
	n := int64(b)
	if c.budgetSteps.Add(1) == 1 || n < c.budgetMin.Load() {
		c.budgetMin.Store(n)
	}
	c.budgetMax.Store(max(c.budgetMax.Load(), n))
	c.budgetSum.Add(n)
}
