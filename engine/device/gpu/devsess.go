package gpu

import (
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// A device serves several sessions at once. What it holds for all of them --
// the blocks, the kernels, the paged history, the recurrent pools, the budget
// -- is its devShared. What a session's calls write is the session's own: the
// per-call fields below (devSess), and the scratch a call runs in (a lane). A
// devTier is one session's view of one device: the three together, and the
// counters its writes go to.
//
// The scratch is the expensive part, so a lane is held for a call, not for a
// session's life. lane0 is the scratch placement builds; a call takes it when
// it is free, and otherwise the lane its session ran in last, any other free
// lane, or a new clone of lane0 (takeLane) -- built from lane0's plans and
// charged to the budget as scratch. Sessions that step one after another run
// in one lane, as they did when the scratch was the device's; each session
// stepping at the same time as another costs one more.
//
// lane0 is what placement, PrepHead, a capacity growth and every other change
// of shape act on, through the device's own view (devShared.dv). A clone is
// not kept in step with it: laneGen moves when lane0 changes shape, and a
// clone built at an older generation is dropped rather than run.
//
// A picture input's set is not cloned: it is one per device (noncausalrows.go), as
// the input's k/v pair is (transientkv.go), and a call whose lane is a clone
// runs an input's range in lane0 (lane0View).

// devSess is one session's per-call state on one device.
type devSess struct {
	sid uint64
	// hist is, per block, the type the session holds its history as here
	// (poolCode), absent for floats: its pool key's type (sessKey).
	hist map[int]int
	// cur is the lane the session's current call holds, nil between calls,
	// and depth how many entries deep that call is (as, done); last is the
	// lane its previous call ran in, which the next prefers -- its
	// recordings are there. view is the session's devTier, over cur during a
	// call; v0 its devTier over lane0, for the ranges only lane0 runs.
	cur, last *lane
	depth     int
	view, v0  *devTier
	// ncPhase and ncKeys run the session's non-causal call as one phase of a row-chunked
	// block (LayersPhase): 1 writes the chunk's k and v at its rows and runs
	// nothing after them, 2 runs the chunk's queries over the ncKeys keys
	// phase 1 wrote and the rest of the block. 0 is a whole call.
	ncPhase, ncKeys int
	// runPhase runs the session's causal call as one phase of a
	// bidirectional run wider than a submission (GPU.phased): 1 writes the
	// rows' k and v, each row reading keys to itself, 2 reads every key of
	// the row's run, which the first phases of every piece wrote. 0 is a
	// whole call, whose rows hold their runs whole.
	runPhase int
	// returnsTo is the first position a call in flight comes back to, for as
	// long as returning is set: a call that runs its blocks one at a time over
	// every piece (GPU.blocks), or a phase over every piece before the next
	// (GPU.phased), starts each block again at the call's first row, so a
	// windowed layer keeps that row's window until the call ends
	// (windowPages).
	returnsTo int
	returning bool
	// asking is set while a reservation of the session's asks for history
	// room (reserveKV, reserveKVSeqs): an ask is answered by growth and
	// history sent home, so a caller that relocates can; only a call's own
	// pages stream blocks (streamForRoom).
	asking bool
	// noHome is set beside asking by an ask that sends no history home
	// (ReserveKVKept): it is answered by growth alone, and the caller
	// moves blocks for the rest.
	noHome bool
	// at is the session's place in the stated block order (devShared.order)
	// once a call of it has run, set at each call and each block it pages
	// in, under g.mu (devTier.place).
	at    sched.At
	atSet bool
	// kept is the session's kept rows of a call (reckeep.go), and keeping
	// is set while a step that keeps them forms and binds a linear block.
	kept    *recKeep
	keeping bool
	// marked is the session's copy of its linear blocks' state at its mark,
	// taken in the shared form (recpool.go).
	marked *recMarkCopies
	// sessCause is the refusal kind the session's last call met here, noted by
	// its view (devTier.noteCause).
	sessCause atomic.Uint32
	// own is why the session's last call refused here, recorded by
	// devTier.fail and cleared at the head of each of its calls; under ownMu,
	// which a recording takes whatever else its caller holds.
	ownMu sync.Mutex
	own   string
	// inSub says the session's submission is running outside g.mu: what it
	// builds on the way (a kernel, a grown staging buffer) takes g.mu for the
	// build (subLock; subHeld while it does), and nothing it calls may
	// quiesce. Its counters go to acc meanwhile, added to the device's when it
	// completes (layersOnce).
	inSub, subHeld bool
	acc            Stats
	// prologueHeld says layersOnce is between its waits and its submission:
	// what it read into the submission's descriptors must not change, so
	// nothing it calls may let g.mu go (quiesce refuses).
	prologueHeld bool
	// q is the session's queue on a device that runs sessions at once
	// (backend.Queued), made at its first submission; qTried says that was
	// asked, so a device that refused is not asked every token. Without one
	// the session's submissions take the device's Session.
	q      backend.Queue
	qTried bool
	// qd is the device as a backend.Queued, asserted once with the queue:
	// the assertion on every submission filled the runtime's type-assertion
	// cache inside a timed decode, one allocation the first time.
	qd backend.Queued
	// runF is the submission runSub is running, and ranFn runSub's wrapper
	// around it, a method value made once so a submission allocates nothing.
	runF  func(backend.Session)
	ranFn func(backend.Session)
	// bare is the session's view with no lane, for a call that reads no
	// scratch (reserveKV, trimKV): such a call must not cost a clone.
	bare *devTier
	// winRuns is the windowed key runs SetKeyRuns gave this session, staged
	// into the input's set at each of its calls over an input (setWindows):
	// the set is the device's, and another session's picture may have been
	// staged in it since.
	winRuns []nn.KeyRun
	// seqRuns is the packed sequences SetSeqRuns gave this session, staged
	// with the windows at each of its non-causal calls.
	seqRuns []nn.KeyRun
	// gridCells and gridReq are the cells and the grid's width SetGridCells
	// gave this session, staged into the input's set at each of its calls
	// over an input whose set holds a grid table (gridtable.go).
	gridCells, gridReq []byte
	// winPerRow says winRuns is one window a row (SetRowWindows, whose rows'
	// windows may overlap; none is every row over its call) rather than runs
	// partitioning the rows.
	winPerRow bool
	// embPend is the prompt chunk EmbedRows promised and the next submission
	// gathers (embed.go). Guarded by mu.
	embPend *embPend
	// stepToks is the step's tokens the engine handed (nn.TokenReader), the
	// rows' a block reads where the card does not gather the rows itself.
	stepToks []int32
	// embBuf is what embPend points at, kept so a prompt chunk's promise
	// allocates nothing past the first.
	embBuf embPend
	// bidir is the full key runs the next causal Layers calls honour
	// (keyruns.go). Guarded by mu.
	bidir []nn.KeyRun
	// pleHost is the rows' per-layer embedding inputs for the next call
	// (SetLayerInputs) and pleStage their padded staging.
	pleHost, pleStage []float32
	// cutHost is the cut rows the next call's first half writes (SetCut).
	cutHost []float32
	// formRows is the rows of the call whose codes the next prompt calls
	// run (SetForm), 0 for each call's own.
	formRows int
	// split is what the session's one-row calls fill as they split a
	// streamed block's step by where its pages are (nn.SplitDevice), nil
	// for no split.
	split *nn.SplitOut
	// reqHost is the request words the next call's blocks read
	// (nn.RequestDevice), reqStage them padded to the call's rows.
	reqHost, reqStage []uint32
	// markAt and markRoom are, per slot, where the session's rotary marks
	// sit in the device's arena and how many words they may take
	// (markArena).
	markAt, markRoom []int
	// prompt says the session's calls are a prompt's (SetPrompt): its blocks
	// are asked as a prompt's (rowsKind).
	prompt bool
	// recSteps counts the linear blocks whose emitLinear completed with the
	// submission still good, for the current Layers call: the measured answer
	// to "may a failed submission be restarted on the host". Positional proxies
	// (the run's start index, or "a linear block is placed") are wrong in one
	// direction or the other.
	recSteps int
	// flips is the linear blocks the running submission steps: a replay's, or
	// the last emit's, flipped once the submission is through (commitFlips).
	flips []*layer
	// subs is the submissions layersOnce, or a chain's segments, hand
	// layersSession, and subBytes their staging bytes; see submitArgs and
	// stagingBytes. subErr and subDirect are what the session hands back: its
	// error, and that it read the answer straight into the caller's slice.
	subs      []submitArgs
	subBytes  stagingBytes
	subErr    error
	subDirect bool
	// segBytes is each chained segment's staging bytes, which its prologue
	// writes and the session stages after every segment's prologue
	// (chain.go); chainBS is the chain's scratch sets, chainIn and chainOut
	// a copy's buffers.
	segBytes          []stagingBytes
	chainBS           []*blockScratch
	chainIn, chainOut [1]backend.Buf
	// headX is the head's one input, the residual of one plane (headIns),
	// and takeIn and takeOut a row take's (servedRowTake): bound by a
	// submission that runs beside other sessions', so the session's own.
	headX, takeIn, takeOut [1]backend.Buf
	// launchTo is the submission's launch target; see launcher.
	launchTo launchTo
	// recDescW is recDesc's words between submissions, recDescC the
	// composer's in the shared form.
	recDescW, recDescC []uint32
	// rewindBack is rewindable's blocks, reused between rewinds, and
	// mineKeys layersOnce's of this session's recordings.
	rewindBack []*recPair
	mineKeys   []graphKey
	// stepRS is the ragStep GPU.layersRows hands this device, its slices
	// reused from step to step.
	stepRS ragStep
	// grp is rowsInGroups' scratch, reused.
	grp rowGroups
	// cutX is streamCut's residual: a call's rows of every stream.
	cutX []float32
	// rag is the rows of an in-flight LayersRows; see rows.go.
	rag *ragStep
	// recSess and rec are recorderOf's cache.
	recSess backend.Session
	rec     backend.Recorder
	// pgSeqs is pagedAppendRows' and ReserveKVSeqs' staging, reused so a
	// token allocates nothing.
	pgSeqs []seqEnd
	pgRows []pagedRow
	// cardForce decides whether the call's streamed blocks run on the card
	// (cardMode) for its runs: 1 on, -1 off, 0 the device's own choice.
	// cardRuns and cardBSs are a lone submission's run, for cardResume.
	cardForce int8
	cardRuns  [1]run
	cardBSs   [1]*blockScratch
	// graphOff is the tier deciding, not the caller: this backend has no
	// capture, or a capture failed once. Either way, do not keep asking.
	graphOff bool
}

// lane is a scratch: the block scratches of every geometry set, the batched
// ones by width, the staging a submission launches against, and the
// recordings made over them. Every kernel in it bakes its buffers, so a call
// holds the lane it runs in until it returns.
type lane struct {
	bs *blockScratch
	// served are the parts the composer serves on this lane, by their key,
	// each the lane's instance of a device's form (served.go); capturing says
	// the lane's submission is being recorded, so a part not formed yet is
	// not formed inside it (errServedCold). formErr is why a part whose
	// entry is nil did not form.
	served    map[servedKey]*servedPart
	formErr   map[servedKey]error
	capturing bool
	// bbs is the batched-prefill scratch, one per chunk width: a prompt asks
	// for the full chunk and then a narrower tail, and each width bakes its own
	// row count into every kernel. See prepBatch.
	bbs map[int]*blockScratch
	// geoSets is the scratch sets of the geometries not in use and geoCur the
	// one in use (geomsets.go). promptW is the prompt width reserved at
	// placement, 0 where none is; stepW the ragged step's.
	geoSets        map[geoKey]geomSet
	geoCur         geoKey
	promptW, stepW int
	// exactWs are the prompt chunk widths built for a chunk's own width
	// (layersFor), least recently used first (keepExact).
	exactWs []int
	// exactDropped is the exact widths given back for room (keepExact):
	// one asked for again runs in a kept wider width rather than giving back
	// another, so prompts of more lengths than the lane keeps settle.
	exactDropped map[int]bool
	// noRoom is the batched widths prepBatch built and then refused for the
	// budget, by geometry set, with the budget as it stood (noRoomFor).
	noRoom map[noRoomKey]budgetAt
	// planeCap narrows the non-causal score planes below planeBudget's when a
	// picture's set does not fit the budget at the default (resizeRun);
	// 0 is no cap.
	planeCap        int
	partBuf, f16Buf backend.Buf
	partCap, f16Cap int
	// argmaxOut is the device argmax's one word (PrepHead).
	argmaxOut backend.Buf
	// The composed sampler's buffers (sample.go), made the first time a
	// call in this lane samples: the repeat window's count row over the
	// vocabulary (sampleN tokens), the penalty word and a draw's walk words.
	sampleWindow, samplePenalty, sampleWalk backend.Buf
	sampleN                                 int
	// winLog and winSeq are the log and change the card's window stands at
	// (nn.WindowLog), nil where it stands at none: a write that may not
	// have landed, or a new buffer.
	winLog *nn.WindowLog
	winSeq uint64
	// rowHost stages a ragged step's rows' draw words (stageRowDraws).
	rowHost []byte
	// The label pick's ids and the logits it gathers (pick.go), made the
	// first time a call in this lane picks, and the ids' host staging.
	pickIDs, pickOut backend.Buf
	pickHost         []byte
	// recs is a map, not one slot, because a token can issue more than one
	// sequence (blocks under {0,gl} and a head-only call under {gl,gl}); one
	// slot would have them evict each other, a capture per call. A recording
	// bakes this lane's buffers and its session's pages: it is keyed by the
	// session (graphKey.sid) and kept with the lane.
	recs map[graphKey]backend.Recording
	// recUsed is when each recording last ran, on the recTick clock, so the
	// per-session bound (maxGraphs) retires the least recently used rather
	// than every one. An entry whose recording is gone is pruned there.
	recUsed map[graphKey]uint64
	recTick uint64
	// recParts is the composer's parts each recording holds, by part, which
	// a replay of it runs again (Stats.PartsReplayed).
	recParts map[graphKey][nn.NumParts]int
	// chains is the recordings of chained submissions (chain.go), each
	// keyed by its segments' keys, bounded per session as recs is.
	chains []chainRec
	// pieceRecs is the recordings of the stretches of a cut form between its
	// cuts (pieces.go), pieceSig the binding of the one being launched,
	// pieceTick the clock their use is read by, and pieceOff says a session
	// refused one.
	pieceRecs map[pieceKey][]pieceRec
	pieceSig  pieceSig
	pieceTick uint64
	pieceOff  bool
	// stale holds recordings that were retired from inside a Session and so
	// could not be destroyed there; see dropGraph.
	stale []backend.Recording
	// clone says the lane was built from lane0 (cloneLane), at lane0's
	// generation gen; held says a call runs in it. A clone borrows lane0's
	// head (shareHead) and owns everything else.
	clone, held bool
	gen         uint64
}

// devTier is one session's view of one device: the device's shared state, the
// session's per-call state, the lane its call runs in and the counters its
// writes go to. The device's own view (devShared.dv) is lane0's and the zero
// session's.
type devTier struct {
	*devShared
	*devSess
	*lane
	*Stats
	// subFn is layersSession bound to this view, built once (layersOnce).
	subFn func(backend.Session)
	// formAs is one past the history type a placement forms its parts at
	// on this view (formingAs), 0 outside one: the view's session's
	// otherwise (viewKey).
	formAs int
	// missTurn counts the steps WithMissAlternate has taken turns over.
	missTurn int
	// missSteps counts, by phase (0 a decode token, 1 a prompt chunk), the
	// steps missUploads priced by the measured rates (missProbeFrom).
	missSteps [2]int
}

// newDevice builds the device's view over sh: lane0, the zero session, and
// the device's counters.
func newDevice(sh *devShared) *devTier {
	l0 := &lane{bbs: map[int]*blockScratch{}}
	ds := &devSess{}
	dv := &devTier{devShared: sh, devSess: ds, lane: l0, Stats: &sh.tot}
	var _ nn.LayerDevice = dv
	sh.lane0, sh.dv = l0, dv
	sh.sess = map[uint64]*devSess{0: ds}
	sh.idle.L = &sh.mu
	return dv
}

// as is session sid's view of this device for one call, holding a lane; the
// caller pairs it with done. A call already holding one (an entry reached
// from inside another, for the same session) keeps it. nil when no lane can
// be had -- every lane busy and a clone does not fit the budget: the caller
// refuses, and the instance runs on the host. Callers must not hold g.mu.
func (g *devTier) as(sid uint64) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.asLocked(sid)
}

// asLocked is as with g.mu held.
func (g *devTier) asLocked(sid uint64) *devTier {
	ds := g.sessOf(sid)
	if ds.cur != nil {
		ds.depth++
		return ds.view
	}
	l := g.takeLane(ds)
	if l == nil {
		return nil
	}
	ds.cur, ds.last, ds.depth = l, l, 1
	if ds.view == nil {
		ds.view = &devTier{devShared: g.devShared, devSess: ds, Stats: &g.tot}
	}
	ds.view.lane = l
	return ds.view
}

// done ends what as began, giving the lane back when the outermost entry
// returns. Callers must not hold g.mu.
func (g *devTier) done() {
	g.mu.Lock()
	defer g.mu.Unlock()
	ds := g.devSess
	if ds.depth--; ds.depth > 0 {
		return
	}
	ds.cur.held = false
	// A call may be waiting for a lane (takeLane), or for lane0 to run a
	// input's range (borrowLane0).
	g.idle.Broadcast()
	ds.cur = nil
}

// bareView is session sid's view for a call that reads no scratch: its
// per-call state and an empty lane, so no lane is taken or cloned for it.
// Callers must not hold g.mu.
func (g *devTier) bareView(sid uint64) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	ds := g.sessOf(sid)
	if ds.bare == nil {
		ds.bare = &devTier{devShared: g.devShared, devSess: ds, lane: &lane{}, Stats: &g.tot}
	}
	return ds.bare
}

// borrowLane0 is the session's view over lane0 for a range only lane0 runs (a
// input's), waiting until no other call holds lane0. The call keeps the lane
// it holds as well; returnLane0 gives lane0 back. A call holding lane0
// already gets its own view. Callers hold g.mu, outside any submission.
func (g *devTier) borrowLane0() *devTier {
	if g.lane == g.lane0 {
		return g
	}
	// Waiting, lane0 is no new call's to take (freeLane), or a session
	// stepping in it call after call would take it back every time.
	g.lane0Want++
	for g.lane0.held {
		g.idle.Wait()
	}
	g.lane0Want--
	g.lane0.held = true
	return g.lane0View()
}

// returnLane0 ends what borrowLane0 began. Callers hold g.mu.
func (g *devTier) returnLane0(v *devTier) {
	if v == g {
		return
	}
	g.lane0.held = false
	g.idle.Broadcast()
}

// endLane0 is returnLane0 for a caller not holding g.mu.
func (g *devTier) endLane0(v *devTier) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.returnLane0(v)
}

// subLock takes g.mu for a build reached from inside this session's
// submission -- a kernel compiled on first use, a staging buffer grown --
// and reports whether it did; subUnlock gives it back. Outside a submission
// the caller holds g.mu already and nothing is taken. The pair is written
// defer g.subUnlock(g.subLock()).
func (g *devTier) subLock() bool {
	if !g.inSub || g.subHeld {
		return false
	}
	g.mu.Lock()
	g.subHeld = true
	return true
}

// subUnlock gives back what subLock took.
func (g *devTier) subUnlock(took bool) {
	if took {
		g.subHeld = false
		g.mu.Unlock()
	}
}

// runSub runs f as one of the session's submissions: on the session's own
// queue where the device runs sessions at once (backend.Queued), so it runs
// beside other sessions' submissions; on the device's Session otherwise.
// Callers hold g.mu when the submission runs alone, and not otherwise; the
// queue is made under g.mu by the caller (sessQueue).
func (g *devTier) runSub(f func(backend.Session)) {
	if g.ranFn == nil {
		g.ranFn = g.ran
	}
	g.runF = f
	if g.q != nil {
		g.qd.SessionOn(g.q, g.ranFn)
	} else {
		g.dev.Session(g.ranFn)
	}
	g.runF = nil
}

// ran is the submission inside the backend's session, counting whether
// another's was running there when it began (Stats.RanBeside).
func (g *devTier) ran(s backend.Session) {
	if g.onDev.Add(1) > 1 {
		g.ranBeside.Add(1)
	}
	defer g.onDev.Add(-1)
	defer g.recoverSub()
	g.runF(s)
}

// recoverSub ends a submission that panicked as one that failed: its error
// is the submission's, which the step returns, and the backend's session
// and the submission's ticket end as after any other, so a quiesce does
// not wait on it.
func (g *devTier) recoverSub() {
	r := recover()
	if r == nil {
		return
	}
	g.launchTo.psess = persistSession{}
	g.subErr = fmt.Errorf("tier: the submission panicked: %v", r)
}

// sessQueue makes the session's queue if the device has them and it has not
// been asked. A refusal leaves the session on the device's Session. Callers
// hold g.mu.
func (g *devTier) sessQueue() {
	if g.qTried {
		return
	}
	g.qTried = true
	qd, ok := g.dev.(backend.Queued)
	if !ok {
		return
	}
	q, err := qd.NewQueue()
	if err != nil {
		g.fail("no queue of its own for a session: " + err.Error())
		return
	}
	g.q, g.qd = q, qd
}

// closeQueue closes the session's queue. Callers hold g.mu, with no
// submission of the session's running.
func (ds *devSess) closeQueue() {
	ds.launchTo.closePersist()
	if ds.q != nil {
		ds.q.Close()
		ds.q = nil
	}
	ds.qTried = false
}

// sessOf is session sid's state on this device, made at its first call.
// Callers hold g.mu.
func (g *devTier) sessOf(sid uint64) *devSess {
	if ds := g.sess[sid]; ds != nil {
		return ds
	}
	ds := &devSess{sid: sid}
	g.sessMu.Lock()
	defer g.sessMu.Unlock()
	g.sess[sid] = ds
	return ds
}

// sessFor is session sid's state here, nil before its first call, found
// under sessMu: a caller holding none of the device's locks reads it while
// another call holds mu for as long as it takes (a move staging a block).
func (g *devTier) sessFor(sid uint64) *devSess {
	g.sessMu.RLock()
	defer g.sessMu.RUnlock()
	return g.sess[sid]
}

// takeLane holds a lane for one of ds's calls: the lane it ran in last, if
// free and current, then lane0, then any free clone, then a new clone. A clone
// lane0 has moved past is dropped on the way. When every lane is held and the
// budget has no room for another, the call waits for one to come free: the
// sessions go one after another, as they did when the scratch was the
// device's, rather than one of them to the host. Callers hold g.mu.
//
// The waits are first come, first served (laneNext, laneServe): a session
// that gives its lane back and calls again joins the line behind one already
// waiting, rather than taking the lane back before the other wakes.
func (g *devTier) takeLane(ds *devSess) *lane {
	if g.laneNext == g.laneServe {
		if l := g.freeLane(ds); l != nil {
			return l
		}
	}
	my := g.laneNext
	g.laneNext++
	g.LanesWaited++
	for {
		if my == g.laneServe {
			if l := g.freeLane(ds); l != nil {
				g.laneServe++
				// The next in line may find a lane too.
				g.idle.Broadcast()
				return l
			}
		}
		g.idle.Wait()
	}
}

// BuildLanes makes every device hold n lanes, building the clones past lane0
// now, at placement, rather than at the step where sessions first meet on a
// card. A device whose budget has no room for another keeps the lanes it has.
func (g *GPU) BuildLanes(n int) {
	for _, d := range g.devs {
		d.buildLanes(n)
	}
}

// buildLanes is BuildLanes on d, for a caller not holding d.mu.
func (d *devTier) buildLanes(n int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	var held []*lane
	for range n {
		l := d.freeLane(&devSess{})
		if l == nil {
			break
		}
		held = append(held, l)
	}
	for _, l := range held {
		l.held = false
	}
	d.idle.Broadcast()
}

// holdAllBut holds every lane of d but lane i, appended to held, for a
// caller not holding d.mu; has is false, and nothing is held, where d has no
// lane i.
func (d *devTier) holdAllBut(i int, held []*lane) (_ []*lane, has bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.tidyLanes()
	if i > len(d.lanes) {
		return held, false
	}
	for j, l := range append([]*lane{d.lane0}, d.lanes...) {
		if j == i {
			continue
		}
		for l.held {
			d.idle.Wait()
		}
		l.held = true
		held = append(held, l)
	}
	return held, true
}

// HoldAllBut holds every lane of every device but lane i (0 is lane0, i > 0
// the i-th clone) until release, so a call made meanwhile runs in lane i: a
// session's first step in a lane records its launches there, at a step of
// the caller's choosing. A device with no lane i holds none of its lanes;
// ok is false when no device has one, and nothing is held then.
func (g *GPU) HoldAllBut(i int) (release func(), ok bool) {
	var held []*lane
	for _, d := range g.devs {
		var has bool
		held, has = d.holdAllBut(i, held)
		ok = ok || has
	}
	release = func() {
		for _, d := range g.devs {
			d.mu.Lock()
			for _, l := range held {
				if l == d.lane0 || slices.Contains(d.lanes, l) {
					l.held = false
				}
			}
			d.idle.Broadcast()
			d.mu.Unlock()
		}
	}
	if !ok {
		release()
	}
	return release, ok
}

// freeLane holds a lane for ds if one is free or can be built, nil if not.
// Callers hold g.mu.
func (g *devTier) freeLane(ds *devSess) *lane {
	g.tidyLanes()
	if l := g.idleLane(ds); l != nil {
		l.held = true
		return l
	}
	if !g.cloneMayFit() {
		return nil
	}
	u := g.used
	l, ok := g.dv.cloneLane()
	g.noCloneBytes = 0
	if ok && !g.laneFits(0) {
		g.noCloneBytes = max(g.used-min(g.used, u), 1)
		g.dv.dropLane(l)
		ok = false
	}
	if !ok {
		g.noClone, g.noCloneRoom, g.noCloneGen = true, g.roomGen.Load(), g.laneGen
		// The build lets g.mu go where it waits (a quiesce): a lane given
		// back meanwhile woke that wait, not this caller's, so it is asked
		// for again rather than waited for.
		l = g.idleLane(ds)
		if l == nil {
			return nil
		}
	} else {
		g.noClone = false
		g.lanes = append(g.lanes, l)
	}
	l.held = true
	return l
}

// idleLane is a lane no call holds for ds: the lane it ran in last, if
// current, then lane0, then any clone; nil if every one is held. Callers
// hold g.mu.
func (g *devTier) idleLane(ds *devSess) *lane {
	if l := ds.last; l != nil && !l.held && g.liveLane(l) && (l != g.lane0 || g.lane0Want == 0) {
		return l
	}
	if !g.lane0.held && g.lane0Want == 0 {
		return g.lane0
	}
	for _, l := range g.lanes {
		if !l.held {
			return l
		}
	}
	return nil
}

// laneFits reports that the device holds n more bytes of lanes beside what
// it holds now. A lane is held for good beside the blocks, as a history is,
// so it leaves the blocks paging through the budget a slot (slotsIfPerm) --
// a clone built under a budget cut to two slots took both, and the next
// page-in found nothing to page out (TestSessionsPageAtOnce) -- whether the
// blocks were marked streamed or a budget cut paged them out. Streamed
// blocks page out for it (swapRoom); otherwise the budget holds it now or it
// is not built. Callers hold g.mu.
func (g *devTier) laneFits(n uint64) bool {
	if g.widest > 0 && g.slotsIfPerm(n+g.reserved()) < minSlots {
		return false
	}
	if len(g.stream) > 0 {
		return g.swapRoom(n)
	}
	return g.room(n)
}

// cloneMayFit says a clone may be built: none was refused since lane0 last
// changed shape (laneGen), or the bytes the refused one held fit now, or,
// for one whose buffers the device refused, the device has had room back
// (roomGen). Under paging room comes back every page-out, so a clone the
// budget refused is asked again by its bytes. Callers hold g.mu.
func (g *devTier) cloneMayFit() bool {
	switch {
	case !g.noClone || g.laneGen != g.noCloneGen:
		return true
	case g.noCloneBytes > 0:
		return g.laneFits(g.noCloneBytes)
	}
	return g.roomGen.Load() != g.noCloneRoom
}

// liveLane reports that l is lane0 or one of its current clones. Callers hold
// g.mu.
func (g *devTier) liveLane(l *lane) bool {
	if l == g.lane0 {
		return true
	}
	for _, c := range g.lanes {
		if c == l {
			return true
		}
	}
	return false
}

// tidyLanes drops every free clone built before lane0's last change of shape.
// A held one is dropped when its call gives it back and the next call comes
// here. Callers hold g.mu.
func (g *devTier) tidyLanes() {
	kept := g.lanes[:0]
	for _, l := range g.lanes {
		if !l.held && l.gen != g.laneGen {
			g.dv.dropLane(l)
			continue
		}
		kept = append(kept, l)
	}
	clear(g.lanes[len(kept):])
	g.lanes = kept
	for _, ds := range g.sess {
		if ds.last != nil && !g.liveLane(ds.last) {
			ds.last = nil
		}
	}
}

// lane0View is the session's view over lane0, for a range only lane0 runs: a
// picture input's, whose set is one per device. It is the session's own view
// when its call holds lane0. Callers hold g.mu.
func (g *devTier) lane0View() *devTier {
	if g.lane == g.lane0 {
		return g
	}
	if g.v0 == nil {
		g.v0 = &devTier{devShared: g.devShared, devSess: g.devSess, lane: g.lane0, Stats: &g.tot}
	}
	return g.v0
}

// shapeChanged records that lane0 changed shape -- a scratch built, rebuilt
// or dropped, the head placed or dropped -- so no clone of the old shape runs
// again. A change to a clone moves nothing. Callers hold g.mu.
func (g *devTier) shapeChanged() {
	if g.lane == g.lane0 {
		g.laneGen++
	}
}

// homeSet is lane l's home geometry set's decode scratch: the one holding
// the head.
func homeSet(l *lane) *blockScratch {
	if l.geoCur == (geoKey{}) {
		return l.bs
	}
	return l.geoSets[geoKey{}].bs
}

// cloneLane builds a lane from lane0's plans: every causal set's decode
// scratch, the batched widths lane0 holds, the staging at lane0's sizes, and
// lane0's head shared rather than copied. A picture input's set is not cloned
// (lane0View). Everything it allocates is charged as scratch. g is the
// device's view. Callers hold g.mu.
func (g *devTier) cloneLane() (*lane, bool) {
	defer g.scratchWin().close()
	l0 := g.lane0
	nl := &lane{bbs: map[int]*blockScratch{}, clone: true, gen: g.laneGen}
	v := &devTier{devShared: g.devShared, devSess: g.devSess, lane: nl, Stats: g.Stats}
	fail := func() (*lane, bool) {
		g.dropLane(nl)
		return nil, false
	}
	// Lane0's parts first, so the widths below find their forms and take
	// only their instances.
	if err := g.cloneParts(nl); err != nil {
		g.fail("a lane's composed parts: " + err.Error())
		return fail()
	}
	sets := map[geoKey]geomSet{l0.geoCur: {bs: l0.bs, bbs: l0.bbs, promptW: l0.promptW, stepW: l0.stepW}}
	for k, s := range l0.geoSets {
		sets[k] = s
	}
	for k, s := range sets {
		if s.bs == nil || k.flags&geoNonCausal != 0 {
			continue
		}
		v.useGeom(k)
		if v.bs = v.initScratch(&s.bs.p, 1); v.bs == nil {
			return fail()
		}
		for w, src := range s.bbs {
			if src == nil || !v.prepBatch(w) {
				return fail()
			}
			if src.ragLogits != nil && !v.reserveRowsHead(v.bbs[w], &src.p) {
				return fail()
			}
		}
		v.promptW, v.stepW = s.promptW, s.stepW
		// The decode scratch's forms over passes, as the placement holds
		// lane0's (prewarmComposedBlock), at each history type the block is
		// held as: a step over evicted history forms nothing and, inside its
		// submission, makes no room for an instance, so a clone the budget
		// leaves no room for one of is not built, and lane0, which holds one
		// of every form, runs the call. Every form lane0's scratch holds an
		// instance of, the clone holds one of too.
		if len(s.bs.prompt) > 0 {
			was := g.prewarming
			g.prewarming = true
			ok := true
			for li, l := range v.layers {
				if !ok || l == nil || !l.ok || l.nonCausal || l.geo != k || l.graph == nil || l.linear && !l.withAttn {
					continue
				}
				v.viewTypes(li, func() {
					v.bs.instNoRoom = false
					if ok && !v.streamServed(l, li, v.bs) && v.bs.instNoRoom {
						ok = false
					}
				})
			}
			for f := range s.bs.prompt {
				if ok && v.promptInst(v.bs, f) == nil {
					ok = false
				}
			}
			g.prewarming = was
			if !ok {
				return fail()
			}
		}
	}
	v.useGeom(geoKey{})
	if h := homeSet(l0); h != nil && h.head != nil && nl.bs != nil {
		if !v.shareHead(nl.bs, h) {
			return fail()
		}
	}
	if l0.partCap > 0 && !v.sizePart(l0.partCap) {
		return fail()
	}
	if l0.f16Cap > 0 && !v.sizeF16(l0.f16Cap) {
		return fail()
	}
	if l0.argmaxOut != nil {
		b, err := g.alloc(4)
		if err != nil {
			g.fail("a lane's argmax word: " + err.Error())
			return fail()
		}
		nl.argmaxOut = b
	}
	return nl, true
}

// shareHead gives dst the head src holds: the projection, its norm and its
// cap are the model's and stay src's, and dst gets logits of its own to write.
// Callers hold g.mu inside a scratch window.
func (g *devTier) shareHead(dst, src *blockScratch) bool {
	dst.head, dst.mvHead, dst.heads, dst.sampleGraph = src.head, src.mvHead, slices.Clone(src.heads), src.sampleGraph
	dst.sampleWalk, dst.pickGraph, dst.pickHead, dst.wholeWalk = src.sampleWalk, src.pickGraph, src.pickHead, src.wholeWalk
	dst.hVecs, dst.hVecBytes = src.hVecs, src.hVecBytes
	dst.embedGraph = src.embedGraph
	dst.embSW, dst.embSV = src.embSW, src.embSV
	dst.embW, dst.posW, dst.embErr = src.embW, src.posW, src.embErr
	dst.headShared = true
	n := src.mvHead.rows
	var err error
	if dst.logits, err = g.alloc(n * 4); err != nil {
		g.fail("a lane's logits: " + err.Error())
		return false
	}
	dst.hRaw = make([]byte, n*4)
	dst.hOut = unsafe.Slice((*float32)(unsafe.Pointer(&dst.hRaw[0])), n)
	// The input rows the lane's calls gather into are its own too: a lane
	// the budget has no room for them in is not built, as for its forms.
	if dst.embedServes() == nil && (!g.embedBufs(dst) || !g.castBufs(dst)) {
		return false
	}
	return true
}

// unshareHead forgets a borrowed head, so freeing dst frees only what is
// dst's own.
func unshareHead(dst *blockScratch) {
	if dst == nil || !dst.headShared {
		return
	}
	dst.head, dst.mvHead, dst.heads, dst.sampleGraph, dst.sampleWalk = nil, mv{}, nil, nil, nil
	dst.pickGraph, dst.pickHead, dst.wholeWalk = nil, nil, nil
	dst.hVecs, dst.hVecBytes = nil, 0
	dst.headShared = false
}

// dropLane frees a clone, its recordings and its scratch, and refunds it. g is
// the device's view. Callers hold g.mu, outside any Session.
func (g *devTier) dropLane(l *lane) {
	if l == nil || !l.clone {
		return
	}
	defer g.scratchWin().close()
	v := &devTier{devShared: g.devShared, devSess: g.devSess, lane: l, Stats: g.Stats}
	v.dropLaneGraph()
	g.dropLaneParts(l)
	for _, s := range l.geoSets {
		unshareHead(s.bs)
	}
	unshareHead(l.bs)
	v.dropLaneScratch()
	if l.argmaxOut != nil {
		l.argmaxOut.Free()
		l.argmaxOut = nil
	}
	l.freeSample()
	l.freePick()
}

// dropLanes frees every clone: what a device dropping its scratch, or closing,
// does. Callers hold g.mu, outside any Session, with no call holding a clone.
func (g *devTier) dropLanes() {
	for _, l := range g.lanes {
		g.dv.dropLane(l)
	}
	clear(g.lanes)
	g.lanes = g.lanes[:0]
	for _, ds := range g.sess {
		if ds.last != nil && ds.last != g.lane0 {
			ds.last = nil
		}
	}
}

// forgetSess forgets session sid on this device: its recordings in every
// lane, and its state. The zero session is the device's and stays. Callers
// hold g.mu, outside any Session.
func (g *devTier) forgetSess(sid uint64) {
	g.eachLane(func(l *lane) {
		for k, r := range l.recs {
			if k.sid == sid {
				l.stale = append(l.stale, r)
				delete(l.recs, k)
				delete(l.recUsed, k)
			}
		}
		l.dropChains(sid, false)
		l.dropPieces(sid, false)
		freeStaleOf(l)
	})
	if ds := g.sess[sid]; ds != nil {
		g.freeKept(ds)
		ds.closeQueue()
	}
	if sid != 0 {
		g.sessMu.Lock()
		delete(g.sess, sid)
		g.sessMu.Unlock()
	}
	// A clone exists for sessions stepping at once; with one fewer session it
	// may be one too many, and a free one goes back to the budget. The next
	// call that finds every lane taken builds one again.
	kept := g.lanes[:0]
	for _, l := range g.lanes {
		if l.held {
			kept = append(kept, l)
			continue
		}
		g.dv.dropLane(l)
	}
	clear(g.lanes[len(kept):])
	g.lanes = kept
	for _, ds := range g.sess {
		if ds.last != nil && !g.liveLane(ds.last) {
			ds.last = nil
		}
	}
	// The lanes it took bound the tables a device with no block or head
	// otherwise gives back.
	g.dropIfEmpty()
}

// eachLane calls f with lane0 and every clone. Callers hold g.mu.
func (g *devTier) eachLane(f func(*lane)) {
	f(g.lane0)
	for _, l := range g.lanes {
		f(l)
	}
}

// dropLaneGraph retires the recordings made in this view's lane, destroying
// them unless the call is inside its submission, where the next call outside
// one does (see dropGraph). A lane is its call's alone, so nothing in flight
// names them. Callers hold g.mu.
func (g *devTier) dropLaneGraph() {
	for k, r := range g.recs {
		g.stale = append(g.stale, r)
		delete(g.recs, k)
	}
	g.lane.dropChains(0, true)
	g.lane.dropPieces(0, true)
	if !g.inSub {
		freeStaleOf(g.lane)
	}
}

// freeStaleOf destroys a lane's retired recordings. Callers must be outside a
// Session.
func freeStaleOf(l *lane) {
	for i, r := range l.stale {
		r.Free()
		l.stale[i] = nil
	}
	l.stale = l.stale[:0]
}
