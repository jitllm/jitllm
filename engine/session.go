package engine

import (
	"errors"
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/nn"
)

// Session is one conversation's history: what moves with it from instance
// to instance. Opening one composes nothing.
type Session struct {
	// model is the session's; limit the most positions its history holds,
	// kvFormat its pages' format and span the blocks it has history of, as
	// the instance it was laid out by has (holds). lease is the lease it
	// holds, nil between phases.
	model    *model.Model
	limit    int
	kvFormat nn.KVFmt
	span     [2]int
	lease    *Lease
	// sched is the scheduler that leases the session; on the instance whose
	// calls last ran for it (use), which Close hands its own session back.
	sched Scheduler
	on    *Instance
	// held1 is the lease the default scheduler hands out, kept in the
	// session so acquiring one allocates nothing.
	held1 Lease
	// tw is the session's state under a device's turns (Turns).
	tw  turnMark
	pos int
	// logits is what the session's last step ended on.
	logits []float32
	// argmax is the token the session's last step left for its last row in
	// place of its logits (Run.Argmax, Run.Draw), where argmaxSet.
	argmax    int32
	argmaxSet bool
	// parked is Park's: the session is preempted. ParkedOut and ParkedIn
	// count the KV pages Park sent to the store and Resume brought back
	// (park.go).
	parked    bool
	parkStore *MemStore
	// parkPrev is the store ParkInto swapped out, given back by Resume.
	parkPrev            KVStore
	ParkedOut, ParkedIn int64
	// kv is the paged KV history (see engine/model/kvpage.go). Pages are committed as
	// the sequence reaches them rather than reserved for the whole context.
	kv *kvCache
	// spanTok is every row's token of the mixed prompt being prefilled, -1
	// for a row that has none (tokensOf): what a model with per-layer
	// embeddings, or DeepSeek V4's hash blocks, read where the prefill has no
	// ids. nil outside one.
	spanTok []int32
	// srcTok is the row source's tokens of the mixed prompt being prefilled
	// (spanSrc), kept from prompt to prompt.
	srcTok []int32
	// kvSkipped is what the last PrefillCached restored rather than computed,
	// and kvPrompt the rows of the prompt it restored them for.
	kvSkipped, kvPrompt int
	// promptRows counts the prompt rows this session ran through its blocks,
	// over its life (PrefillRows): what a benchmark checks to show a prompt
	// was computed, not restored.
	promptRows int
	// forwardPrompts counts the prompts run a token at a time through the
	// decode path (WithPrefillForwardRows).
	forwardPrompts int
	// interrupt, when set, is asked before every prefill chunk, told the
	// sequence's position (SetPrefillInterrupt).
	interrupt func(pos int) bool
	// bpos is the sequence's position as a row of a step, one entry. pos
	// stays the high-water mark: the maxSeq bound and Pos() read it.
	bpos []int
	// rmarks is, per slot, how the rows turn where an image has laid them
	// out off their cache positions (mrope.go). Empty for every sequence
	// that has seen no image, and on every single-axis model.
	rmarks    model.RopeMarks
	retireErr error // a device reset Retire or Reset could not make; see Retire
	// ld is the session's view of its instance's device, which holds its
	// history there; ldRoom to ldQSA are ld's optional faces, nil where it
	// has none, set with ld (setLD). tier is the device ld was attached
	// from, and held is where each block's history is while the session is
	// not the one its instance runs (use, heldBlock).
	ld nn.LayerDevice
	// routes is the devices the session's blocks run on (route): its card
	// view and its calls on the CPU device (lanes, bound by the instance it
	// leases, bindLanes).
	routes [2]route
	// req is a marker head's request words (MarkScores), mark the run of its
	// readout or of an embedding's (embedPrefill).
	req      []uint32
	mark     embedMode
	embRun   [1]nn.KeyRun
	ldRoom   nn.RoomReporter
	ldSpill  nn.Spiller
	ldKeep   nn.HistoryKeeper
	ldStep   nn.SessionStepper
	ldRows   nn.RowsDevice
	ldInputs nn.LayerInputDevice
	ldMarks  nn.RopeMarksDevice
	// markErr is the device's failure to hold a sequence's rotary marks
	// (sendMarks), which the next call returns (marksHeld).
	markErr  error
	ldEmbed  nn.EmbedDevice
	ldPrompt nn.PromptDevice
	tier     nn.LayerDevice
	held     []heldBlock
	// kvRoom is the positions ld holds room for (reserveRuns), 0 when not
	// known.
	kvRoom int
	// away says the bound session's history is not where its instance
	// places the blocks, held says where it is (Park).
	away bool
	// recMark is where the cached prompt in flight parts from the one before
	// it (markParting), a restore point beside the spaced ones; recLast is
	// that one's key.
	recMark int
	recLast []int32
	// recPrefill says a chunked prefill is running, which keeps its restore
	// points itself (recRowPoint).
	recPrefill bool
}

// borrow runs s's calls on o's view of the device: the view, its faces and
// the route over it. A call's session holds no history past the call, so
// on the view it writes none another call reads.
func (s *Session) borrow(o *Session) {
	s.ld, s.tier, s.routes[routeView] = o.ld, o.tier, o.routes[routeView]
	s.ldRoom, s.ldSpill, s.ldKeep, s.ldStep, s.ldRows = o.ldRoom, o.ldSpill, o.ldKeep, o.ldStep, o.ldRows
	s.ldInputs, s.ldMarks, s.ldEmbed, s.ldPrompt = o.ldInputs, o.ldMarks, o.ldEmbed, o.ldPrompt
}

// heldBlock is where a session's history of one block is while the session is
// not the one its instance runs (Session.held): the route it is on, and the
// name of the device holding it where that route is a device's. The route
// alone cannot say which -- two instances of one tier run a block on
// different cards, each session routed to its own copy -- so a session
// leasing the second after the first would keep its history on the first's
// card (comeBack).
type heldBlock struct {
	route int8
	on    string
}

// use makes sess the session s's calls run for. A block s places
// differently from where sess's history is moves that history over, the
// source freed once it has; s's device calls go through sess's view. It
// composes nothing and, with every block where sess left it, allocates
// nothing.
func (s *Instance) use(sess *Session) error {
	if s.Session == sess {
		return s.comeBack()
	}
	if cur := s.Session; cur != nil && !cur.away {
		s.hold(cur)
	}
	s.Session = sess
	sess.on = s
	s.bindLanes(sess)
	if sess.kvFormat != s.kvFmt {
		if err := s.relayout(); err != nil {
			return err
		}
	}
	if sess != s.own && !slices.Contains(s.hist, sess) {
		s.hist = append(s.hist, sess)
	}
	s.headTo(sess)
	if err := s.attachTier(); err != nil {
		return err
	}
	if s.kv.devAt != nil {
		s.kv.devAt, s.kv.copyAt, s.kv.convAt = s.devAtFn()
	}
	if s.kv.recAt != nil {
		s.kv.recAt, s.kv.endsAt = s.recFns()
	}
	sess.away = true
	return s.comeBack()
}

// relayout lays the bound session's history out in the instance's format:
// one written before the instance stepped its cache down for a device
// (SetDeviceLayers), or on an instance of another format. What it wrote
// comes along (recode).
func (s *Instance) relayout() error {
	sess := s.Session
	l := s.kvl
	l.maxSeq = sess.limit
	old := sess.kv
	kv := newKVCacheRange(s.c, old.id, 1, l, old.store, s.opt.kvPage, s.lo, s.hi, old.view, s.storage().PagePool(), s.histOf, s.histMore, s.histPlanes(), s.winOf)
	kv.reserve(sess.limit)
	kv.ns, kv.budget = old.ns, old.budget
	if err := kv.useArenas(sess.limit, s.kvArenaFor); err != nil {
		return err
	}
	if err := s.recode(old, kv); err != nil {
		kv.giveBack()
		return err
	}
	sess.kv = kv
	old.giveBack()
	sess.kvFormat = s.kvFmt
	return nil
}

// recode carries the bound session's history of s.pos positions from old,
// in the format it was written in, into kv, in the instance's: each block's
// the CPU holds faulted in, widened to float32 and narrowed again through
// the CPU device's conversions of each format, composed with the instance
// (partsPlan), through kvCache.MigrateKV. A block whose history
// is on a device keeps it there, in the device's own format.
func (s *Instance) recode(old, kv *kvCache) error {
	sess := s.Session
	for li := s.lo; li < s.hi && li < len(old.layers) && s.pos > 0; li++ {
		if old.layers[li].p == 0 || s.readsOther(li) || li < len(sess.held) && sess.held[li].route == routeView {
			continue
		}
		old.window(li, 0, s.pos)
		l := old.kvl.atLayer(s.c, li)
		n := s.pos * l.nKV * l.headDim
		k, v := make([]float32, n), make([]float32, n)
		if !old.MigrateKV(li, k, v, s.pos, false, s.kvConvs[old.kvl.fmt]) || !kv.MigrateKV(li, k, v, s.pos, true, s.kvConvs[kv.kvl.fmt]) {
			return fmt.Errorf("model: block %d's history of %d positions would not go from %v to %v", li, s.pos, sess.kvFormat, s.kvFmt)
		}
	}
	return nil
}

// comeBack brings the bound session's history to where s places each
// block, when it is elsewhere (use, Park). A device's NAME decides as well
// as its route: a history on another card of one tier than the card this
// instance runs the block on comes home and goes up to that card, since the
// pages it is in belong to the card holding it.
func (s *Instance) comeBack() error {
	sess := s.Session
	if !sess.away || sess.parked {
		return nil
	}
	for li := s.lo; li < s.hi; li++ {
		want, has := s.devAt(li), li < len(sess.held) && sess.held[li].route == routeView
		if want == has && (!has || s.heldWhereItRuns(sess, li)) {
			continue
		}
		if has && want {
			if err := s.moveHistory(li, false); err != nil {
				return err
			}
			s.heldAt(sess, li, routeLanes)
		}
		if err := s.moveHistory(li, want); err != nil {
			return err
		}
		s.heldAt(sess, li, s.blockRoutes[li])
	}
	sess.away = false
	s.crossSettle()
	return nil
}

// heldWhereItRuns says sess's history of block li, which is on a device, is
// on the device s runs the block on. A tier whose devices carry no name has
// one route a block, so there is nothing to compare (ownDeviceOf).
func (s *Instance) heldWhereItRuns(sess *Session, li int) bool {
	on, ok := s.ownDeviceOf(li)
	if !ok || li >= len(sess.held) || sess.held[li].on == "" {
		return true
	}
	return sess.held[li].on == on
}

// heldAt records that sess's history of block li is on route r, where s
// places it, and -- where that route is a device's and the tier names its
// devices -- on which of them (held).
func (s *Instance) heldAt(sess *Session, li int, r int8) {
	if li >= len(sess.held) {
		return
	}
	h := heldBlock{route: r}
	if r == routeView {
		if nd, ok := s.ld.(nn.NamedDevice); ok {
			h.on, _ = nd.DeviceOf(li)
		}
	}
	sess.held[li] = h
}

// hold records where sess's history of every block is, as s places each and
// its view of the tier names the device holding it: the session is about to
// stop being the one s runs, and its next run brings the history back under
// the instance it then leases (comeBack). sess is the bound session, so its
// view is the one s's calls read.
func (s *Instance) hold(sess *Session) {
	nd, named := s.ld.(nn.NamedDevice)
	sess.held = sess.held[:0]
	for li, r := range s.blockRoutes {
		h := heldBlock{route: r}
		if named && r == routeView {
			h.on, _ = nd.DeviceOf(li)
		}
		sess.held = append(sess.held, h)
	}
}

// heldAsPlaced says sess's history is, block for block, where s places each:
// the same route, and the same device where the tier names them.
func (s *Instance) heldAsPlaced(sess *Session) bool {
	if len(sess.held) != len(s.blockRoutes) {
		return false
	}
	for li := range sess.held {
		if sess.held[li].route != s.blockRoutes[li] || !s.heldWhereItRuns(sess, li) {
			return false
		}
	}
	return true
}

// attachTier gives the bound session a view of s's device: its own, from
// s's device, where it has none or one of another device -- its history
// there coming to the CPU first.
// borrowsJIT reports whether this instance runs on another's JIT, which that
// owner attaches to a device and closes: none does.
func (s *Instance) borrowsJIT() bool { return false }

func (s *Instance) attachTier() error {
	sess := s.Session
	if sess.ld != nil && sess.tier == s.ldCand {
		if !s.borrowsJIT() {
			shareActWindow(s.m, sess.ld)
		}
		return nil
	}
	if sess.ld != nil {
		for li := range sess.held {
			if sess.held[li].route != routeView {
				continue
			}
			if !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
				return fmt.Errorf("model: block %d's history would not leave its device%s: %w", li, s.devWhy(), ErrNotHome)
			}
			sess.ld.ReleaseLayers(li, li+1)
			sess.held[li] = heldBlock{route: routeLanes}
		}
		if d, ok := sess.ld.(nn.Session); ok {
			d.Detach()
		}
		sess.ld, sess.tier = nil, nil
	}
	if s.ldCand == nil {
		return nil
	}
	ld := s.ldCand
	if a, ok := ld.(nn.Attacher); ok {
		ld = a.Attach()
	}
	s.setLD(ld)
	sess.tier, sess.kvRoom = s.ldCand, 0
	if !s.borrowsJIT() {
		shareActWindow(s.m, ld)
	}
	return nil
}

// moveHistory moves block li's history of the bound session to the device
// s runs it on (dev) or to the CPU, and frees the side it left.
func (s *Instance) moveHistory(li int, dev bool) error {
	s.kvRoom = 0
	if !dev {
		if !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
			return fmt.Errorf("model: block %d's history would not come to the CPU%s: %w", li, s.devWhy(), ErrNotHome)
		}
		s.releaseHome(li, li+1)
		return nil
	}
	w, plan := s.offerWeights(li, false), *s.planFor(li)
	// A cut block's history goes with its half's plan: the card holds that
	// half, and shares a block only with a session offering its graph.
	if s.cutAt(li) {
		first, _, ok, err := s.cutBlock(li)
		if err != nil {
			return err
		}
		if ok {
			w, plan = s.halfWeights(li), first
		}
	}
	// The history goes where the instance runs the block: by name, since
	// another instance on the tier may run its copy on another card.
	took := false
	if on, ok := s.ownDeviceOf(li); ok {
		var err error
		if took, err = s.ld.(nn.NamedDevice).PrepLayerOn(on, li, &plan, &w); err != nil {
			return err
		}
	} else {
		took = s.ld.PrepLayer(li, &plan, &w)
	}
	if !took {
		return fmt.Errorf("model: the device holding block %d has no room for this session's history of it%s%s", li, s.devWhy(), s.roomAdvice())
	}
	if !s.ld.ReserveKV(s.pos) || !s.migrateKV(li, s.pos, true) || !s.migrateRec(li, true) {
		s.ld.ReleaseLayers(li, li+1)
		return fmt.Errorf("model: block %d's history would not move to its device", li)
	}
	if li < len(s.kv.layers) {
		s.kv.layers[li].dropResident()
	}
	return nil
}

// ownDeviceOf is the device the instance's own session runs block li on,
// where the bound session is another one whose view names devices. A tier
// whose devices carry no name has one route a block, the bound session's
// own (PrepLayer): there is no name to place by.
func (s *Instance) ownDeviceOf(li int) (string, bool) {
	if s.own == nil || s.own == s.Session {
		return "", false
	}
	if _, ok := s.ld.(nn.NamedDevice); !ok {
		return "", false
	}
	nd, ok := s.own.ld.(nn.NamedDevice)
	if !ok {
		return "", false
	}
	on, ok := nd.DeviceOf(li)
	return on, ok && on != ""
}

// devAtFn and recFns are s's methods a session's cache asks through, made
// once per instance so binding a session allocates nothing.
func (s *Instance) devAtFn() (func(int) nn.KVShareDevice, func(int) nn.KVShareDevice, func(nn.KVFmt) nn.KVConvDevice) {
	if s.fnDevAt == nil {
		s.fnDevAt, s.fnCopyAt, s.fnConvAt = s.kvDevAt, s.kvCopyAt, s.kvConvAt
	}
	return s.fnDevAt, s.fnCopyAt, s.fnConvAt
}

// kvConvAt is the conversion between floats and a history of format f.
func (s *Instance) kvConvAt(f nn.KVFmt) nn.KVConvDevice { return s.kvConvs[f] }

func (s *Instance) recFns() (func(int) bool, func(int) [kvEndSeats]uint8) {
	if s.fnRecAt == nil {
		s.fnRecAt, s.fnEndsAt = s.recPointAt, s.endsAt
	}
	return s.fnRecAt, s.fnEndsAt
}

// Limit is the most positions the session's history holds.
func (s *Session) Limit() int { return s.limit }

// Settle brings sess's history to where s places each block, sess need
// hold no lease: after s moved blocks, so that no session's device view
// keeps a block it no longer runs there.
func (s *Instance) Settle(sess *Session) error {
	var err error
	s.As(sess, func(s *Instance) {
		if sess.ld == nil && sess.tier == nil {
			return // a session that never ran on a device holds nothing there
		}
		err = s.comeBack()
	})
	return err
}

// forget lets go of sess, which is closing or leaving for another
// instance: where its history is (held) is taken first, and the instance's
// calls run for its own session again, its single matvecs through that
// session's view.
func (s *Instance) forget(sess *Session) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if i := slices.Index(s.hist, sess); i >= 0 {
		s.hist = slices.Delete(s.hist, i, i+1)
	}
	if s.Session != sess || s.own == nil {
		return
	}
	s.bindOwn()
}

// retire is sess, sharing its history (ShareKV) and closing, handing the
// page it was writing to the store, as Reset and Close do for the bound
// session (kvCache.retireTail). A history that is not where the instance
// places its blocks (parked, or moved since) keeps it: the names would go
// to the wrong device.
func (s *Instance) retire(sess *Session) {
	if sess.kv == nil || sess.kv.share == nil || sess.pos == 0 {
		return
	}
	s.As(sess, func(in *Instance) {
		// As marks an unbound session away; its held is where it left its
		// history.
		if sess.ld != nil && (sess.parked || sess.away && !in.heldAsPlaced(sess)) {
			return
		}
		in.rewound(0)
		in.kv.retireTail(in.pos)
		in.pos = 0
	})
}

// bindOwn binds the instance's own session, the bound one's place taken
// first: its calls run for no session's history, its single matvecs
// through its own view.
func (s *Instance) bindOwn() {
	if sess := s.Session; !sess.away {
		s.hold(sess)
		sess.away = true
	}
	s.Session = s.own
	s.own.away = true
	s.headTo(s.own)
	if s.own.ld != nil && !s.borrowsJIT() {
		shareActWindow(s.m, s.own.ld)
	}
}

// headTo points the device's head at sess's logits: a token's projection
// lands in the session the instance runs for.
func (s *Instance) headTo(sess *Session) {
	for _, h := range [2]*nn.Head{s.head, s.headReady} {
		if h != nil && !h.RowLogits {
			h.Logits = sess.logits
		}
	}
}

// settleHist brings the history of every session under s (hist), and the
// instance's own session's view, beside the bound one to where s now places
// each block, and binds the bound one again: a move of the instance's
// blocks moves its sessions' histories with it, and no view keeps a block
// the instance moved off. A session whose history would not move stays away
// and comes back at its next run (use). The error is the first history that
// would not leave its device (ErrNotHome), else the first that would not
// move.
func (s *Instance) settleHist() error {
	cur := s.Session
	// A run's call keeps no history, and the sessions holding the
	// instance's are not its to move.
	if s.settling || s.own == nil || s.run != nil {
		return nil
	}
	s.settling = true
	defer func() { s.settling = false }()
	var err error
	keep := func(e error) {
		if e != nil && (err == nil || errors.Is(e, ErrNotHome) && !errors.Is(err, ErrNotHome)) {
			err = e
		}
	}
	for _, o := range s.hist {
		if o == cur || o.parked || o.ld == nil && o.tier == nil {
			continue
		}
		keep(s.use(o))
	}
	if o := s.own; o != cur && o.ld != nil {
		keep(s.use(o))
	}
	switch {
	case s.Session == cur:
	case cur == s.own:
		s.bindOwn()
	default:
		keep(s.use(cur))
	}
	return err
}

// settled is a placement call's error err, settleHist run after it: a
// history that would not leave a device the instance no longer runs it on
// (ErrNotHome) is the call's error too. One with no room where the instance
// now places it stays where it is and comes back at its session's next run
// (use).
func (s *Instance) settled(err error) error {
	if e := s.settleHist(); errors.Is(e, ErrNotHome) && !errors.Is(err, ErrNotHome) {
		return errors.Join(err, e)
	}
	return err
}

// roomFor answers a session that could not bring its history to s's
// placement (err) by moving blocks to the CPU, every session's history of
// each with them, until every session's fits (relocateUntil), the own
// session bound for the moves: it holds no history to carry. err where they
// do not.
func (s *Instance) roomFor(err error) error {
	if !s.relocate || !s.listed(routeLanes) || s.own == nil || s.ld == nil {
		return err
	}
	if s.Session != s.own {
		if e := s.use(s.own); e != nil {
			return err
		}
	}
	s.relocateUntil(0, func() bool { return s.settleHist() == nil })
	if e := s.settleHist(); e != nil {
		return err
	}
	return nil
}

// useRoom is use, a history the placement has no room for met by roomFor.
func (s *Instance) useRoom(sess *Session) error {
	err := s.use(sess)
	if err == nil {
		return nil
	}
	if err = s.roomFor(err); err != nil {
		return err
	}
	return s.use(sess)
}

// leave lets go of the instance the session last ran on when its next call
// runs on another, before that one is locked: two instances' locks are never
// held at once.
func (s *Session) leave(next *Instance) {
	if s.on != nil && s.on != next {
		s.on.forget(s)
		s.on = nil
	}
}

// Bind calls f with the instance locked and sess bound as a step binds it:
// its view of the instance's device attached and its history where the
// instance places each block. A move prepared for sess (PrepareMove) is
// committed the same way, sess bound.
func (s *Instance) Bind(sess *Session, f func(*Instance)) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.useRoom(sess); err != nil {
		return err
	}
	f(s)
	return nil
}

// Place calls f with the instance locked and its own session bound, its view
// where the instance places each block: a placement (SetDeviceLayers,
// SetGPULayers, PlaceBlocks, MoveBlocks) moves every session's history with
// the blocks (settleHist), so it runs as no session in particular, and a
// session that never ran on the device needs no view of it to move it.
func (s *Instance) Place(f func(*Instance)) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	// bindOwn leaves the own session bound but away: it comes back first, or
	// the blocks it places would hold history in its view that its held
	// routes never record, and no settle would let them go.
	if s.own != nil && (s.Session != s.own || s.own.away) {
		if err := s.use(s.own); err != nil {
			return err
		}
	}
	f(s)
	return nil
}

// vacate brings every other session's history of blocks [lo, hi) to the
// CPU, the own session's view among them, and lets their views of the blocks
// go, and settleHist brings them after the blocks once they have landed. It
// is what a move the tier will not make card to card costs: such a move
// takes a block with one view holding it. A move the tier makes takes every
// session's history to the target instead (carryHist), and vacates none of
// them. It reports the histories it brought home and their bytes.
func (s *Instance) vacate(lo, hi int) (int, uint64, error) {
	cur := s.Session
	defer func() { s.Session = cur }()
	homed, bytes := 0, uint64(0)
	release := func(o *Session) error {
		if o == cur || o.ld == nil || o.parked {
			return nil
		}
		s.Session = o
		for li := lo; li < hi && li < len(o.held); li++ {
			if o.held[li].route != routeView {
				continue
			}
			n, err := s.homeHist(o, li)
			if err != nil {
				return err
			}
			homed, bytes = homed+1, bytes+n
		}
		o.away = true
		return nil
	}
	if !cur.away {
		s.hold(cur)
	}
	for _, o := range s.hist {
		if err := release(o); err != nil {
			return homed, bytes, err
		}
	}
	if s.own != nil {
		err := release(s.own)
		return homed, bytes, err
	}
	return homed, bytes, nil
}

// homeHist brings the bound session's history of block li to the CPU and
// lets its view of the block go: o is the bound session, whose held says
// where its history now is. It reports the bytes that came home.
func (s *Instance) homeHist(o *Session, li int) (uint64, error) {
	n := s.blockHistoryAt(li, s.pos) + s.recBytesOf(li)
	if !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
		return 0, fmt.Errorf("model: block %d's history would not leave its device%s: %w", li, s.devWhy(), ErrNotHome)
	}
	o.ld.ReleaseLayers(li, li+1)
	o.held[li] = heldBlock{route: routeLanes}
	return n, nil
}

// With calls f with the instance locked: a read of its placement while
// sessions lease it.
func (s *Instance) With(f func(*Instance)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f(s)
}

// As is With with the instance's calls reading and writing sess's history
// where it is, sess need hold no lease: a read, a Park or a Resume of a
// session that is not running. What f moves of it, its next run (use)
// brings back under the instance's placement.
func (s *Instance) As(sess *Session, f func(*Instance)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if prev := s.Session; prev != sess {
		if !prev.away {
			s.hold(prev)
		}
		sess.away = true
		s.Session = sess
		defer func() { s.Session = prev }()
	}
	f(s)
}

// HistorySpans is the session's history as a prompt that rebuilds it: each
// run of token ids a span of them, and each picture's rows the span rows
// gives for the key they were named by (model.Span.Key), so a fresh session
// prefilling them holds what this one holds. Rows nothing named
// (ForwardEmbd, an embedding span with no key) have nothing to rebuild them
// from.
func (s *Session) HistorySpans(rows func(model.RowsKey) (model.Span, bool)) ([]model.Span, error) {
	kc := s.kv
	if len(kc.seq) != s.pos {
		return nil, fmt.Errorf("model: the history names %d of its %d positions; the rest are rows nothing named",
			len(kc.seq), s.pos)
	}
	var out []model.Span
	for i := 0; i < len(kc.seq); {
		if kc.seq[i] >= 0 {
			j := i
			for j < len(kc.seq) && kc.seq[j] >= 0 {
				j++
			}
			out = append(out, model.Span{Tokens: slices.Clone(kc.seq[i:j])})
			i = j
			continue
		}
		k := kc.named[-1-kc.seq[i]].key
		sp, ok := rows(k)
		n := 0
		if ok {
			n = sp.N(s.model.Cfg.NEmbd)
		}
		if n == 0 || i+n > len(kc.seq) {
			return nil, fmt.Errorf("model: position %d holds a picture's rows, and no span of them is given", i)
		}
		for j := range n {
			v := kc.seq[i+j]
			if v >= 0 || kc.named[-1-v].key != k || kc.named[-1-v].row != int32(j) {
				return nil, fmt.Errorf("model: positions %d to %d hold rows other than the given picture's", i, i+n)
			}
		}
		out = append(out, sp)
		i += n
	}
	return out, nil
}
