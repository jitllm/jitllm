package engine

import (
	"context"
	"slices"
	"sync"
	"time"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
)

// Turns shares a SET of devices among several models' instances a turn at a
// time: token-level sharing. A pool that takes turns (Pool.TakeTurns) leases a
// session an instance only on its model's turn, any number of the model's
// sessions at once, and the turn passes between tokens: once a generation
// lease has run its quantum of tokens and a session of another model waits
// with its deadline near, and due before every session of the turn by more
// than a switch costs, every lease of the turn is due at its next token
// (Session.Acquire hands it back and asks again), and when the last is back
// the most urgent waiter's model takes the devices. A session's deadline is
// token i's: its first ask, plus the TTFT, plus i TBTs.
//
// Taking the devices moves the model's instance's blocks onto them, and where
// they decline the blocks the instances of the models that ran there before
// leave for the CPU, the least recently run first, each with the history of
// every session that ran on it (moveOn): a history is held once, where its
// instance runs, and is copied only by the move.
//
// The set is one card, several, or the whole tier (an empty set): a model too
// big for one card takes its turn across the cards it needs, and nothing is
// declined for naming more than one.
//
// A quantum below 1 leases for a whole phase: the turn passes once its model
// holds no lease, and while another model waits the holder's new sessions
// wait behind it -- request-level sharing.
type Turns struct {
	// devs is the devices the turns share, by the names a placement uses;
	// empty is every device the attached tier holds (NewTurns).
	devs    []string
	quantum int
	// ttft and tbt are the deadlines (WithTurnDeadlines); lead is how long
	// before one a waiter counts as near, beside the measured move time.
	ttft, tbt, lead time.Duration

	mu sync.Mutex
	// holder is the model whose turn it is, nil between turns; leases the
	// leases the turn has out and id the turn's number. ending says the turn
	// is passing: its leases are due and its model's asks wait. prev is the
	// model the last turn was.
	holder, prev *model.Model
	leases       int
	id           uint64
	ending       bool
	// leased is the sessions holding the turn's leases; since is when the
	// turn began, once its move was made.
	leased []*Session
	since  time.Time
	// least is the shortest turn (WithTurnMinimum); below 0 the last
	// switch's time.
	least time.Duration
	// carry is a session whose prompt lease was the turn's last: its
	// generation lease may continue the turn unless another asks first.
	carry *Session
	// moving says a turn is moving its instance onto the device: every ask
	// waits for it.
	moving  bool
	waiting []*Session
	insts   []*turnInst
	clock   uint64
	wake    chan struct{}
	// moveCost is the last move's time, a measure of what the next costs:
	// with the instance leaving prepared ahead (prefetch), only the commit's.
	moveCost time.Duration
	// prefetch prepares the next move off the device while the turn's tokens
	// run (WithTurnPrefetch); evicts says a move onto the device has had to
	// move another instance off it.
	prefetch, evicts bool
	stats            TurnStats
	// evictFault, set by a gate, replaces the move off the device: its
	// violation.
	evictFault func(in *Instance) error
}

// turnInst is an instance sharing the device and the turn it last ran in.
type turnInst struct {
	in   *Instance
	last uint64
}

// turnMark is a session's state under Turns: when it asked for its prompt
// (at), the tokens it has had since (toks), whether its generation started
// (gen), the turn it last held a lease in, and its position when a token
// was last counted: a lease asked for again between two tokens counts one.
type turnMark struct {
	at   time.Time
	toks int
	gen  bool
	turn uint64
	pos  int
}

// TurnStats is what a device's turns have done.
type TurnStats struct {
	// Turns is the turns the device passed to another model; Preempts the
	// generation leases handed back between tokens for another's turn.
	Turns, Preempts int
	// Placed and Evicted are the instance moves onto the device and off it,
	// Blocks the blocks they moved and KVBytes the history of the sessions
	// the moves took with them. Stranded counts the sessions a move left
	// with history where their instance no longer runs the block.
	Placed, Evicted, Blocks int
	KVBytes                 uint64
	Stranded                int
	// Moving is the time the moves took, Evicting the part of it moving
	// instances off; Declined the blocks the device refused even once every
	// other instance had left it.
	Moving, Evicting time.Duration
	Declined         int
	// Prefetched is the moves off the device prepared ahead of their turn
	// (WithTurnPrefetch) and committed at it.
	Prefetched int
}

// TurnOption configures Turns.
type TurnOption func(*Turns)

// WithTurnMinimum sets the shortest a turn runs before it may be preempted,
// from when its move was made. By default it is the last switch's time, so
// switches never take more than half the device: once deadlines have passed,
// a turn at every quantum spends the device on moves.
func WithTurnMinimum(d time.Duration) TurnOption { return func(t *Turns) { t.least = d } }

// WithTurnPrefetch sets whether the instance a turn will move off the device
// is prepared to leave while the turn before it runs: once a waiter of
// another model asks, or a turn starts with one waiting, the instance its
// turn would move off first (the least
// recently run of another model) reads its pages into the CPU's frames beside
// the tokens (Instance.PrepareMove), so the switch commits the move rather
// than making it. On by default; it prepares
// only once a turn has had to move an instance off.
func WithTurnPrefetch(on bool) TurnOption { return func(t *Turns) { t.prefetch = on } }

// WithTurnDeadlines sets the deadlines a waiter's urgency is measured by: its
// first token ttft after its prompt asked, each next one tbt after that.
// The defaults are 10 s and 100 ms.
func WithTurnDeadlines(ttft, tbt time.Duration) TurnOption {
	return func(t *Turns) { t.ttft, t.tbt = ttft, tbt }
}

// WithTurnLead makes a waiter near its deadline d before it, beside the time
// the last move onto the device took.
func WithTurnLead(d time.Duration) TurnOption { return func(t *Turns) { t.lead = d } }

// NewTurns shares the devices devs names (a card's name, as WithDevices names
// it) among the instances of the pools that take turns on them, a lease
// running quantum tokens before another model's waiter may preempt it;
// quantum < 1 leases for a whole phase.
//
// A turn moves its model's instance onto those devices and nowhere else, so a
// set narrower than the tier leaves the tier's other devices alone. An EMPTY
// devs is every device the attached tier holds, placed by the tier's own
// router: that is what a caller who left its devices to the engine (auto,
// all, a bare backend) has, since such a device has no name a placement can
// use (gpu.Slot.Name).
func NewTurns(devs []string, quantum int, opts ...TurnOption) *Turns {
	named := make([]string, 0, len(devs))
	for _, d := range devs {
		named = append(named, gpu.DeviceName(d))
	}
	t := &Turns{devs: named, quantum: quantum, ttft: 10 * time.Second, tbt: 100 * time.Millisecond, prefetch: true, least: -1}
	for _, o := range opts {
		o(t)
	}
	return t
}

// Stats is what the turns have done.
func (t *Turns) Stats() TurnStats {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.stats
}

// join counts in as an instance sharing the device.
func (t *Turns) join(in *Instance) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if slices.IndexFunc(t.insts, func(ti *turnInst) bool { return ti.in == in }) < 0 {
		t.insts = append(t.insts, &turnInst{in: in})
	}
}

// leave stops counting in, and gives back a move off the device the turns
// prepared for it.
func (t *Turns) leave(in *Instance) {
	t.mu.Lock()
	t.insts = slices.DeleteFunc(t.insts, func(ti *turnInst) bool { return ti.in == in })
	t.mu.Unlock()
	in.Place(func(in *Instance) {
		if p := in.pending; p != nil && p.toCPU {
			p.Cancel()
		}
	})
}

// deadline is when s's next token is due.
func (t *Turns) deadline(s *Session) time.Time {
	return s.tw.at.Add(t.ttft + time.Duration(s.tw.toks)*t.tbt)
}

// urgent is the waiter with the earliest deadline, of a model other than
// not when not is set. Callers hold mu.
func (t *Turns) urgent(not *model.Model) *Session {
	var best *Session
	for _, w := range t.waiting {
		if not != nil && w.model == not {
			continue
		}
		if best == nil || t.deadline(w).Before(t.deadline(best)) {
			best = w
		}
	}
	return best
}

// endTurn passes the turn: no model holds it. Callers hold mu.
func (t *Turns) endTurn() {
	t.holder, t.ending, t.carry = nil, false, nil
	clear(t.leased)
	t.leased = t.leased[:0]
	t.id++
	t.wakeAll()
}

// wakeAll tells every waiting ask that the turn changed. Callers hold mu.
func (t *Turns) wakeAll() {
	if t.wake != nil {
		close(t.wake)
		t.wake = nil
	}
}

// take gives s a lease of the turn for phase p on instance in, waiting for
// its model's turn until ctx ends, and moves in onto the device when the turn
// is a new one.
func (t *Turns) take(ctx context.Context, s *Session, p Phase, in *Instance) error {
	for {
		t.mu.Lock()
		now := time.Now()
		if s.tw.at.IsZero() || p == PhasePrefill && s.tw.gen {
			s.tw = turnMark{at: now, turn: s.tw.turn}
		}
		was := t.holder
		place, ok := t.grant(s, p, in)
		if ok {
			// A turn that starts with another model waiting prepares the
			// move off the device that model's turn will make.
			var next *model.Model
			if w := t.urgent(s.model); t.prefetch && t.evicts && was != s.model && w != nil {
				next = w.model
			}
			if i := slices.Index(t.waiting, s); i >= 0 {
				t.waiting = slices.Delete(t.waiting, i, i+1)
			}
			if p == PhaseGenerate && !s.tw.gen {
				s.tw.gen = true
				s.tw.toks++
			}
			s.tw.turn, s.tw.pos = t.id, s.pos
			t.clock++
			if place != nil {
				place.last = t.clock
				t.moving = true
				t.mu.Unlock()
				t.place(place)
				t.mu.Lock()
				t.moving, t.since = false, time.Now()
				t.wakeAll()
			}
			t.mu.Unlock()
			if next != nil {
				t.prepareOff(next)
			}
			return nil
		}
		ahead := false
		if !slices.Contains(t.waiting, s) {
			t.waiting = append(t.waiting, s)
			ahead = t.prefetch && t.evicts && t.holder != nil && t.holder != s.model
		}
		if t.quantum < 1 && t.holder != nil && t.holder != s.model {
			t.ending = true
		}
		if err := ctx.Err(); err != nil {
			t.mu.Unlock()
			if ahead {
				t.prepareOff(s.model)
			}
			return err
		}
		if t.wake == nil {
			t.wake = make(chan struct{})
		}
		w := t.wake
		t.mu.Unlock()
		if ahead {
			t.prepareOff(s.model)
		}
		select {
		case <-w:
		case <-ctx.Done():
			t.forget(s)
			return ctx.Err()
		}
	}
}

// grant decides s's ask, counting the lease when it is granted, and names
// the instance to move onto the device when it is not there. Callers hold
// mu.
func (t *Turns) grant(s *Session, p Phase, in *Instance) (*turnInst, bool) {
	if t.moving {
		return nil, false
	}
	m := s.model
	if t.carry != nil {
		if t.carry == s && t.holder == m {
			t.carry = nil
			t.leases++
			t.leased = append(t.leased, s)
			return nil, true
		}
		t.endTurn()
	}
	switch {
	case t.holder == m && !t.ending:
	case t.holder == m:
		// A whole-phase turn ending lets a session of it go on to its next
		// phase; a preempted one waits.
		if t.quantum >= 1 || s.tw.turn != t.id {
			return nil, false
		}
	case t.holder != nil:
		return nil, false
	default:
		if w := t.urgent(m); w != nil && t.deadline(w).Before(t.deadline(s)) {
			return nil, false
		}
		if t.prev != nil && t.prev != m {
			t.stats.Turns++
		}
		t.holder, t.prev, t.since = m, m, time.Now()
	}
	t.leases++
	t.leased = append(t.leased, s)
	i := slices.IndexFunc(t.insts, func(ti *turnInst) bool { return ti.in == in })
	if i < 0 {
		t.insts = append(t.insts, &turnInst{in: in})
		i = len(t.insts) - 1
	}
	ti := t.insts[i]
	if ti.last != 0 && t.onDevice(ti) {
		ti.last = t.clock + 1
		return nil, true
	}
	return ti, true
}

// onDevice says the turn moved ti onto the device and nothing has moved it
// off since: it ran last among the instances, or every other is of its own
// model. Callers hold mu.
func (t *Turns) onDevice(ti *turnInst) bool {
	for _, o := range t.insts {
		if o != ti && o.last > ti.last && o.in.m != ti.in.m {
			return false
		}
	}
	return true
}

// give hands l back to the turn, passing the turn when it was the last.
func (t *Turns) give(l *Lease) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.holder != l.Session.model || t.leases == 0 {
		return
	}
	if i := slices.Index(t.leased, l.Session); i >= 0 {
		t.leased = slices.Delete(t.leased, i, i+1)
	}
	t.leases--
	if t.leases > 0 {
		return
	}
	if l.Phase == PhasePrefill && (t.quantum < 1 || !t.ending) {
		t.carry = l.Session
		return
	}
	t.endTurn()
}

// due says l, a generation lease of the turn, should be handed back before
// its next token: the turn is passing, or l has run its quantum and another
// model's waiter nears its deadline, which falls before every deadline of
// the turn's sessions by more than a switch. It counts the token -- once however
// often the lease is asked for between two -- and allocates nothing.
func (t *Turns) due(l *Lease) bool {
	if l.Phase != PhaseGenerate {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	s := l.Session
	if s.pos != s.tw.pos {
		s.tw.pos = s.pos
		s.tw.toks++
		l.ran++
	}
	if t.quantum < 1 {
		return false
	}
	if !t.ending {
		least := t.least
		if least < 0 {
			least = t.moveCost
		}
		if l.ran < t.quantum || time.Since(t.since) < least {
			return false
		}
		w := t.urgent(s.model)
		if w == nil || time.Until(t.deadline(w)) > t.lead+t.moveCost {
			return false
		}
		// The waiter must be due before every session of the turn by more
		// than the switch costs: one that is not gains nothing the turn's
		// sessions do not lose, and once every deadline has passed,
		// switching at each quantum would spend the device on moves.
		dw := t.deadline(w).Add(t.moveCost)
		for _, h := range t.leased {
			if !dw.Before(t.deadline(h)) {
				return false
			}
		}
		t.ending = true
	}
	t.stats.Preempts++
	return true
}

// forget drops s, which is closing, from the waiters and the turn.
func (t *Turns) forget(s *Session) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if i := slices.Index(t.waiting, s); i >= 0 {
		t.waiting = slices.Delete(t.waiting, i, i+1)
		t.wakeAll()
	}
	if t.carry == s {
		t.endTurn()
	}
}

// place moves ti's instance onto the device, moving the other models'
// instances off it, least recently run first, while it declines blocks.
func (t *Turns) place(ti *turnInst) {
	start := time.Now()
	moved, kv, stranded := 0, uint64(0), 0
	evicted, evicting := 0, time.Duration(0)
	off := func(v *turnInst) {
		t0 := time.Now()
		n, b, st := t.evict(v.in)
		evicting += time.Since(t0)
		evicted++
		moved, kv, stranded = moved+n, kv+b, stranded+st
	}
	t.mu.Lock()
	tight := t.evicts
	t.mu.Unlock()
	// A device that has once had to move an instance off is taken whole: an
	// instance placed beside others pages its blocks through slots their
	// resident blocks leave too few of, and a step's page-in is refused.
	for v := t.victim(ti.in.m); tight && v != nil; v = t.victim(ti.in.m) {
		off(v)
	}
	m, b, st, declined := t.moveOn(ti.in)
	moved, kv, stranded = moved+m, kv+b, stranded+st
	for declined > 0 {
		v := t.victim(ti.in.m)
		if v == nil {
			break
		}
		off(v)
		m2, kv2, st2, d2 := t.moveOn(ti.in)
		moved, kv, stranded, declined = moved+m2, kv+kv2, stranded+st2, d2
	}
	took := time.Since(start)
	t.mu.Lock()
	defer t.mu.Unlock()
	if moved > 0 {
		t.stats.Placed++
	}
	t.stats.Evicted += evicted
	if evicted > 0 {
		t.evicts = true
	}
	t.stats.Blocks += moved
	t.stats.KVBytes += kv
	t.stats.Stranded += stranded
	t.stats.Declined += declined
	t.stats.Moving += took
	t.stats.Evicting += evicting
	t.moveCost = took
}

// moveOn moves in's blocks onto the turns' devices: the blocks that moved,
// the history of the sessions they took, the sessions they left behind and
// the blocks the devices declined.
//
// One named device takes the whole range by name (MoveBlocks), so a turn on
// one card of a wider tier puts nothing on the others and brings a block
// there from another card. Anything else goes through placeOntoSet: a set of
// names is offered the range device by device, each taking what the ones
// before it left -- the contiguous run per device the tier's own router
// places -- and no name at all is every device the tier holds with the
// router choosing. A block already on a device of the set is where the turn
// wants it, so none is moved from one of them to another.
func (t *Turns) moveOn(in *Instance) (moved int, kv uint64, stranded, declined int) {
	on := false
	in.With(func(in *Instance) { on = in.onDevs(t.devs) == in.hi-in.lo })
	if on {
		return 0, 0, 0, 0
	}
	in.Place(func(in *Instance) {
		if in.pending != nil {
			in.pending.Cancel()
		}
		var err error
		if len(t.devs) == 1 {
			var mv BlockMove
			mv, err = in.MoveBlocks(in.lo, in.hi, t.devs[0])
			moved, declined = len(mv.Moved), len(mv.Declined)
		} else {
			var placed []int
			placed, err = in.placeOntoSet(in.lo, in.hi, t.devs)
			moved = len(placed)
			// MoveBlocks brings the projection a move to the CPU took home
			// back with the blocks; a placement over a set has no one name
			// to bring it to, so the tier is asked where it fits.
			if moved > 0 {
				in.headBackAny()
			}
			declined = in.hi - in.lo - in.onDevs(t.devs)
		}
		if err != nil && declined == 0 {
			declined = in.hi - in.lo - in.onDevs(t.devs)
		}
		if moved > 0 {
			kv, stranded = in.histFollows()
		}
	})
	return moved, kv, stranded, declined
}

// evict moves in's blocks off the devices to the CPU with every session's
// history of them.
func (t *Turns) evict(in *Instance) (moved int, kv uint64, stranded int) {
	if t.evictFault != nil {
		t.evictFault(in)
		return 0, 0, 0
	}
	ahead := false
	in.Place(func(in *Instance) {
		var mv BlockMove
		if p := in.pending; p != nil && p.toCPU {
			mv, _ = p.Commit()
			ahead = true
		} else {
			mv, _ = in.MoveBlocks(in.lo, in.hi, device.CPU)
		}
		if moved = len(mv.Moved); moved > 0 {
			kv, stranded = in.histFollows()
		}
	})
	if ahead {
		t.mu.Lock()
		t.stats.Prefetched++
		t.mu.Unlock()
	}
	return moved, kv, stranded
}

// prepareOff prepares the move off the devices of the instance a turn of m
// would move off first, while the turn before it runs (WithTurnPrefetch).
func (t *Turns) prepareOff(m *model.Model) {
	v := t.victim(m)
	if v == nil {
		return
	}
	v.in.Place(func(in *Instance) {
		if in.pending == nil && in.onDevs(t.devs) > 0 {
			// One that cannot be prepared is made whole at the switch.
			in.PrepareMove(in.lo, in.hi, device.CPU)
		}
	})
}

// histFollows is the history of the sessions that ran on s, other than the
// one bound, and how many of them hold a block's history where s no longer
// runs the block. Callers hold s.mu.
func (s *Instance) histFollows() (kv uint64, stranded int) {
	for _, o := range s.hist {
		if o == s.Session || o.pos == 0 {
			continue
		}
		kv += s.historyAt(o.pos)
		for li := s.lo; li < s.hi && li < len(o.held) && li < len(s.blockRoutes); li++ {
			if o.held[li].route != s.blockRoutes[li] || !s.heldWhereItRuns(o, li) {
				stranded++
				break
			}
		}
	}
	return kv, stranded
}

// victim is the least recently run instance of another model than m that
// holds blocks on one of the turns' devices, nil when none does.
func (t *Turns) victim(m *model.Model) *turnInst {
	t.mu.Lock()
	cand := make([]*turnInst, 0, len(t.insts))
	for _, o := range t.insts {
		if o.in.m != m {
			cand = append(cand, o)
		}
	}
	t.mu.Unlock()
	slices.SortFunc(cand, func(a, b *turnInst) int { return int(a.last) - int(b.last) })
	for _, o := range cand {
		var n int
		o.in.With(func(in *Instance) { n = in.onDevs(t.devs) })
		if n > 0 {
			return o
		}
	}
	return nil
}

// onDev is how many of s's blocks run on device dev. Callers hold s.mu.
func (s *Instance) onDev(dev string) int {
	n := 0
	for li := s.lo; li < s.hi; li++ {
		if at, ok := s.DeviceOf(li); ok && at == dev {
			n++
		}
	}
	return n
}

// onDevs is how many of s's blocks run on one of the devices devs names, or
// on any device at all when it names none -- a tier whose devices a
// placement cannot name (NewTurns). Callers hold s.mu.
func (s *Instance) onDevs(devs []string) int {
	if len(devs) == 1 {
		return s.onDev(devs[0])
	}
	n := 0
	for li := s.lo; li < s.hi; li++ {
		at, ok := s.DeviceOf(li)
		if !ok {
			continue
		}
		if len(devs) == 0 || slices.Contains(devs, at) {
			n++
		}
	}
	return n
}
