package server

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
)

// The memory watch (.notes/design/memory-watch-policy.md): the server reads
// each card's free memory and the host's on a period, and hears jitllm's own
// moves and frees as they happen (gpu.WithRoomNotify, memNote). Once a change
// is stable it calls the MemoryPolicy, which by default moves the hottest
// models' blocks onto the room and grows the host's page budgets
// (DefaultMemoryPolicy).
//
// Stable is the lowest of each card's available memory -- free, and what
// jitllm's pool holds there -- over a trailing window. Another program's
// free shows only once every reading in the window holds it; jitllm's own
// leaves available memory where it was, so the room it makes shows at once.
// Free memory under the floor is pressure, acted on at the read that sees it.
// A load that ended is news too: a model whose load found no room for a card
// has no card the readings show, and only the policy can open it one.

// MemoryPolicy decides what the server does with memory once a change in it
// is stable (Config.MemoryPolicy). The watch calls Settle from its own
// goroutine, one call at a time and never from a step; again, when not zero,
// asks for another call that long after even if nothing changes (a policy
// that measures what it did). Settle must not unload a model.
type MemoryPolicy interface {
	Settle(e *Engine, c MemoryChange) (again time.Duration)
}

// MemoryWhy is why the watch called the policy.
type MemoryWhy uint8

const (
	// MemorySettled: another program's change held for the whole window.
	MemorySettled MemoryWhy = iota
	// MemoryInternal: jitllm moved or freed memory, or loaded a model.
	MemoryInternal
	// MemoryPressure: a card's free memory fell under its floor.
	MemoryPressure
	// MemoryAgain: the policy asked to be called again.
	MemoryAgain
)

func (w MemoryWhy) String() string {
	switch w {
	case MemorySettled:
		return "settled"
	case MemoryInternal:
		return "internal"
	case MemoryPressure:
		return "pressure"
	case MemoryAgain:
		return "again"
	}
	return ""
}

// MemoryDevice is one card, or the host, as the watch read it.
type MemoryDevice struct {
	// Key is the card's identity (gpu.Hardware.Key), "cpu" for the host;
	// Name what a placement calls it, where a load named it; Ref its backend
	// and ordinal (gpu.Hardware.Ref), which names a card a load chose itself.
	Key, Name, Ref string
	// Total and Free are what the driver, or the host, reports now.
	Total, Free uint64
	// Held is what jitllm holds there, and Granted what its budgets allow:
	// on a card its pool's charge and limit, on the host the models' host
	// bytes and the share they divide (Engine.hostTotal).
	Held, Granted uint64
	// Stable is the lowest Free+Held over the window: what other programs
	// leave jitllm, steadily.
	Stable uint64
	// Floor is what the watch keeps free (KeepFree, else MemoryFloor), and
	// Headroom what the backend's driver takes beyond the ledger
	// (gpu.Room.Headroom).
	Floor, Headroom uint64
	// Unified says a card's memory is the host's.
	Unified bool
	// Pressure says Free fell under Floor at this read.
	Pressure bool
}

// called is what a move onto d is logged as going to: its Name, or its Ref
// where the load chose the card itself and left it unnamed.
func (d MemoryDevice) called() string {
	if d.Name != "" {
		return d.Name
	}
	return d.Ref
}

// Room is what jitllm could be given past what its budgets grant, stably:
// Stable less the larger of Held and Granted, the floor and the headroom.
func (d MemoryDevice) Room() uint64 {
	return sat(sat(sat(d.Stable, max(d.Held, d.Granted)), d.Floor), d.Headroom)
}

// MemoryChange is what the watch read when it called the policy.
type MemoryChange struct {
	At    time.Time
	Why   MemoryWhy
	Cards []MemoryDevice
	Host  MemoryDevice
}

// DefaultMemoryWindow is how long another program's change must hold before
// it is stable, DefaultMemoryEvery how often the watch reads, and
// DefaultMemoryCoalesce how long jitllm's own events gather into one call.
// DefaultMemoryFloor is what the watch leaves free on a card with no
// KeepFree floor, and memBand the move a reading must make to be news.
// The watch on by default, its 30 s window and its 512 MiB floor are the
// user's decision (.notes/design/memory-watch-policy.md, "Defaults"); a
// caller overrides each through Config (NoMemoryWatch, MemoryWindow,
// MemoryFloor).
const (
	DefaultMemoryWindow   = 30 * time.Second
	DefaultMemoryEvery    = time.Second
	DefaultMemoryCoalesce = 100 * time.Millisecond
	DefaultMemoryFloor    = 512 << 20
	memBand               = 256 << 20
	hostBand              = 1 << 30
)

// MemoryCounts is what the watch has done: its reads, finished, the
// notices of jitllm's own moves it heard, and its calls of the policy by
// why.
type MemoryCounts struct {
	Reads                              int64
	Settled, Internal, Pressure, Again int64
	Notes                              int64
}

// memWatch is the server's watch over memory.
type memWatch struct {
	e                       *Engine
	policy                  MemoryPolicy
	every, window, coalesce time.Duration
	ticks                   <-chan time.Time
	note                    chan struct{}
	stop, done              chan struct{}

	// The goroutine's own state: each card's readings, the host's, and
	// what the last call saw.
	cards    map[string]*memSeries
	host     memSeries
	room     map[string]uint64
	pressed  map[string]uint64
	hostRoom uint64
	noted    bool
	againAt  time.Time

	mu   sync.Mutex
	last MemoryChange

	reads, notes                        atomic.Int64
	settled, internal, pressure, againN atomic.Int64
}

// memSeries is one device's available readings over the window.
type memSeries struct {
	at []time.Time
	v  []uint64
}

func (s *memSeries) add(now time.Time, v uint64, window time.Duration) {
	i := 0
	for i < len(s.at) && now.Sub(s.at[i]) > window {
		i++
	}
	if i > 0 {
		s.at = append(s.at[:0], s.at[i:]...)
		s.v = append(s.v[:0], s.v[i:]...)
	}
	s.at, s.v = append(s.at, now), append(s.v, v)
}

// stable is the lowest reading the window holds.
func (s *memSeries) stable() uint64 {
	var lo uint64
	for i, v := range s.v {
		if i == 0 || v < lo {
			lo = v
		}
	}
	return lo
}

// startMemWatch starts the watch once, at the first load, unless the
// configuration turned it off.
func (e *Engine) startMemWatch() {
	e.memOnce.Do(func() {
		if e.cfg.NoMemoryWatch {
			return
		}
		w := &memWatch{e: e, policy: e.cfg.MemoryPolicy, every: e.cfg.MemoryEvery, window: e.cfg.MemoryWindow,
			coalesce: e.cfg.MemoryCoalesce, ticks: e.cfg.MemoryTicks, note: e.memNotes,
			stop: make(chan struct{}), done: make(chan struct{}),
			cards: map[string]*memSeries{}, room: map[string]uint64{}, pressed: map[string]uint64{}}
		if w.policy == nil {
			w.policy = &DefaultMemoryPolicy{}
		}
		if w.every <= 0 {
			w.every = DefaultMemoryEvery
		}
		if w.window <= 0 {
			w.window = DefaultMemoryWindow
		}
		if w.coalesce <= 0 {
			w.coalesce = DefaultMemoryCoalesce
		}
		e.mem.Store(w)
		go w.run()
	})
}

// stopMemWatch ends the watch and waits for it.
func (e *Engine) stopMemWatch() {
	e.memOnce.Do(func() {})
	if w := e.mem.Swap(nil); w != nil {
		close(w.stop)
		<-w.done
	}
}

// memNote tells the watch that jitllm moved or freed memory: a model
// unloaded, a session closed, the host re-divided. It never blocks.
// noteGiveBack tells the watch that a model's history was given back while
// its device owes it blocks relocation sent home for that history's room,
// once none of its requests is running: no device reports that room, and
// the policy takes the blocks back (DefaultMemoryPolicy.reclaimOwed).
func (e *Engine) noteGiveBack(lm *LoadedModel) {
	if e.generating(lm) || lm.owes() == 0 {
		return
	}
	e.memOwed.Store(true)
	e.memNote()
}

// generating says a request of lm's is running.
func (e *Engine) generating(lm *LoadedModel) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	for _, s := range lm.sessions {
		if s.running.Load() {
			return true
		}
	}
	return false
}

// owes is how many blocks relocation sent home that lm's instance's device
// has not taken back.
func (lm *LoadedModel) owes() int {
	n := 0
	lm.inst.With(func(in *engine.Instance) { n = in.Owes() })
	return n
}

func (e *Engine) memNote() {
	select {
	case e.memNotes <- struct{}{}:
	default:
	}
}

func (w *memWatch) run() {
	defer close(w.done)
	ticks := w.ticks
	if ticks == nil {
		t := time.NewTicker(w.every)
		defer t.Stop()
		ticks = t.C
	}
	now := time.Now()
	if w.ticks != nil {
		now = time.Time{}
	}
	var fire <-chan time.Time
	for {
		select {
		case <-w.stop:
			return
		case t, ok := <-ticks:
			if !ok {
				ticks = nil
				continue
			}
			now = t
			w.read(now)
		case <-w.note:
			w.notes.Add(1)
			w.noted = true
			if fire == nil {
				fire = time.After(w.coalesce)
			}
		case <-fire:
			fire = nil
			if w.ticks == nil {
				now = time.Now()
			}
			w.read(now)
		}
	}
}

// read takes one reading of every card and the host and calls the policy
// where it is news: pressure newly under a floor, or room that grew by a
// band since the last call, or the time the policy asked to be called again.
func (w *memWatch) read(now time.Time) {
	defer w.reads.Add(1)
	c := w.e.memRead()
	c.At = now
	why, call := MemoryWhy(0), false
	for i := range c.Cards {
		d := &c.Cards[i]
		s := w.cards[d.Key]
		if s == nil {
			s = &memSeries{}
			w.cards[d.Key] = s
		}
		s.add(now, d.Free+d.Held, w.window)
		d.Stable = s.stable()
		d.Pressure = d.Free < d.Floor
		if d.Pressure {
			if p, was := w.pressed[d.Key]; !was || d.Free+memBand <= p {
				w.pressed[d.Key] = d.Free
				why, call = MemoryPressure, true
			}
		} else {
			delete(w.pressed, d.Key)
		}
		room := d.Room()
		last, seen := w.room[d.Key]
		switch {
		case !seen || room < last:
			w.room[d.Key] = room
		case room >= last+memBand:
			w.room[d.Key] = room
			if !call {
				why, call = MemorySettled, true
			}
		}
	}
	w.host.add(now, c.Host.Free+c.Host.Held, w.window)
	c.Host.Stable = w.host.stable()
	switch hr := c.Host.Room(); {
	case c.Host.Granted > 0 && c.Host.Free+c.Host.Held+hostBand <= c.Host.Granted:
		c.Host.Pressure = true
		if !call {
			why, call = MemoryPressure, true
		}
	case hr < w.hostRoom:
		w.hostRoom = hr
	case hr >= w.hostRoom+hostBand:
		w.hostRoom = hr
		if !call {
			why, call = MemorySettled, true
		}
	}
	if call && why == MemorySettled && w.noted {
		why = MemoryInternal
	}
	if w.e.memLoaded.Swap(false) && !call {
		why, call = MemoryInternal, true
	}
	if w.e.memOwed.Swap(false) && !call {
		why, call = MemoryInternal, true
	}
	if !call && !w.againAt.IsZero() && !now.Before(w.againAt) {
		why, call = MemoryAgain, true
	}
	w.noted = false
	c.Why = why
	w.mu.Lock()
	w.last = c
	w.mu.Unlock()
	if !call {
		return
	}
	switch why {
	case MemorySettled:
		w.settled.Add(1)
	case MemoryInternal:
		w.internal.Add(1)
	case MemoryPressure:
		w.pressure.Add(1)
	case MemoryAgain:
		w.againN.Add(1)
	}
	w.e.memMu.Lock()
	again := w.policy.Settle(w.e, c)
	w.e.memMu.Unlock()
	w.againAt = time.Time{}
	if again > 0 {
		w.againAt = now.Add(again)
	}
	// What the policy moved is the next reading's news, not this one's.
	w.hostRoom = c.Host.Room()
}

// memRead is every card the loaded models' tiers hold, each card once, and
// the host. A test replaces it (Engine.memReader).
func (e *Engine) memRead() MemoryChange {
	if e.memReader != nil {
		return e.memReader()
	}
	var c MemoryChange
	seen := map[string]int{}
	for _, lm := range e.Models() {
		g := lm.gpuTier()
		if g == nil {
			continue
		}
		for _, r := range g.Rooms() {
			if !r.OK {
				continue
			}
			if i, ok := seen[r.Key]; ok {
				d := &c.Cards[i]
				d.Held, d.Granted = max(d.Held, r.PoolUsed), max(d.Granted, r.PoolLimit)
				if d.Name == "" {
					d.Name = r.Name
				}
				if d.Ref == "" {
					d.Ref = r.Ref
				}
				continue
			}
			seen[r.Key] = len(c.Cards)
			c.Cards = append(c.Cards, MemoryDevice{Key: r.Key, Name: r.Name, Ref: r.Ref, Total: r.Total, Free: r.Free,
				Held: r.PoolUsed, Granted: r.PoolLimit, Floor: e.memFloor(r), Headroom: r.Headroom, Unified: r.Unified})
		}
	}
	c.Host = MemoryDevice{Key: "cpu", Name: "cpu"}
	if e.hostBudget > 0 {
		return c
	}
	e.mu.Lock()
	c.Host.Held, c.Host.Granted = e.heldLocked(), e.hostTotal()
	e.mu.Unlock()
	c.Host.Free = e.availNow()
	return c
}

// memFloor is what the watch keeps free on a card: its KeepFree floor where
// one is set, else MemoryFloor.
func (e *Engine) memFloor(r gpu.Room) uint64 {
	if r.Floor > 0 {
		return r.Floor
	}
	if e.cfg.MemoryFloor > 0 {
		return e.cfg.MemoryFloor
	}
	return DefaultMemoryFloor
}

// Memory is what the watch read last, and what it has done; zero before the
// first load or with the watch off.
func (e *Engine) Memory() (MemoryChange, MemoryCounts) {
	w := e.mem.Load()
	if w == nil {
		return MemoryChange{}, MemoryCounts{}
	}
	w.mu.Lock()
	c := w.last
	w.mu.Unlock()
	return c, MemoryCounts{Reads: w.reads.Load(), Notes: w.notes.Load(), Settled: w.settled.Load(),
		Internal: w.internal.Load(), Pressure: w.pressure.Load(), Again: w.againN.Load()}
}

// sat is a-b, or 0 below it.
func sat(a, b uint64) uint64 {
	if a > b {
		return a - b
	}
	return 0
}
