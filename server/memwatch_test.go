package server

import (
	"sync"
	"testing"
	"time"
)

// recPolicy records every call the watch makes, and asks to be called again
// after again where set.
type recPolicy struct {
	mu    sync.Mutex
	calls []MemoryChange
	again time.Duration
}

func (p *recPolicy) Settle(e *Engine, c MemoryChange) time.Duration {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.calls = append(p.calls, c)
	return p.again
}

func (p *recPolicy) whys() []MemoryWhy {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]MemoryWhy, len(p.calls))
	for i, c := range p.calls {
		out[i] = c.Why
	}
	return out
}

// fakeCard is one card's reading as a test sets it.
type fakeCard struct {
	mu                         sync.Mutex
	free, held, granted, floor uint64
	total                      uint64
}

func (f *fakeCard) set(free, held, granted uint64) {
	f.mu.Lock()
	f.free, f.held, f.granted = free, held, granted
	f.mu.Unlock()
}

func (f *fakeCard) read() MemoryChange {
	f.mu.Lock()
	defer f.mu.Unlock()
	return MemoryChange{Cards: []MemoryDevice{{Key: "card", Name: "cuda:0", Total: f.total, Free: f.free,
		Held: f.held, Granted: f.granted, Floor: f.floor, Headroom: 256 << 20}}}
}

// watchOn is an engine whose watch reads card on the test's clock, calls p,
// and is started; tick advances the clock by d and waits for the read.
func watchOn(t *testing.T, card *fakeCard, p MemoryPolicy, window time.Duration) (*Engine, func(d time.Duration)) {
	t.Helper()
	ticks := make(chan time.Time)
	e := New(Config{Version: "test", NoMemCache: true, MemoryTicks: ticks, MemoryWindow: window, MemoryPolicy: p,
		MemoryCoalesce: 20 * time.Millisecond})
	e.memReader = card.read
	e.startMemWatch()
	t.Cleanup(e.Close)
	now := time.Unix(1_000_000, 0)
	return e, func(d time.Duration) {
		now = now.Add(d)
		tickAt(e, ticks, now)
	}
}

// tickAt delivers now to the watch and waits for its read to finish.
func tickAt(e *Engine, ticks chan<- time.Time, now time.Time) {
	r0 := e.mem.Load().reads.Load()
	ticks <- now
	for e.mem.Load().reads.Load() == r0 {
		time.Sleep(50 * time.Microsecond)
	}
}

const gib = 1 << 30

// TestTheMemoryWatchActsOnStableChange: the watch's two sources and its
// stability, on a test clock. A card steady at 600 MiB free, above its floor, calls the policy
// never; a swing of 1.5 GiB for ten seconds of a thirty-second window calls
// it never; the same freed for the whole window calls it once, as settled,
// not before the window has passed; jitllm's own free -- a tier gone, its
// held and granted bytes back -- calls it once at the notices, fifty of
// them coalesced, without waiting for a tick or a window; free memory under
// the floor calls it at the read that sees it, once while it stays, again
// when it falls another band.
//
// VIOLATION SIGNATURE. A window of one read ("violation-no-window") calls
// the policy on the swing: the bounce the window is there to stop.
func TestTheMemoryWatchActsOnStableChange(t *testing.T) {
	for _, mode := range []string{"windowed", "violation-no-window"} {
		t.Run(mode, func(t *testing.T) {
			window := 30 * time.Second
			if mode != "windowed" {
				window = time.Nanosecond
			}
			card := &fakeCard{total: 4 * gib, floor: 512 << 20}
			card.set(600<<20, 600<<20, 700<<20)
			rec := &recPolicy{}
			e, tick := watchOn(t, card, rec, window)
			for range 40 {
				tick(time.Second)
			}
			if n := len(rec.whys()); n != 0 {
				t.Fatalf("a steady card called the policy %d times: %v", n, rec.whys())
			}
			card.set(600<<20+3*gib/2, 600<<20, 700<<20)
			for range 10 {
				tick(time.Second)
			}
			card.set(600<<20, 600<<20, 700<<20)
			for range 40 {
				tick(time.Second)
			}
			swing := len(rec.whys())
			if mode != "windowed" {
				if swing == 0 {
					t.Fatalf("with no window the swing called the policy %d times: the gate cannot see the window", swing)
				}
				t.Logf("no window: the ten-second swing called the policy %d time(s): %v", swing, rec.whys())
				return
			}
			if swing != 0 {
				t.Fatalf("a ten-second swing in a thirty-second window called the policy %d times: %v", swing, rec.whys())
			}
			card.set(600<<20+3*gib/2, 600<<20, 700<<20)
			for i := 1; i <= 40; i++ {
				tick(time.Second)
				n := len(rec.whys())
				if i <= 30 && n != 0 {
					t.Fatalf("the freed memory called the policy %d s into a 30 s window", i)
				}
				if i == 32 && n != 1 {
					t.Fatalf("32 s after memory was freed and held, %d calls, want 1: %v", n, rec.whys())
				}
			}
			if w := rec.whys(); len(w) != 1 || w[0] != MemorySettled {
				t.Fatalf("the held free: %v, want one settled call", w)
			}
			room := rec.calls[0].Cards[0].Room()
			if room < gib {
				t.Fatalf("the settled call saw %d bytes of room, want at least 1 GiB of the 1.5 freed", room)
			}

			// jitllm's own: a tier closed, its 600 MiB held and 700 granted
			// back to the card's free memory.
			card.set(600<<20+3*gib/2+600<<20, 0, 0)
			for range 50 {
				e.memNote()
			}
			waitFor(t, "the internal call", func() bool { return len(rec.whys()) == 2 })
			time.Sleep(100 * time.Millisecond)
			if w := rec.whys(); len(w) != 2 || w[1] != MemoryInternal {
				t.Fatalf("fifty notices of jitllm's own free: %v, want one internal call", w)
			}

			card.set(500<<20, 0, 0)
			tick(time.Second)
			for range 5 {
				tick(time.Second)
			}
			if w := rec.whys(); len(w) != 3 || w[2] != MemoryPressure {
				t.Fatalf("free memory under the floor for six reads: %v, want one pressure call", w)
			}
			card.set(100<<20, 0, 0)
			tick(time.Second)
			if w := rec.whys(); len(w) != 4 || w[3] != MemoryPressure {
				t.Fatalf("free memory a band further under the floor: %v, want a second pressure call", w)
			}
			_, n := e.Memory()
			t.Logf("calls %v; reads %d, notices %d", rec.whys(), n.Reads, n.Notes)
			if n.Settled != 1 || n.Internal != 1 || n.Pressure != 2 {
				t.Fatalf("the watch's counts %+v disagree with the calls the policy saw", n)
			}
		})
	}
}

// TestACustomMemoryPolicyIsTheOneCalled: Config.MemoryPolicy replaces the
// default, and the call it asks for again comes with nothing changed; with
// none the watch runs DefaultMemoryPolicy.
//
// VIOLATION SIGNATURE. NoMemoryWatch starts no watch: the policy is never
// called and Memory reads zero.
func TestACustomMemoryPolicyIsTheOneCalled(t *testing.T) {
	for _, mode := range []string{"custom", "violation-off"} {
		t.Run(mode, func(t *testing.T) {
			card := &fakeCard{total: 4 * gib, floor: 256 << 20}
			card.set(2*gib, 0, 0)
			rec := &recPolicy{again: 5 * time.Second}
			ticks := make(chan time.Time)
			e := New(Config{Version: "test", NoMemCache: true, MemoryTicks: ticks, MemoryWindow: 3 * time.Second,
				MemoryPolicy: rec, NoMemoryWatch: mode != "custom"})
			e.memReader = card.read
			e.startMemWatch()
			defer e.Close()
			if mode != "custom" {
				if e.mem.Load() != nil {
					t.Fatalf("NoMemoryWatch started a watch")
				}
				if _, n := e.Memory(); n.Reads != 0 {
					t.Fatalf("NoMemoryWatch: %d reads", n.Reads)
				}
				return
			}
			if w := e.mem.Load(); w == nil || w.policy != MemoryPolicy(rec) {
				t.Fatalf("the watch runs %T, not the policy the configuration named", w.policy)
			}
			now := time.Unix(1_000_000, 0)
			tick := func() { now = now.Add(time.Second); tickAt(e, ticks, now) }
			tick()
			card.set(2*gib+gib, 0, 0)
			for range 5 {
				tick()
			}
			if w := rec.whys(); len(w) != 1 || w[0] != MemorySettled {
				t.Fatalf("a gigabyte freed and held past the window: %v, want one settled call", w)
			}
			for range 5 {
				tick()
			}
			if w := rec.whys(); len(w) != 2 || w[1] != MemoryAgain {
				t.Fatalf("five seconds after a call that asked again in five: %v, want a second, again", w)
			}
		})
	}
	e := New(Config{Version: "test", NoMemCache: true, MemoryTicks: make(chan time.Time)})
	e.memReader = (&fakeCard{}).read
	e.startMemWatch()
	defer e.Close()
	if w := e.mem.Load(); w == nil {
		t.Fatal("no watch with the defaults")
	} else if _, ok := w.policy.(*DefaultMemoryPolicy); !ok {
		t.Fatalf("with no policy named the watch runs %T", w.policy)
	}
}

// TestALoadCallsThePolicy: a load is news. A model whose load found no room
// for a context on its card has no card the readings show, so nothing the
// watch reads changes; the load itself calls the policy, once, as jitllm's
// own, and the policy can open the card it could not (DefaultMemoryPolicy's
// reopen).
//
// VIOLATION SIGNATURE. Without the load's mark (Engine.memLoaded) a load on
// a steady card calls the policy never.
func TestALoadCallsThePolicy(t *testing.T) {
	card := &fakeCard{total: 4 * gib, floor: 512 << 20}
	card.set(600<<20, 600<<20, 700<<20)
	rec := &recPolicy{}
	e, tick := watchOn(t, card, rec, 30*time.Second)
	for range 5 {
		tick(time.Second)
	}
	if n := len(rec.whys()); n != 0 {
		t.Fatalf("a steady card called the policy %d times: %v", n, rec.whys())
	}
	path := modelPath(t, smallModel)
	if _, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: []string{CPUGateID}}); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the load's call", func() bool { return len(rec.whys()) == 1 })
	for range 5 {
		tick(time.Second)
	}
	if w := rec.whys(); len(w) != 1 || w[0] != MemoryInternal {
		t.Fatalf("a load on a steady card: %v, want one internal call", w)
	}
}
