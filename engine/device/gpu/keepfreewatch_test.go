package gpu

import (
	"sync/atomic"
	"testing"
	"time"
)

// swingDev is a fake card whose free memory the test moves while a watch
// reads it, as another process does.
type swingDev struct {
	*fakeDev
	free *atomic.Uint64
}

func (d swingDev) Mem() (free, total uint64, err error) { return d.free.Load(), d.total, nil }

// TestWatchesMoveOneCardsPool: four tiers spending one card's pool, each
// with its own watch, as a registry hands one card to four models, while the
// card's free memory swings across the floor: the watches lower and raise
// the pool's limit at once. Under -race, a watch reading the limit beside
// another's write is the violation. Once the memory stays back, the pool
// and every budget returns to what it opened with.
func TestWatchesMoveOneCardsPool(t *testing.T) {
	const floor, opened = 2 << 30, 4 << 30
	free := &atomic.Uint64{}
	free.Store(30 << 30)
	pool := NewPool("card", 4*opened)
	held := [4]uint64{3 << 30, 1 << 30, 2 << 30, 1 << 30}
	var gs [4]*GPU
	for i := range gs {
		g, err := New([]Slot{{Dev: swingDev{&fakeDev{total: 32 << 30}, free}, Bytes: opened, Floor: floor, Pool: pool}},
			WithDeviceTune(TuneOff), WithKeepFreeEvery(time.Millisecond))
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		d := g.devs[0]
		d.mu.Lock()
		d.used = held[i]
		d.mu.Unlock()
		gs[i] = g
	}
	for end := time.Now().Add(time.Second); time.Now().Before(end); {
		free.Store(floor - 1<<30)
		time.Sleep(3 * time.Millisecond)
		free.Store(30 << 30)
		time.Sleep(3 * time.Millisecond)
	}
	back := func() bool {
		for _, g := range gs {
			if g.Budgets()[0].Limit != opened {
				return false
			}
		}
		return pool.Limit() == 4*opened
	}
	for end := time.Now().Add(5 * time.Second); !back() && time.Now().Before(end); {
		time.Sleep(5 * time.Millisecond)
	}
	for i, g := range gs {
		s := g.Stats()
		t.Logf("tier %d: %d shrink(s), %d grow(s), budget %d", i, s.KeepFreeShrinks, s.KeepFreeGrows, g.Budgets()[0].Limit)
		if s.KeepFreeShrinks == 0 || s.KeepFreeGrows == 0 {
			t.Fatalf("tier %d's watch never moved the pool both ways (%d shrink(s), %d grow(s)): the gate proved nothing",
				i, s.KeepFreeShrinks, s.KeepFreeGrows)
		}
	}
	if !back() {
		t.Fatalf("the memory back: pool limit %d, want %d", pool.Limit(), uint64(4*opened))
	}
}

// TestTheWatchSettlesOnTheCallersClock: a watch driven by a caller's clock
// (WithKeepFreeTicks) measures the squeeze's settle on it, not on the wall: a
// squeeze no step moves is paged in place once the caller's time is
// keepSettleAfter past the read that found it, and not a tick before,
// however long or short the wall time between. A closed clock ends the
// reads and the tier still closes.
func TestTheWatchSettlesOnTheCallersClock(t *testing.T) {
	const floor, opened = 2 << 30, 4 << 30
	free := &atomic.Uint64{}
	free.Store(floor - 1<<30)
	ticks := make(chan time.Time)
	g, err := New([]Slot{{Dev: swingDev{&fakeDev{total: 16 << 30}, free}, Bytes: opened, Floor: floor}},
		WithDeviceTune(TuneOff), WithKeepFreeTicks(ticks))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	d := g.devs[0]
	d.mu.Lock()
	d.used = 3 << 30
	d.mu.Unlock()
	t0 := time.Unix(1<<30, 0)
	// A send returns once the read before it is done; each time is sent
	// twice so the first is read when the second's send returns, and the
	// second, at the same time, decides nothing new.
	at := func(d time.Duration) {
		ticks <- t0.Add(d)
		ticks <- t0.Add(d)
	}
	at(0)
	if !g.Squeezed() || g.Stats().KeepFreeShrinks == 0 {
		t.Fatalf("1 GiB under the floor and over the budget it left: squeezed %v, %d shrink(s)", g.Squeezed(), g.Stats().KeepFreeShrinks)
	}
	at(keepSettleAfter - time.Millisecond)
	if n := g.Stats().KeepFreePaged; n != 0 {
		t.Fatalf("the caller's clock %v past the squeeze: the watch paged %d time(s) before keepSettleAfter", keepSettleAfter-time.Millisecond, n)
	}
	at(keepSettleAfter)
	if n := g.Stats().KeepFreePaged; n != 1 {
		t.Fatalf("the caller's clock keepSettleAfter past the squeeze: the watch paged %d time(s), want 1", n)
	}
	close(ticks)
}
