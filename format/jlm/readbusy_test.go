package jlm_test

import (
	"testing"
	"time"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestReadBusyIsTheWallReadsWereOutstanding: four expert pages read at once
// (ReadPages, the demand workers), every read held for the same stretch, and
// then one read alone. ReadBusy, the time the file had a read outstanding,
// grows by about one stretch for the four and one for the one: it is the
// union of the reads, never more than the wall the calls took. The readers'
// summed wait (Frames.ReadWait) grows by four stretches for the four, more
// than the wall: a rate over it reads a quarter of what the file delivered.
//
// VIOLATION SIGNATURE. A busy time that sums the reads grows past the wall
// of the concurrent call.
func TestReadBusyIsTheWallReadsWereOutstanding(t *testing.T) {
	fx := newCacheFixture(t, 0, 0)
	if fx.e0 < 0 || fx.c.NPages() < fx.e0+5 {
		t.Fatalf("the fixture has no five expert pages from %d (%d pages)", fx.e0, fx.c.NPages())
	}
	const hold = 60 * time.Millisecond
	fx.c.SetReadHook(func(int64) error {
		time.Sleep(hold)
		return nil
	})
	fr, err := jlm.NewFrames(fx.c)
	if err != nil {
		t.Fatal(err)
	}
	defer fr.Close()

	b0, w0, t0 := fx.c.ReadBusy(), fr.ReadWait(), time.Now()
	if err := fr.ReadPages([]int{fx.e0, fx.e0 + 1, fx.e0 + 2, fx.e0 + 3}); err != nil {
		t.Fatal(err)
	}
	wall := time.Since(t0)
	busy, wait := fx.c.ReadBusy()-b0, fr.ReadWait()-w0
	t.Logf("four pages at once: wall %v, busy %v, summed wait %v", wall, busy, wait)
	if busy > wall {
		t.Fatalf("the file was busy %v over a %v call: the busy time sums the reads", busy, wall)
	}
	if busy < hold {
		t.Fatalf("the file was busy %v for reads each held %v", busy, hold)
	}
	if wait <= wall {
		t.Fatalf("the readers' summed wait %v is within the %v wall: the four reads did not overlap, so the gate saw nothing", wait, wall)
	}

	b0, t0 = fx.c.ReadBusy(), time.Now()
	if err := fr.EnsurePage(fx.e0 + 4); err != nil {
		t.Fatal(err)
	}
	wall = time.Since(t0)
	if busy = fx.c.ReadBusy() - b0; busy < hold || busy > wall {
		t.Fatalf("one page read alone: busy %v, wall %v, each read held %v", busy, wall, hold)
	}
}
