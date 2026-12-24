package jlm

import (
	"sync"
	"testing"
	"time"
)

// TestAShrinkDuringAPreloadIsHonoured: the preload's pages are in flight --
// claimed, pinned, not yet read -- when the budget drops to two pages.
// SetBudget cannot take a pinned frame, so it waits for those reads, evicts
// down to the budget and only then returns: a caller reading residency after
// the shrink never sees a preloaded page past it, and the preload reads
// nothing more.
func TestAShrinkDuringAPreloadIsHonoured(t *testing.T) {
	const page, n, depth = 4096, 2 * ioWorkers, 4
	f := newFake(n, page, 0, Align)
	f.SetBudget(n * page)
	inFlight := max(depth, f.file.queueDepth())
	var (
		mu      sync.Mutex
		read    []int
		arrived = make(chan struct{}, inFlight)
		release = make(chan struct{})
	)
	f.preloadRead = func(i int) error {
		f.mu.Lock()
		f.fakeIn(i, byte(i+1))
		f.hold(i)
		f.mu.Unlock()
		mu.Lock()
		read = append(read, i)
		mu.Unlock()
		arrived <- struct{}{}
		<-release
		f.mu.Lock()
		f.drop(i)
		f.mu.Unlock()
		return nil
	}
	done := make(chan error)
	go func() { done <- f.Preload(depth, nil) }()
	for range inFlight {
		<-arrived
	}
	shrunk := make(chan struct{})
	go func() {
		f.SetBudget(2 * page)
		close(shrunk)
	}()
	// The shrink waits for the reads in flight: the gate holds them.
	select {
	case <-shrunk:
		t.Fatalf("SetBudget returned with %d pinned pages resident past its budget", inFlight)
	case <-time.After(100 * time.Millisecond):
	}
	if r := f.ResidentBytes(); r <= 2*page {
		t.Fatalf("with %d pages pinned %d bytes are resident: the gate holds nothing in flight", inFlight, r)
	}
	close(release)
	<-shrunk
	// What a caller reads the moment SetBudget returns.
	if r := f.ResidentBytes(); r > 2*page {
		t.Fatalf("SetBudget returned with %d bytes resident, over its %d-byte budget", r, 2*page)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if len(read) != inFlight {
		t.Fatalf("the preload read %d pages; after the shrink it must stop at the %d in flight", len(read), inFlight)
	}
}

// TestAPreloadKeepsTheReadersQueueFull: a page below the read split is one
// request, so a preload asked for four such pages in flight is raised to the
// pages that hold the reader's ioWorkers requests outstanding
// (File.queueDepth). Each read waits until that many are in flight, or a
// while, so the peak is the depth the preload offered.
func TestAPreloadKeepsTheReadersQueueFull(t *testing.T) {
	const page, n = 4096, 2 * ioWorkers
	f := newFake(n, page, 0, Align)
	f.SetBudget(n * page)
	var (
		mu       sync.Mutex
		in, peak int
		closed   bool
		full     = make(chan struct{})
	)
	f.preloadRead = func(i int) error {
		mu.Lock()
		in++
		peak = max(peak, in)
		if in == ioWorkers && !closed {
			closed = true
			close(full)
		}
		mu.Unlock()
		select {
		case <-full:
		case <-time.After(200 * time.Millisecond):
		}
		f.mu.Lock()
		f.fakeIn(i, byte(i+1))
		f.mu.Unlock()
		mu.Lock()
		in--
		mu.Unlock()
		return nil
	}
	if err := f.Preload(4, nil); err != nil {
		t.Fatal(err)
	}
	if peak < ioWorkers {
		t.Fatalf("a preload of %d-byte pages asked for 4 in flight had %d at most; the reader serves %d", page, peak, ioWorkers)
	}
	if r := f.ResidentBytes(); r != n*page {
		t.Fatalf("%d bytes resident after the preload, want %d", r, n*page)
	}
}
