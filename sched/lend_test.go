package sched

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// TestLendKeepsCoresForWorkBeside: while n cores are lent, a crew's region
// and its fused region run on the other cores alone, and the workers past
// them are parked; the release gives the crew its width back.
func TestLendKeepsCoresForWorkBeside(t *testing.T) {
	crews := NewCrews()
	cpus := []int{0, 1, 2, 3, 4, 5}
	p := Shared(cpus, WithCrews(crews))
	defer p.Close()
	// highest runs one region of a chunk a core, each chunk holding its
	// participant until want of them hold one or wait has passed, and returns
	// the highest participant that ran one. A participant the region admits
	// runs a chunk however late the host schedules it, so the answer does not
	// depend on whether a worker woke before the others drained the region.
	highest := func(want int, wait time.Duration) int {
		var in, hi atomic.Int64
		all := make(chan struct{})
		var once sync.Once
		open := func() { once.Do(func() { close(all) }) }
		timer := time.AfterFunc(wait, open)
		defer timer.Stop()
		p.Do(len(cpus), 1, func(w, lo, end int) {
			for h := hi.Load(); int64(w) > h && !hi.CompareAndSwap(h, int64(w)); h = hi.Load() {
			}
			if in.Add(1) == int64(want) {
				open()
			}
			<-all
		})
		return int(hi.Load())
	}
	if got := highest(len(cpus), 10*time.Second); got != len(cpus)-1 {
		t.Fatalf("participant %d was the highest to run a region of a %d-core crew with nothing lent", got, len(cpus))
	}
	release := crews.Lend(2)
	if crews.Lent() != 2 {
		t.Fatalf("Lent is %d after Lend(2)", crews.Lent())
	}
	if got := highest(len(cpus), time.Second); got >= len(cpus)-2 {
		t.Fatalf("participant %d ran a region with 2 of %d cores lent", got, len(cpus))
	}
	c := p.w()
	deadline := time.Now().Add(2 * time.Second)
	for !(c.parked[3].Load() && c.parked[4].Load()) {
		if time.Now().After(deadline) {
			t.Fatal("the workers on the lent cores did not park")
		}
		time.Sleep(time.Millisecond)
	}
	var fused atomic.Int64
	if !p.Fuse() {
		t.Fatal("a crew's only view did not fuse")
	}
	ids := make([]atomic.Bool, len(cpus))
	for range 16 {
		p.Do(4096, 1, func(w, lo, hi int) {
			ids[w].Store(true)
			fused.Add(int64(hi - lo))
			work(hi - lo)
		})
	}
	p.Unfuse()
	for w := len(cpus) - 2; w < len(cpus); w++ {
		if ids[w].Load() {
			t.Fatalf("participant %d ran a fused phase on a lent core", w)
		}
	}
	if fused.Load() != 16*4096 {
		t.Fatalf("the fused phases ran %d of %d chunks", fused.Load(), 16*4096)
	}
	release()
	release()
	if crews.Lent() != 0 {
		t.Fatalf("Lent is %d after the release, twice", crews.Lent())
	}
	if got := highest(len(cpus), 10*time.Second); got != len(cpus)-1 {
		t.Fatalf("participant %d was the highest to run a region after the release", got)
	}
}

// work spins for about n microseconds' worth of arithmetic.
func work(n int) {
	s := 0
	for i := range n * 300 {
		s += i ^ (s >> 3)
	}
	runtime.KeepAlive(s)
}

// TestFanSharesTheLentCores: with cores lent and a session decoding, a fan
// grants what the lent cores leave past the holder's goroutine, a fan inside
// it what is left of that, and each release gives its goroutines back; with
// no session decoding, or nothing lent, it grants what is asked.
func TestFanSharesTheLentCores(t *testing.T) {
	crews := NewCrews()
	if n, done := crews.Fan(8); n != 8 {
		t.Fatalf("Fan(8) granted %d with nothing lent", n)
	} else {
		done()
	}
	release := crews.Lend(3)
	defer release()
	if n, done := crews.Fan(8); n != 8 {
		t.Fatalf("Fan(8) granted %d with no session decoding", n)
	} else {
		done()
	}
	crews.Ran()
	outer, doneOuter := crews.Fan(8)
	if outer != 3 {
		t.Fatalf("Fan(8) granted %d of 3 lent cores, want 3: the holder's and 2 past it", outer)
	}
	inner, doneInner := crews.Fan(8)
	if inner != 1 {
		t.Fatalf("a fan inside a fan holding every lent core granted %d, want 1 (its caller's)", inner)
	}
	doneInner()
	doneOuter()
	if n, done := crews.Fan(2); n != 2 {
		t.Fatalf("Fan(2) granted %d once the others released", n)
	} else {
		done()
	}
	if n, done := crews.Fan(0); n != 1 {
		t.Fatalf("Fan(0) granted %d, want 1", n)
	} else {
		done()
	}
	var nilCrews *Crews
	if n, done := nilCrews.Fan(4); n != 4 {
		t.Fatalf("a nil Crews' Fan(4) granted %d", n)
	} else {
		done()
	}
}

// TestFanNeverGrantsPastTheLentCores: callers asking at once share the lent
// cores, and none of them is granted a core another holds. In the rounds
// every caller holds its grant until all of them have asked, so each round
// fills the lend whatever the host's core count; then callers ask and give
// back at once, the race a grant read and added in two steps loses.
func TestFanNeverGrantsPastTheLentCores(t *testing.T) {
	crews := NewCrews()
	release := crews.Lend(4)
	defer release()
	// A session decoding for the test's whole length, however slowly the
	// host runs it.
	crews.lend.ranAt.Store(time.Now().Add(time.Hour).UnixNano())
	const lent, callers = 4 - 1, 16
	for r := range 200 {
		var asked, done sync.WaitGroup
		var held atomic.Int64
		start, free := make(chan struct{}), make(chan struct{})
		asked.Add(callers)
		for range callers {
			done.Go(func() {
				<-start
				n, give := crews.Fan(3)
				held.Add(int64(n - 1))
				asked.Done()
				<-free
				give()
			})
		}
		close(start)
		asked.Wait()
		h := held.Load()
		close(free)
		done.Wait()
		if h != lent {
			t.Fatalf("round %d: %d callers asking at once held %d goroutines past their own, %d lent past the holder's", r, callers, h, lent)
		}
	}
	var held, most atomic.Int64
	var wg sync.WaitGroup
	start := make(chan struct{})
	for range callers {
		wg.Go(func() {
			<-start
			for range 100000 {
				n, give := crews.Fan(3)
				h := held.Add(int64(n - 1))
				for m := most.Load(); h > m && !most.CompareAndSwap(m, h); m = most.Load() {
				}
				held.Add(-int64(n - 1))
				give()
			}
		})
	}
	close(start)
	wg.Wait()
	if m := most.Load(); m > lent {
		t.Fatalf("callers asking and giving back at once held %d goroutines past their own, %d lent past the holder's", m, lent)
	}
}
