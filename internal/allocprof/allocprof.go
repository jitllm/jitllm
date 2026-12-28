// Package allocprof splits the heap allocations a window of code makes by who
// made them, for the gates that hold a warm path to zero (AGENTS.md RULE 2f).
//
// The split is the point. A process allocates in its runtime's per-P caches at
// random -- a sync.Pool (goffi's call frames, under every device call), the
// sudogs a parking pool worker takes, a P's timer heap -- each refilled or
// grown the first time a P needs it after a collection, and the runtime
// starts an OS thread where a woken P finds none parked. A gate that counted
// those failed one run in a few for the runtime's reasons. The caller's own
// allocations are exact either way.
package allocprof

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
)

// Window is what Count found.
type Window struct {
	// Engine is every allocation not below a cache of the runtime's or of
	// goffi's, and Where the stacks that made them.
	Engine int64
	Where  string
	// Caches is the allocations below a per-P cache of the runtime's -- a
	// sync.Pool, the sudog cache, a P's timer heap: refills after a
	// collection, or a P's first use of one, which a window that allocates
	// nothing never triggers again -- and the runtime starting an OS thread
	// (runtime.allocm: an M, its g0 and profiling stacks), which a woken P
	// does when no idle thread is parked. That last read seven allocations
	// over a host decode and failed its gate on stacks with no engine frame
	// in them. Count collects before the window, so some are always here.
	Caches int64
	// Unattributed is what MemStats counted beyond the profile. Above zero
	// it is tiny allocations: under 16 bytes and pointer-free, they share a
	// block, and only the first in each block is profiled -- the caller's
	// allocations, since no runtime cache allocates that small. Below zero is
	// the profile seeing other goroutines in the moment between its snapshot
	// and the window's first count, which is harmless: those stacks are
	// classified with the rest.
	Unattributed int64
}

// Count runs f and splits the heap allocations it made by who made them, from
// an allocation profile at rate 1 taken around it.
func Count(f func()) Window {
	was := runtime.MemProfileRate
	runtime.MemProfileRate = 1
	defer func() { runtime.MemProfileRate = was }()
	resample()
	before := memRecords()
	var a, b runtime.MemStats
	runtime.ReadMemStats(&a)
	f()
	runtime.ReadMemStats(&b)
	after := memRecords()

	var w Window
	seen := int64(0)
	for k, n := range after {
		n -= before[k]
		if n <= 0 {
			continue
		}
		frames := runtime.CallersFrames(k[:])
		cache, ours := false, false
		var top []string
		for {
			fr, more := frames.Next()
			switch {
			case strings.HasPrefix(fr.Function, "sync.(*Pool)."),
				strings.HasPrefix(fr.Function, "sync.(*poolChain)."),
				fr.Function == "runtime.acquireSudog",
				fr.Function == "runtime.(*timers).addHeap",
				fr.Function == "runtime.allocm",
				// A type assertion's per-site cache, which the runtime
				// grows on about one in a thousand of the site's misses, at
				// random: a window cannot count it the same way twice.
				fr.Function == "runtime.buildTypeAssertCache":
				cache = true
			case strings.HasSuffix(fr.Function, ".memRecords"):
				ours = true
			}
			if len(top) < 12 {
				top = append(top, fr.Function)
			}
			if !more {
				break
			}
		}
		if ours {
			continue
		}
		seen += n
		if cache {
			w.Caches += n
			continue
		}
		w.Engine += n
		w.Where += fmt.Sprintf("  %d at %s\n", n, strings.Join(top, " <- "))
	}
	w.Unattributed = int64(b.Mallocs-a.Mallocs) - seen
	return w
}

// resample makes every P take up a new MemProfileRate. Each P samples its
// next allocation after a byte count drawn at the old rate -- half a megabyte
// on average at the default -- so until a P has allocated past it, its
// allocations go unprofiled, and the window would read as unattributed. More
// goroutines than Ps, each allocating megabytes at once, take every P past
// its count.
func resample() {
	var wg sync.WaitGroup
	for range 8 * runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			for range 8 {
				runtime.KeepAlive(make([]byte, 1<<20))
				runtime.Gosched()
			}
		})
	}
	wg.Wait()
}

// memRecords is the allocation profile by stack, complete up to the call: the
// profile can be two collections behind, so it collects three times first.
func memRecords() map[[32]uintptr]int64 {
	for range 3 {
		runtime.GC()
	}
	var rs []runtime.MemProfileRecord
	n, _ := runtime.MemProfile(nil, true)
	for {
		rs = make([]runtime.MemProfileRecord, n+64)
		var ok bool
		if n, ok = runtime.MemProfile(rs, true); ok {
			break
		}
	}
	m := make(map[[32]uintptr]int64, n)
	for _, r := range rs[:n] {
		m[r.Stack0] += r.AllocObjects
	}
	return m
}
