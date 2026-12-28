package jlm

import (
	"sync"
	"sync/atomic"
	"time"
)

// Preload reads every page into memory in the background of whatever the
// caller does next, depth pages at a time, and returns once all are in or stop
// is closed.
//
// A cold model otherwise reads its pages where the first token faults them in:
// one block at a time, each read only when the forward pass reaches it, with
// the generated code compiled and run in between. That leaves the drive idle
// while a kernel is emitted and the cores idle while a page lands. Preload
// keeps depth pages in flight (each already split ReadThreads ways by readAt,
// so the queue holds up to depth*ReadThreads requests) in block order, so the
// first token finds its early blocks resident and the JIT runs beside the
// reads rather than between them.
//
// depth is a floor: it is raised to the pages that hold the reader's queue
// full (File.queueDepth). Four of a mixture's 1.9 MiB expert pages are
// four requests in flight, and read a cold 80B at half the rate its drive
// serves sixteen.
//
// Preload only runs when the budget holds every page: below that the forward
// pass's own order decides residency (MRU over a cyclic scan, see EnsurePage),
// and reading ahead would evict pages the pass is about to use. It is a
// returned no-op there, not an error. It reads exactly what EnsurePage reads,
// through the same claim, pin and fill bookkeeping, so a page the forward pass
// reaches first is not read twice and the answer cannot depend on which got
// there first.
func (f *Frames) Preload(depth int, stop <-chan struct{}) error {
	if f == nil || depth < 1 || f.CanEvict() {
		return nil
	}
	f.preloadStart()
	defer f.preloadEnd()
	n := f.file.NPages()
	depth = max(depth, f.file.queueDepth())
	var (
		next  atomic.Int64
		wg    sync.WaitGroup
		errMu sync.Mutex
		first error
	)
	for w := 0; w < min(depth, n); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				i := int(next.Add(1) - 1)
				if i >= n {
					return
				}
				// The budget can narrow after Open (a device on the host's
				// memory comes off it); a preload that keeps going then
				// evicts what it just read.
				if f.CanEvict() {
					return
				}
				f.pageStart()
				read := f.EnsurePage
				if f.preloadRead != nil {
					read = f.preloadRead
				}
				err := read(i)
				f.inPages.Add(-1)
				// The budget may have narrowed while the page was in flight:
				// a pinned frame is no victim, so the shrink could not take
				// it, and it would stay resident beyond the budget. It goes
				// now, and the CanEvict check above ends the preload.
				f.fitBudget()
				if err != nil {
					errMu.Lock()
					if first == nil {
						first = err
					}
					errMu.Unlock()
					return
				}
			}
		}()
	}
	wg.Wait()
	return first
}

// settlePreload is SetBudget's half for a budget that no longer holds the
// model: a running preload stops at its next page (its CanEvict check), and
// the pages it has in flight are pinned, which the shrink could not take. So
// the shrink waits for those reads and then evicts down to the budget, and a
// caller reading residency after SetBudget sees the budget it set. The wait
// is at most the preload's depth of page reads. Called without f.mu.
func (f *Frames) settlePreload() {
	if !f.CanEvict() {
		return
	}
	f.preMu.Lock()
	for f.preN > 0 {
		f.preCond.Wait()
	}
	f.preMu.Unlock()
	f.fitBudget()
}

// preloadStart and preloadEnd count running Preloads for settlePreload.
func (f *Frames) preloadStart() {
	f.preMu.Lock()
	if f.preCond.L == nil {
		f.preCond.L = &f.preMu
	}
	f.preN++
	f.preMu.Unlock()
}

func (f *Frames) preloadEnd() {
	f.preMu.Lock()
	f.preN--
	f.preCond.Broadcast()
	f.preMu.Unlock()
}

// fitBudget evicts until what is resident is inside the budget: what SetBudget
// does, for frames that were pinned when it ran.
func (f *Frames) fitBudget() {
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.inside > 0 {
		f.refit = f.refit || (f.budget > 0 && f.held > f.budget)
		return
	}
	for f.budget > 0 && f.held > f.budget {
		if !f.evictOne() {
			return
		}
	}
}

// queueDepth is the pages a preload keeps in flight to hold the reader's
// queue full: queuePages of the smallest page.
func (f *File) queueDepth() int {
	small := uint64(0)
	for p := range f.NPages() {
		if _, n := f.pageAt(p); n > 0 && (small == 0 || n < small) {
			small = n
		}
	}
	if small == 0 {
		return 1
	}
	return queuePages(small)
}

// ReadConcurrency is the most read requests that were ever outstanding at
// once on this File, and ReadBytes the bytes every request asked for: the
// queue depth a load reached and what it moved, deterministic beside a
// stopwatch that is not.
func (f *File) ReadConcurrency() int64 { return f.peakIO.Load() }
func (f *File) ReadBytes() int64       { return f.readBytes.Load() }

// ReadBusy is the wall time the file has had at least one read request
// outstanding: the union of the requests' spans, never their sum. Bytes
// read over it is the rate the storage delivered while it was being read;
// a sum of each reader's wait counts the same second once a reader, and on
// a pager with several readers in flight reads a fraction of the device's
// rate.
func (f *File) ReadBusy() time.Duration {
	f.busyMu.Lock()
	defer f.busyMu.Unlock()
	d := f.busyNs
	if f.inIO > 0 {
		d += time.Since(f.busySince)
	}
	return d
}

// ioStart and ioEnd bracket one ReadAt for ReadConcurrency and ReadBusy.
func (f *File) ioStart(n int) {
	f.readBytes.Add(int64(n))
	f.busyMu.Lock()
	f.inIO++
	if f.inIO == 1 {
		f.busySince = time.Now()
	}
	c := f.inIO
	f.busyMu.Unlock()
	for {
		p := f.peakIO.Load()
		if c <= p || f.peakIO.CompareAndSwap(p, c) {
			return
		}
	}
}

func (f *File) ioEnd() {
	f.busyMu.Lock()
	f.inIO--
	if f.inIO == 0 {
		f.busyNs += time.Since(f.busySince)
	}
	f.busyMu.Unlock()
}

// StartPreload runs Preload behind the caller, depth pages in flight.
// WaitPreload returns its error once it has finished; Close stops it and
// waits for it first, so no read lands in a frame Close has given back.
// Frames the page cache makes its own view (PageCache.Frames) keep only
// what its size admits, so their preload runs on the first view made of
// them (View), an instance's, and that view's Release stops it.
func (f *Frames) StartPreload(depth int) {
	f.mu.Lock()
	if f.forCache && f.views[0] == f {
		f.preAsk = depth
		f.mu.Unlock()
		return
	}
	f.preView = f
	f.mu.Unlock()
	f.preStop, f.preDone = make(chan struct{}), make(chan struct{})
	go func() {
		defer close(f.preDone)
		f.preErr = f.Preload(depth, f.preStop)
	}()
}

// WaitPreload blocks until StartPreload's read has finished and returns its
// error; nil at once when there was none. A failed preload is not fatal: the
// page it could not read is read again, and its error returned, when a token
// faults it in.
func (f *Frames) WaitPreload() error {
	if f.preDone == nil {
		return nil
	}
	<-f.preDone
	return f.preErr
}

func (f *Frames) stopPreload() {
	if f.preStop == nil {
		return
	}
	select {
	case <-f.preStop:
	default:
		close(f.preStop)
	}
	<-f.preDone
}

// PreloadDepth is the most pages Preload ever had in flight at once: the
// page-level queue depth, where ReadConcurrency counts requests (one page-in
// alone issues up to ReadThreads of those).
func (f *Frames) PreloadDepth() int64 { return f.peakPages.Load() }

func (f *Frames) pageStart() {
	c := f.inPages.Add(1)
	for {
		p := f.peakPages.Load()
		if c <= p || f.peakPages.CompareAndSwap(p, c) {
			return
		}
	}
}
