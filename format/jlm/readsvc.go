package jlm

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
)

// The speculative half of the pager's reads.
//
// A demanded read (EnsureRanges, EnsurePage) runs on its caller at once and
// never queues, so it cannot wait behind a guess. A speculative read is a
// guess about the next block's experts: Speculate queues the pages, a fixed
// set of workers reads them through the same claim, pin and busy bookkeeping,
// and the properties a prefetch needs fall out of that bookkeeping rather
// than out of a second cache:
//
//   - a page being read is joined, never read twice: planRunsBusy marks the
//     chunks it will read, and a demanded caller that wants the same chunks
//     waits for those alone and reads the rest itself;
//   - a demanded page that is still queued is promoted by the caller reading
//     it: the queued record then finds the page filled and does nothing;
//   - a frame being read is pinned for the read, so an eviction cannot hand
//     it to another page, and a guess nobody started is dropped (Speculate
//     replaces the queue, Abandon empties it).
//
// Speculative occupancy is bounded twice: by the queue (the pages waiting)
// and by specHeld, the frames holding a guess nobody has demanded yet, which
// a speculative claim refuses to grow past SetSpeculation's cap. A wrong
// guess stays charged until it is demanded or evicted, so the ceiling is a
// cap on how much of the budget guesses can occupy, not an exact account of
// the useful ones.

const (
	// specRing is how many pages can wait for a worker.
	specRing = 64
	// specWorkers is how many speculative reads run at once. Demanded reads
	// are not counted: they do not use these.
	specWorkers = 4
	// defaultSpecPages is the speculative occupancy cap, in pages, until
	// SetSpeculation says otherwise.
	defaultSpecPages = 32
)

const errSpecFull constError = "jlm: speculative occupancy is full"

// specSvc is the queue and its workers. mu is taken before f.mu, never
// after.
type specSvc struct {
	mu      sync.Mutex
	cond    sync.Cond
	ring    []int
	by      []*Frames // the view each guess of ring is for
	head, n int
	started bool
	closed  bool
	wg      sync.WaitGroup
	// skipped and failed count guesses refused for occupancy and guesses
	// whose read failed; neither fails anything.
	skipped, failed atomic.Int64
}

// SetSpeculation sets the most frames speculative reads may hold at once
// (pages nobody has demanded yet). 0 restores the default.
func (f *Frames) SetSpeculation(pages int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.specCap = pages
}

// SpeculationStats is how many guesses were refused for occupancy and how
// many failed to read. A failed guess is not a failed token.
func (f *Frames) SpeculationStats() (skipped, failed int64) {
	return f.spec.skipped.Load(), f.spec.failed.Load()
}

func (f *Frames) specLimit() int {
	if f.specCap > 0 {
		return f.specCap
	}
	return defaultSpecPages
}

// markSpec charges page b to the speculative occupancy. Callers hold f.mu.
func (f *Frames) markSpec(b int) {
	if f.specOn == nil {
		f.specOn = make([]bool, len(f.pages))
	}
	if !f.specOn[b] {
		f.specOn[b] = true
		f.specHeld++
	}
}

// unspec takes page b's charge off: it was demanded, or it left. Callers
// hold f.mu.
func (f *Frames) unspec(b int) {
	if f.specOn != nil && f.specOn[b] {
		f.specOn[b] = false
		f.specHeld--
	}
}

// Speculate replaces the queue of guesses with expert pages sel of bank
// entry e: guesses not yet started are dropped, and the pages that are not
// already resident and filled are queued for the workers. It never blocks and
// allocates nothing once the service has started. A nil sel is Abandon.
func (f *Frames) Speculate(e *Entry, sel []uint32) {
	q := &f.spec
	q.mu.Lock()
	defer q.mu.Unlock()
	q.n = 0
	if q.closed {
		return
	}
	if q.ring == nil {
		q.ring, q.by = make([]int, specRing), make([]*Frames, specRing)
		q.cond.L = &q.mu
	}
	for _, x := range sel {
		p := f.file.ExpertPage(e, int(x))
		if p < 0 || q.n == len(q.ring) || f.pageWarm(p) || q.queued(p) {
			continue
		}
		q.ring[(q.head+q.n)%len(q.ring)] = p
		q.by[(q.head+q.n)%len(q.ring)] = f
		q.n++
	}
	if q.n == 0 {
		return
	}
	if !q.started {
		q.started = true
		for range specWorkers {
			q.wg.Add(1)
			go f.specWorker()
		}
	}
	q.cond.Broadcast()
}

// Abandon drops every guess no worker has started. A read in progress
// finishes: its frame is pinned and may be joined by a demanded read.
func (f *Frames) Abandon() {
	q := &f.spec
	q.mu.Lock()
	q.n = 0
	q.mu.Unlock()
}

// queued reports whether page p is waiting. Callers hold q.mu.
func (q *specSvc) queued(p int) bool {
	for i := range q.n {
		if q.ring[(q.head+i)%len(q.ring)] == p {
			return true
		}
	}
	return false
}

// pageWarm reports whether page p is resident with every chunk filled.
func (f *Frames) pageWarm(p int) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.warmLocked(p)
}

func (f *Frames) warmLocked(p int) bool {
	if f.pages[p] == nil || f.filled == nil || f.filled[p] == nil {
		return false
	}
	for _, ok := range f.filled[p] {
		if !ok {
			return false
		}
	}
	return true
}

// demandWarm is pageWarm for a demanded page: a warm hit is a use, so it
// ticks the LRU order claim would have, and takes the page off the
// speculative charge.
func (f *Frames) demandWarm(p int) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.warmLocked(p) {
		return false
	}
	f.tick++
	if f.used != nil {
		f.used[p] = f.tick
	}
	f.unspec(p)
	return true
}

func (f *Frames) specWorker() {
	q := &f.spec
	defer q.wg.Done()
	rs := make([]Range, 1)
	q.mu.Lock()
	defer q.mu.Unlock()
	for {
		for q.n == 0 && !q.closed {
			q.cond.Wait()
		}
		if q.closed {
			return
		}
		p, v := q.ring[q.head], q.by[q.head]
		q.by[q.head] = nil
		q.head = (q.head + 1) % len(q.ring)
		q.n--
		q.mu.Unlock()
		off, size := f.file.pageAt(p)
		rs[0] = Range{Off: off, N: size}
		switch err := v.ensureRanges(p, rs, claimSpec); {
		case err == nil:
		case errors.Is(err, errSpecFull):
			q.skipped.Add(1)
		default:
			q.failed.Add(1)
		}
		q.mu.Lock()
	}
}

// stopSpec ends the workers and waits for the reads in flight, so Close never
// unmaps a frame a worker is filling.
func (f *Frames) stopSpec() {
	q := &f.spec
	q.mu.Lock()
	q.closed = true
	q.n = 0
	if q.ring != nil {
		q.cond.Broadcast()
	}
	q.mu.Unlock()
	q.wg.Wait()
}

// EnsureExperts makes expert pages sel of bank entry e readable: the demanded
// read of a routed selection. The pages that are not warm are read together,
// one on the caller and the others beside it, so the queue depth is the
// selection's; a page a speculative read is already reading is joined by
// EnsurePage, so the caller waits for that page alone. Nothing here queues
// behind a speculative read, and a selection that is all warm allocates
// nothing and starts nothing.
func (f *Frames) EnsureExperts(e *Entry, sel []uint32) error {
	cold := false
	for _, x := range sel {
		p := f.file.ExpertPage(e, int(x))
		if p < 0 {
			return fmt.Errorf("jlm: expert %d has no expert page", x)
		}
		if !f.demandWarm(p) {
			cold = true
		}
	}
	if !cold {
		return nil
	}
	// A page the source holds is a copy, not a read: copied in turn, here,
	// with nothing to overlap and nothing allocated. The file's pages are
	// read concurrently.
	src := f.source.Load()
	reads := false
	for _, x := range sel {
		p := f.file.ExpertPage(e, int(x))
		switch {
		case f.demandWarm(p):
		case src != nil && src.Filled(p):
			if err := f.EnsurePage(p); err != nil {
				return err
			}
		default:
			reads = true
		}
	}
	if !reads {
		return nil
	}
	return f.readExperts(e, sel)
}

// readExperts reads the pages of sel's experts not in memory, one on the
// caller and the rest beside it (ReadPages).
func (f *Frames) readExperts(e *Entry, sel []uint32) error {
	var buf [32]int
	ps := buf[:0]
	for _, x := range sel {
		if p := f.file.ExpertPage(e, int(x)); !f.demandWarm(p) {
			ps = append(ps, p)
		}
	}
	return f.ReadPages(ps)
}

// demandWorkers is how many demanded pages are read beside the caller's
// own, and demandRing how many can wait for one.
const (
	demandWorkers = 8
	demandRing    = 64
)

// demandSvc reads a demanded selection's pages beside the caller: a fixed
// set of workers and a ring of reads, so a cold selection starts no
// goroutine and allocates nothing once the service has started. mu is taken
// before f.mu, never after.
type demandSvc struct {
	mu      sync.Mutex
	cond    sync.Cond
	ring    []demandRead
	head, n int
	started bool
	closed  bool
	wg      sync.WaitGroup
	free    []*demandBatch
}

type demandRead struct {
	v *Frames
	p int
	b *demandBatch
}

// demandBatch is one ReadPages call's reads: its caller waits for them and
// takes the first error.
type demandBatch struct {
	wg    sync.WaitGroup
	mu    sync.Mutex
	first error
}

func (b *demandBatch) note(err error) {
	if err == nil {
		return
	}
	b.mu.Lock()
	if b.first == nil {
		b.first = err
	}
	b.mu.Unlock()
}

// ReadPages reads pages ps whole, one on the caller and the others on the
// demand workers at once, and returns the first error. A page another read
// is filling is joined, never read twice (EnsurePage).
func (f *Frames) ReadPages(ps []int) error {
	switch len(ps) {
	case 0:
		return nil
	case 1:
		return f.EnsurePage(ps[0])
	}
	q := &f.demand
	q.mu.Lock()
	if q.closed {
		q.mu.Unlock()
		for _, p := range ps {
			if err := f.EnsurePage(p); err != nil {
				return err
			}
		}
		return nil
	}
	if q.ring == nil {
		q.ring = make([]demandRead, demandRing)
		q.cond.L = &q.mu
	}
	if !q.started {
		q.started = true
		for range demandWorkers {
			q.wg.Add(1)
			go f.demandWorker()
		}
	}
	var b *demandBatch
	if n := len(q.free); n > 0 {
		b, q.free = q.free[n-1], q.free[:n-1]
	} else {
		b = &demandBatch{}
	}
	// What the ring has no room for is read on the caller after its own.
	rest := ps[1:]
	for len(rest) > 0 && q.n < len(q.ring) {
		b.wg.Add(1)
		q.ring[(q.head+q.n)%len(q.ring)] = demandRead{v: f, p: rest[0], b: b}
		q.n++
		rest = rest[1:]
	}
	q.cond.Broadcast()
	q.mu.Unlock()
	b.note(f.EnsurePage(ps[0]))
	for _, p := range rest {
		b.note(f.EnsurePage(p))
	}
	b.wg.Wait()
	err := b.first
	b.first = nil
	q.mu.Lock()
	q.free = append(q.free, b)
	q.mu.Unlock()
	return err
}

func (f *Frames) demandWorker() {
	q := &f.demand
	defer q.wg.Done()
	q.mu.Lock()
	defer q.mu.Unlock()
	for {
		for q.n == 0 && !q.closed {
			q.cond.Wait()
		}
		// A closed service still reads what is queued: a caller waits for it.
		if q.n == 0 {
			return
		}
		r := q.ring[q.head]
		q.ring[q.head] = demandRead{}
		q.head = (q.head + 1) % len(q.ring)
		q.n--
		q.mu.Unlock()
		r.b.note(r.v.EnsurePage(r.p))
		r.b.wg.Done()
		q.mu.Lock()
	}
}

// stopDemand ends the demand workers once the reads queued have run.
func (f *Frames) stopDemand() {
	q := &f.demand
	q.mu.Lock()
	q.closed = true
	if q.ring != nil {
		q.cond.Broadcast()
	}
	q.mu.Unlock()
	q.wg.Wait()
}
