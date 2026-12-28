package gpu

import (
	"fmt"
	"runtime"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/internal/offheap"
)

// A streamed block run on the card whose selection misses the page space no
// longer sends the step back to the host. After its router, the block's
// page gate (composer.PageGate) reads its selection's words of the block's
// table; an expert the space does not hold is composer.PageMiss there. The
// gate writes the selection to the block's slot of the bell -- host memory
// the card maps -- and, on a miss, raises the slot's flag and holds the
// block's experts until the host has filled the pages and moved the block's
// gate word. The host's side is a goroutine of the device's, locked to its
// thread, polling the bell with plain loads while the token runs: it takes
// the victims the space's policy gives (streamBank.fill, expSpace.victim),
// and on a lane (backend.Lane) queues the pages, every table the move
// changed and the gate word, in that order, so the card passes the gate
// only with all of it landed. The token stays one submission and the read
// of its output; the selections of every block are in the bell once it is
// through.
//
// A page this token's block still reads is never a victim: the stream runs
// blocks in order, so the blocks before the waiting one are through, the
// ones after it have not read their tables yet -- a page taken from one of
// them is PageMiss in its table before its gate reads it -- and the waiting
// block's own selection is the call's, which the victim policy passes over.
//
// A backend with no lane, no mapped host memory or no lowering of the gate
// (SPIR-V and MSL have no wait on a word the host's copies move yet) keeps
// the selection read back once the token is through, and its misses run the
// step again from the block that missed (cardResume): door is nil and
// doorWhy says why.

// gateBound is how long a gate waits for the host before it faults: past
// any page read the host makes.
const gateBound = 20 * time.Second

// doorbell is the device's bell, its gate words, the staging the lane's
// copies leave from, the gates' kernels and the goroutine answering them.
type doorbell struct {
	lane backend.Lane
	// host is the bell's slots (bellN bytes a block), then each block's
	// gate word and table staged for the lane: page-locked, since the lane's
	// copies read them once it reaches them. buf is its import.
	host        []byte
	buf         backend.Buf
	bellV       []backend.Buf
	bellN, tabN int
	stageAt     int
	gate        backend.Buf
	gateV       []backend.Buf
	// moved is the value each block's gate word holds.
	moved []uint32
	kerns map[[2]int]backend.Kernel
	// The goroutine: start hands it a token's watch (the streamed blocks of
	// the segments on the card), stop ends the token, ack answers it with
	// the token's error. done marks the blocks whose call the space has
	// counted (filled, or settled as a hit before a later block's fill);
	// rings counts the fills.
	// them.
	watch []int
	start chan struct{}
	ack   chan error
	quit  chan struct{}
	// tabGate says the card's tables were written for a token that gates
	// (tablesFor).
	tabGate bool
	stop    atomic.Bool
	sess    laneSession
	done    []bool
	rings   int
	armed   bool
}

// gateOn says the next decode step's streamed blocks on the card pass their
// page gates (Config.NoCardGate the other arm): where the device has them.
// Where the host could run a miss (a session that splits) the rates price one
// uploaded no dearer than run there, since a gate's miss is always uploaded;
// where it could not, the gate competes with the mid-block read, the other way
// to bring the page (gateBeatsRead). It only asks: missUploads counts the
// steps it is called for and sends some to be measured again, and a question
// must not move that schedule. WithMissAlternate's probe takes the steps by
// turns itself, so it runs ungated.
func (g *devTier) gateOn() bool {
	if g.door == nil || g.NoCardGate {
		return false
	}
	if g.split == nil {
		return g.gateBeatsRead()
	}
	if g.kb.missAlternate {
		return false
	}
	cheaper, _, _ := g.missCheaper(1, 1)
	return cheaper
}

// gateBeatsRead says the card waits no longer a byte for its gates' fills than
// for the mid-block reads' uploads. Each path is tried until it has a
// measure, the gates first.
func (g *devTier) gateBeatsRead() bool {
	s := g.Stats
	switch {
	case s.GateSecs <= 0 || s.GateBytes <= 0:
		return true
	case s.MissUpSecs <= 0 || s.MissUpBytes <= 0:
		return false
	}
	return s.GateBytes/s.GateSecs >= s.MissUpBytes/s.MissUpSecs
}

// makeDoor readies the bell, the gate words, the staging, the lane and the
// gates' kernels for n blocks, the widest selection selN bytes and the
// widest table tabN, or says why the device cannot have them. Callers hold
// g.mu, inside a scratch window, at placement.
func (g *devTier) makeDoor(n, selN, tabN int) string {
	ln, ok := g.dev.(backend.Laner)
	hi, iok := g.dev.(backend.HostImport)
	switch {
	case !ok:
		return "the backend has no lane to fill a miss beside the token"
	case !iok || hi.ImportAlign() <= 0:
		return "the device maps no host memory for the bell"
	case g.kb.pageFault != PageFaultNone:
		return "a page fault is injected"
	}
	d := &doorbell{bellN: cardRound(4 * (selN/4 + 2)), tabN: tabN, kerns: map[[2]int]backend.Kernel{}, moved: make([]uint32, n),
		done: make([]bool, n), start: make(chan struct{}), ack: make(chan error)}
	d.stageAt = n * d.bellN
	a := hi.ImportAlign()
	size := (d.stageAt + n*(4+tabN) + a - 1) / a * a
	var err error
	fail := func(what string) string {
		d.free()
		return what + ": " + err.Error()
	}
	if d.host, _, err = offheap.MapOffHeap(size); err != nil {
		return fail("the bell's host memory")
	}
	if d.buf, err = hi.Import(unsafe.Pointer(&d.host[0]), size); err != nil {
		return fail("the bell's mapping")
	}
	if d.gate, err = g.alloc(n * spaceAlign); err != nil {
		return fail("the gate words")
	}
	d.bellV, d.gateV = make([]backend.Buf, n), make([]backend.Buf, n)
	for li := range n {
		if d.bellV[li], err = backend.View(d.buf, li*d.bellN, d.bellN); err != nil {
			return fail("the bell's slots")
		}
		if d.gateV[li], err = backend.View(d.gate, li*spaceAlign, 4); err != nil {
			return fail("the gate words")
		}
	}
	zero := make([]byte, n*spaceAlign)
	if err = d.gate.Write(zero); err != nil {
		return fail("the gate words")
	}
	if d.lane, err = ln.NewLane(); err != nil {
		return fail("the lane")
	}
	d.sess.lane = d.lane
	g.door = d
	for _, l := range g.layers {
		if l != nil && l.stream != nil {
			if why := g.gateFor(l.stream); why != "" {
				return why
			}
		}
	}
	d.quit = make(chan struct{})
	go g.answer(d, d.start, d.quit)
	if err = <-d.ack; err != nil {
		g.door = nil
		return fail("the lane's thread")
	}
	return ""
}

// gateFor forms and compiles the page gate st's selection passes, once a
// shape, at placement; where it does not build the device has no gates,
// and gateFor says why. Callers hold g.mu.
func (g *devTier) gateFor(st *streamBank) string {
	d := g.door
	if d == nil {
		return g.doorWhy
	}
	key := [2]int{len(st.sel), st.nExpert}
	if d.kerns[key] != nil {
		return ""
	}
	kern, err := composer.PageGate(g.composerDevice(1), key[0], key[1], gateBound)
	if err == nil {
		d.kerns[key], err = g.dev.Compile(kern)
	}
	if err != nil {
		d.free()
		g.door = nil
		g.doorWhy = "the page gate does not build here: " + err.Error()
		return g.doorWhy
	}
	return ""
}

// free gives back what makeDoor made; the goroutine ends once start closes.
func (d *doorbell) free() {
	if d.start != nil {
		close(d.start)
		d.start = nil
	}
	if d.quit != nil {
		<-d.quit
	}
	if d.lane != nil {
		d.lane.Close()
	}
	for _, vs := range [2][]backend.Buf{d.bellV, d.gateV} {
		for _, v := range vs {
			if v != nil {
				v.Free()
			}
		}
	}
	for _, b := range [2]backend.Buf{d.buf, d.gate} {
		if b != nil {
			b.Free()
		}
	}
	if d.host != nil {
		offheap.UnmapOffHeap(d.host)
	}
	for _, k := range d.kerns {
		k.Close()
	}
	*d = doorbell{}
}

// word is word i of the bell's host memory.
func (d *doorbell) word(i int) *uint32 { return (*uint32)(unsafe.Pointer(&d.host[4*i])) }

// slot is block li's bell slot's word j.
func (d *doorbell) slot(li, j int) *uint32 { return d.word(li*d.bellN/4 + j) }

// answer is the device's side of its gates: per token, it polls the watched
// blocks' flags and fills each that rings until the token stops it.
//
// The thread is never unlocked: the lane made the device's context current
// on it, and a thread left with a context the device later destroys is not
// handed to another goroutine -- it ends with this one.
func (g *devTier) answer(d *doorbell, start, quit chan struct{}) {
	runtime.LockOSThread()
	defer close(quit)
	if err := d.lane.Bind(); err != nil {
		d.ack <- err
		return
	}
	d.ack <- nil
	for range start {
		var err error
		for err == nil && !d.stop.Load() {
			for _, li := range d.watch {
				if atomic.LoadUint32(d.slot(li, len(g.layers[li].stream.sel))) != 0 {
					err = g.ring(d, li)
				}
			}
			// The thread stays the lane's; its P goes to the fill's readers
			// between polls.
			runtime.Gosched()
		}
		d.ack <- err
	}
}

// ring fills block li's selection, which missed: its pages through the
// lane, then every table whose map moved, then its gate word. The blocks
// the token ran before it are settled first, as the space would have seen
// them had each been read back as it ran: the victims are chosen from
// recencies that count their hits.
func (g *devTier) ring(d *doorbell, li int) error {
	t0 := time.Now()
	if err := g.before(d, li); err != nil {
		return err
	}
	l := g.layers[li]
	st := l.stream
	g.gating = true
	err := st.fill(g, &d.sess, l, st.nExpert)
	g.gating = false
	sent := len(st.items) * st.pageBytes()
	if err != nil {
		st.forget()
		return err
	}
	d.done[li] = true
	d.rings++
	g.CardGates++
	g.StreamFills++
	err = g.patch(len(g.hits.tabV), func(bi int, tab []uint32) error {
		src := d.host[d.stageAt+len(d.moved)*4+bi*d.tabN:]
		return d.lane.WriteAt(g.hits.tabV[bi], 0, src[:copy(src, u32b(tab))])
	})
	if err != nil {
		return err
	}
	d.moved[li]++
	*d.word(d.stageAt/4 + li) = d.moved[li]
	at := d.stageAt + 4*li
	if err := d.lane.WriteAt(d.gateV[li], 0, d.host[at:at+4]); err != nil {
		return err
	}
	// The card waits until the word lands, and nothing rings before it
	// does: waiting here costs it nothing and times its stall.
	err = d.lane.Wait(gateBound)
	g.GateSecs += time.Since(t0).Seconds()
	g.GateBytes += float64(sent)
	return err
}

// tablesFor has the card's tables written for a token that gates, or not:
// an expert the space does not hold is PageMiss behind a gate, and a slot
// of the block's own without one. A table written for the other way is
// written again (cardStage): PageMiss read without a gate is a slot past
// the space, since the forms bound a slot by the sheets they were composed
// for, not the slots the space holds. Callers hold g.mu.
func (g *devTier) tablesFor(gate bool) {
	d := g.door
	if d == nil || d.tabGate == gate {
		return
	}
	d.tabGate = gate
	for _, l := range g.layers {
		if l != nil && l.stream != nil {
			l.stream.dsync = false
		}
	}
}

// before readies block li's ring: the blocks the token ran before it
// settled, and its selection read from its slot, its flag lowered.
func (g *devTier) before(d *doorbell, li int) error {
	for _, lj := range d.watch {
		if lj == li {
			break
		}
		if !d.done[lj] {
			if err := g.hit(d, lj); err != nil {
				return err
			}
		}
	}
	st := g.layers[li].stream
	atomic.StoreUint32(d.slot(li, len(st.sel)), 0)
	return d.selection(st, li)
}

// patch hands write the table of every block below n whose map the space
// moved, PageMiss for each expert it no longer holds, and marks it written.
// A block the token has not run yet reads it only past the gate that rang,
// so it never reads a slot given to another page.
func (g *devTier) patch(n int, write func(bi int, tab []uint32) error) error {
	for bi, b := range g.layers {
		if bi >= n || b == nil || b.stream == nil || b.stream.dsync || !b.stream.cached() {
			continue
		}
		g.cardTable(b.stream, false)
		if err := write(bi, b.stream.dmap); err != nil {
			return err
		}
		b.stream.dsync = true
	}
	return nil
}

// selection reads block li's selection from its bell slot into st.sel.
func (d *doorbell) selection(st *streamBank, li int) error {
	for j := range st.sel {
		e := atomic.LoadUint32(d.slot(li, j))
		if int(e) >= st.nExpert {
			return fmt.Errorf("tier: block %d's gate holds expert %d of %d", li, e, st.nExpert)
		}
		st.sel[j] = e
	}
	return nil
}

// hit settles block li, whose gate found every page of its selection, as
// the space's call: its pages touched.
func (g *devTier) hit(d *doorbell, li int) error {
	st := g.layers[li].stream
	if err := d.selection(st, li); err != nil {
		return err
	}
	st.calls++
	for _, e := range st.sel {
		if s := st.slotOf[e]; s >= 0 {
			st.sp.touch(st, s)
		}
	}
	g.StreamCacheHits += len(st.sel)
	d.done[li] = true
	return nil
}

// arm hands the goroutine the token's streamed blocks on the card before
// the submission. Callers hold g.mu.
func (g *devTier) arm(segs []submitArgs) {
	d := g.door
	d.watch = d.watch[:0]
	for i := range segs {
		if !segs[i].onCard {
			continue
		}
		for li := segs[i].lo; li < segs[i].hi; li++ {
			if l := g.layers[li]; l != nil && l.stream != nil {
				d.watch = append(d.watch, li)
			}
		}
	}
	if len(d.watch) == 0 {
		return
	}
	g.cardWaits.Lock()
	d.armed = true
	d.start <- struct{}{}
}

// settle ends a token whose submission is through (its output read): the
// goroutine stopped, each gate's fault read, and each block's selection
// taken from its bell slot and settled -- a block the goroutine filled
// looked its selection up then, one that hit is touched now. A submission
// that failed settles nothing. Callers hold g.mu.
func (g *devTier) settle(sid uint64, failed bool) error {
	d := g.door
	if d == nil || !d.armed {
		return nil
	}
	d.armed = false
	d.stop.Store(true)
	err := <-d.ack
	d.stop.Store(false)
	g.cardWaits.Unlock()
	for _, li := range d.watch {
		st := g.layers[li].stream
		k := len(st.sel)
		done := d.done[li]
		d.done[li] = false
		// A flag a failed token left raised would ring in the next.
		atomic.StoreUint32(d.slot(li, k), 0)
		if f := atomic.LoadUint32(d.slot(li, k+1)); f != 0 {
			atomic.StoreUint32(d.slot(li, k+1), 0)
			if err == nil {
				err = fmt.Errorf("tier: block %d waited %v for its expert pages and the host never filled them", li, gateBound)
			}
		}
		if err != nil || failed {
			continue
		}
		if !done {
			err = g.hit(d, li)
			d.done[li] = false
		} else {
			err = d.selection(st, li)
		}
		if err != nil {
			continue
		}
		st.count(g.hostFns[sid][li].uses)
		g.CardBlocks++
	}
	g.hits.ran(false, true)
	return err
}

// laneSession is a lane as a session, for the fill a ring runs: its writes
// queued on the lane, its sync a poll of the lane. A write returns with its
// bytes read, as a session's does -- the fill packs the next sheets into the
// half it sent from -- and only WriteAtPinned leaves its copy queued. It
// launches and reads nothing.
type laneSession struct {
	lane backend.Lane
}

func (s *laneSession) Write(b backend.Buf, p []byte) error { return s.WriteAt(b, 0, p) }
func (s *laneSession) WriteAt(b backend.Buf, off int, p []byte) error {
	if err := s.lane.WriteAt(b, off, p); err != nil {
		return err
	}
	return s.lane.Wait(gateBound)
}

// WriteAtPinned queues the copy from p itself: the fill releases the frame
// only past the session's Sync.
func (s *laneSession) WriteAtPinned(b backend.Buf, off int, p []byte) error {
	return s.lane.WriteAt(b, off, p)
}
func (s *laneSession) Read(backend.Buf, []byte) error {
	return fmt.Errorf("tier: a page gate's fill reads nothing back")
}
func (s *laneSession) Launch(backend.Kernel, int, int, ...backend.Buf) error {
	return fmt.Errorf("tier: a page gate's fill launches nothing")
}
func (s *laneSession) Sync() error { return s.lane.Wait(gateBound) }

// GateDeclines is, device by device, why it has no page gates (doorbell.go),
// "" for one that has them.
func (g *GPU) GateDeclines() []string {
	out := make([]string, len(g.devs))
	for i, d := range g.devs {
		d.mu.Lock()
		if d.door == nil {
			out[i] = d.doorWhy
			if out[i] == "" {
				out[i] = "no streamed block placed"
			}
		}
		d.mu.Unlock()
	}
	return out
}
