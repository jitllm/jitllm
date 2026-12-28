package backend

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/backend/cuda"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/composer/ptx"
)

// cudaDev owns the device from one goroutine and serialises every call onto it.
//
// A CUDA context is current per OS thread, and goroutines migrate between
// threads (t.Run subtests, sched.Pool workers), which yields
// CUDA_ERROR_INVALID_CONTEXT. So one owner goroutine holds a locked thread with
// the context current, and other callers either post a closure to it or run
// inline with the context bound (see do and inline).
type cudaDev struct {
	allocCount
	// small is the pieces buffers of smallMax or less are carved from.
	small smallPool[*cuda.Buffer]
	// ctr is what the device counts into (Opts.Counters).
	ctr *Counters
	d   *cuda.Device
	// drv is the driver binding d was opened through.
	drv *cuda.Driver
	// mu guards reqs against Close. do reads it and Close nils it, and without
	// this that is a data race whose benign-looking outcome is a send on a
	// closed channel -- a panic from the caller's goroutine, not an error.
	//
	// It is NOT held across the request: do waits for the owner goroutine to
	// finish, and holding a lock across that would serialise every device call
	// behind every other one and deadlock a request that itself calls do.
	mu   sync.Mutex
	reqs chan func()
	// owner is the OS thread the owner goroutine is locked to (-1 where the
	// platform cannot say); see do.
	owner int64
	// cap is the capture stream, created on first use and reused. A stream is
	// a resource rather than a mode: nothing reads it except the session that
	// is capturing, and that session runs on the owner goroutine.
	cap   *cuda.Stream
	noCap bool // stream creation failed; do not keep asking
	// tev is a ring of (before, after) event pairs around the last three
	// replays, and ti counts replays timed; see timeReplay.
	tev [3][2]*cuda.Event
	ti  int
	// evFree holds the events a settled launch pair is done with, so the next
	// timed launch records into one that exists: creating two events per
	// launch cost more host time than the launches being timed, which made
	// the instrument's own cost the thing it measured. evMu guards it,
	// because a pair is settled on whichever goroutine reads the timeline.
	evMu   sync.Mutex
	evFree []*cuda.Event
	// lastMarks is the last timed replay's marks, settled at the next one.
	lastMarks []kernMark
	// run serialises inline calls (see do); in is the thread holding it, so a
	// call made from inside one runs straight through instead of waiting on
	// itself. prev is the context the inline call found current (Swap).
	run  sync.Mutex
	in   atomic.Int64
	prev cuda.CUctx
	// life is read-held by every Session on a queue and write-held by Close,
	// so the context is never destroyed under one. queued is the threads
	// running such a Session (nQueued of them), so a call made from inside
	// one runs straight through as from inside an inline one; queues is every
	// queue not yet closed, which Close destroys before the context.
	life sync.RWMutex
	// capturing is read-held by a queue's Session from BeginRecord to
	// EndRecord and write-held by syncAll. cuCtxSynchronize waits for every
	// stream of the context, and waiting for a stream that is capturing is
	// illegal in any capture mode (the CUDA programming guide, "Prohibited
	// and Unhandled Operations"); racing an EndCapture on another thread it
	// faulted inside the driver (TestConcurrentMultiDeviceDoesNotLeak, a
	// lane's rope table written while a queue ended its capture).
	capturing sync.RWMutex
	qmu       sync.Mutex
	queued    map[int64]qRef
	nQueued   atomic.Int32
	queues    map[*cudaQueue]bool
	// lanes is every lane not yet closed (NewLane), and laneOn the threads
	// bound to one, under qmu; nLane counts those threads.
	lanes  map[*cudaLane]bool
	laneOn map[int64]bool
	nLane  atomic.Int32
	// idle is streams closed queues left drained, each with its staging
	// arena, for the next NewQueue: a session that opens and closes a queue
	// makes neither a stream nor page-locked memory. Close destroys them.
	idle []*cudaQueue
	// posted routes every call through the owner goroutine instead of running
	// it inline; Opts.CUDAPosted, fixed at open.
	posted bool
	// maxRegs is Opts.CUDAMaxRegs, fixed at open; res is what each compiled
	// kernel cost (ResourceReporter).
	maxRegs int
	lower   []ptx.Option
	// node is the NUMA node page-locked host memory is taken from
	// (hostAlloc), -1 for wherever the kernel puts it.
	node int
	res  resLedger
	// reqFree is Session's free list; see Session.
	reqMu   sync.Mutex
	reqFree []*sessReq
	// impFree is Import's free list (cudaImport).
	impMu   sync.Mutex
	impFree []*cudaImport
	// peers is, per other device a CopyPeer has read from, whether peer
	// access is enabled between the two: asked once (peerTo).
	peerMu sync.Mutex
	peers  map[*cudaDev]bool
	// writes, copies and copyLists keep the requests Write, Copy and CopyList
	// post, each with its function built once, peerCopies CopyPeer's and
	// reads Read's.
	writes, copies, copyLists, peerCopies, reads sync.Pool
}

// CopyPeer is backend.PeerCopier: cuMemcpyPeer from another CUDA device's
// buffer into one of this device's, after the source's work has landed. The
// first copy from a device asks the driver whether the two cards address
// each other (NVLink or PCIe peer-to-peer) and enables it both ways; where
// they cannot, the driver stages the copy through the host itself, and
// direct says so.
func (c *cudaDev) CopyPeer(dst Buf, dstOff int, from Device, src Buf, srcOff, n int) (bool, error) {
	f, ok := from.(*cudaDev)
	db, ok1 := dst.(*cudaBuf)
	sb, ok2 := src.(*cudaBuf)
	if !ok || !ok1 || !ok2 || db == nil || sb == nil || db.dev != c || sb.dev != f {
		return false, fmt.Errorf("backend: cuda: a peer copy needs this device's buffer and one of the CUDA device it names")
	}
	if f == c {
		return false, c.Copy(dst, dstOff, src, srcOff, n)
	}
	if err := copyRange(db.b.Len(), dstOff, sb.b.Len(), srcOff, n, false); err != nil || n == 0 {
		return false, err
	}
	if !c.drv.PeerCopyAvailable() {
		return false, fmt.Errorf("backend: cuda: this driver has no cuMemcpyPeer")
	}
	r := c.peerCopies.Get().(*cudaPeerCopy)
	*r = cudaPeerCopy{c: c, f: f, db: db, sb: sb, dOff: dstOff, sOff: srcOff, n: n, err: errCUDAClosed, syncFn: r.syncFn, copyFn: r.copyFn}
	f.do(r.syncFn)
	err, direct := r.err, false
	if err == nil {
		direct = c.peerTo(f)
		r.err = errCUDAClosed
		c.do(r.copyFn)
		err = r.err
	}
	*r = cudaPeerCopy{syncFn: r.syncFn, copyFn: r.copyFn}
	c.peerCopies.Put(r)
	return direct, err
}

// cudaPeerCopy is one CopyPeer's arguments with the functions the two owner
// goroutines run for it, made once a request and the requests kept, as
// cudaCopy's are: a history read on another card than its block's copies a
// page or two every token (the tier's history copies).
type cudaPeerCopy struct {
	c, f           *cudaDev
	db, sb         *cudaBuf
	dOff, sOff, n  int
	err            error
	syncFn, copyFn func()
}

func newCudaPeerCopy() any {
	r := &cudaPeerCopy{}
	r.syncFn, r.copyFn = r.sync, r.copy
	return r
}

// sync lands the source's work: the copy reads what it wrote.
func (r *cudaPeerCopy) sync() { r.err = r.f.syncAll() }

func (r *cudaPeerCopy) copy() {
	c := r.c
	if c.hasQueues() {
		if r.err = c.syncAll(); r.err != nil {
			return
		}
	}
	if r.err = c.drv.CopyPeer(r.db.b, c.d, r.dOff, r.sb.b, r.f.d, r.sOff, r.n); r.err == nil {
		r.err = c.syncAll()
	}
}

// PeerAccess is backend.PeerCopier's: peerTo for a CUDA device of the same
// process.
func (c *cudaDev) PeerAccess(from Device) bool {
	f, ok := from.(*cudaDev)
	if !ok || f == c || !c.drv.PeerCopyAvailable() {
		return false
	}
	return c.peerTo(f)
}

// peerTo enables peer access between c and f once, both ways, and reports
// whether the driver granted it: only for a pair joined by a link
// (cuda.Device.Linked). A pair the driver would let address each other
// across PCIe switches copies through the host instead, since a direct read
// the host's IOMMU refuses faults the node rather than failing the copy.
func (c *cudaDev) peerTo(f *cudaDev) bool {
	c.peerMu.Lock()
	defer c.peerMu.Unlock()
	if v, ok := c.peers[f]; ok {
		return v
	}
	ok := c.d.CanAccessPeer(f.d) && f.d.CanAccessPeer(c.d) && c.d.Linked(f.d) && f.d.Linked(c.d)
	if ok {
		var err error = errCUDAClosed
		c.do(func() { err = c.d.EnablePeerAccess(f.d) })
		if err == nil {
			err = errCUDAClosed
			f.do(func() { err = f.d.EnablePeerAccess(c.d) })
		}
		ok = err == nil
		if ok && !c.peerSound(f) {
			c.do(func() { c.d.DisablePeerAccess(f.d) })
			f.do(func() { f.d.DisablePeerAccess(c.d) })
			ok = false
		}
	}
	if c.peers == nil {
		c.peers = map[*cudaDev]bool{}
	}
	c.peers[f] = ok
	return ok
}

// peerSound copies a pattern from f's memory into c's with peer access on
// and reads it back. A driver can let two cards address each other while a
// direct copy between them across PCIe bridges corrupts (an IOMMU or ACS on
// the path): two V100s joined only by PCIe bridges took a move's history at
// 10 MB/s and delivered it wrong, where a pair joined by NVLink copied it
// whole. So the copy is measured, once a pair; a pair whose pattern does
// not come back copies through the host instead.
func (c *cudaDev) peerSound(f *cudaDev) bool {
	const n = 4 << 20
	want := make([]byte, n)
	for i := range want {
		want[i] = byte(uint32(i) * 2654435761 >> 24)
	}
	sb, err := f.Alloc(n)
	if err != nil {
		return false
	}
	defer sb.Free()
	db, err := c.Alloc(n)
	if err != nil {
		return false
	}
	defer db.Free()
	if sb.Write(want) != nil {
		return false
	}
	err = errCUDAClosed
	f.do(func() { err = f.syncAll() })
	if err != nil {
		return false
	}
	err = errCUDAClosed
	c.do(func() {
		if err = c.drv.CopyPeer(db.(*cudaBuf).b, c.d, 0, sb.(*cudaBuf).b, f.d, 0, n); err == nil {
			err = c.syncAll()
		}
	})
	got := make([]byte, n)
	return err == nil && db.Read(got) == nil && bytes.Equal(got, want)
}

// openCUDA is what backend.Open uses: the first card.
func openCUDA(o Opts) (Device, error) { return OpenCUDAWith(-1, o) }

// CUDACount is how many CUDA devices the driver sees, without opening one.
// Opening costs a context, a locked OS thread and an owner goroutine, so a
// caller asks this first and opens only the ordinals it chose.
func CUDACount() (int, error) {
	drv, err := cuda.Load()
	if err != nil {
		return 0, err
	}
	return drv.Count()
}

// OpenCUDA opens one CUDA device by ordinal, with its own context and its own
// owner goroutine. One owner per device keeps each context current on its own
// thread without pushing or popping per call.
func OpenCUDA(ord int) (Device, error) { return OpenCUDAWith(ord, Opts{}) }

// OpenCUDAWith is OpenCUDA with this device's open choices.
//
// An enumerating open of an ordinal below zero is the default pick: device 0, or the first device
// opts.Admit allows.
func OpenCUDAWith(ord int, opts Opts) (Device, error) {
	if ord >= 0 || opts.Enumerating {
		var err error
		if ord, err = opts.admit("ptx", ord); err != nil {
			return nil, err
		}
	}
	if ord < 0 && opts.Enumerating {
		ord = 0
	}
	reqs := make(chan func(), 1)
	type opened struct {
		d   *cuda.Device
		tid int64
		err error
	}
	out := make(chan opened, 1)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		var d *cuda.Device
		drv, err := cuda.Load()
		if err == nil {
			d, err = drv.OpenDevice(ord)
		}
		if err == nil && opts.CUDASync != SyncAuto {
			if err = d.SetSchedule(cudaSched(opts.CUDASync)); err != nil {
				d.Close()
			}
		}
		out <- opened{d, threadID(), err}
		if err != nil {
			return
		}
		for {
			f, ok := spinRecv(reqs, ownerSpin)
			if !ok {
				return
			}
			f()
		}
	}()
	o := <-out
	if o.err != nil {
		return nil, o.err
	}
	ctr := opts.counters()
	ctr.ownedDevices.Add(1)
	if opts.CUDATarget != "" {
		o.d.Target = opts.CUDATarget
	}
	c := &cudaDev{ctr: ctr, d: o.d, drv: o.d.Driver(), reqs: reqs, owner: o.tid, posted: opts.CUDAPosted,
		maxRegs: opts.CUDAMaxRegs, lower: ptxOptions(opts), node: -1}
	if !opts.CUDAHostAnyNode {
		c.node = o.d.NUMANode()
	}
	c.writes.New, c.copies.New, c.copyLists.New = newCudaWrite, newCudaCopy, newCudaCopyList
	c.peerCopies.New, c.reads.New = newCudaPeerCopy, newCudaRead
	return c, nil
}

// Session batches a sequence of device calls into ONE ownership hop.
//
// The request do runs and the session handed to f come off a free list rather
// than a closure and a fresh cudaSession: both escape (do may post to the
// owner, f is the caller's), so building them per call was two heap objects
// on every decode token. Nested sessions take a request each.
func (c *cudaDev) Session(f func(Session)) {
	// Inside a Session on a queue, a nested one is that queue's: on the legacy
	// stream it would not be ordered against the queue's work.
	if q := c.curQueue(); q != nil {
		c.ctr.ownerCalls.Add(1)
		f(&q.s)
		return
	}
	c.reqMu.Lock()
	var r *sessReq
	if n := len(c.reqFree); n > 0 {
		r, c.reqFree = c.reqFree[n-1], c.reqFree[:n-1]
	}
	c.reqMu.Unlock()
	if r == nil {
		r = &sessReq{c: c}
		r.run = r.call
	}
	r.f = f
	c.do(r.run)
	r.f = nil
	c.reqMu.Lock()
	c.reqFree = append(c.reqFree, r)
	c.reqMu.Unlock()
}

// sessReq is one Session call: the caller's body, the session it is handed,
// and the function do runs, built once per request.
type sessReq struct {
	c   *cudaDev
	f   func(Session)
	s   cudaSession
	run func()
}

func (r *sessReq) call() {
	// The legacy stream and a queue's non-blocking stream are not ordered
	// against each other: with queues open, the session's work has landed
	// when it returns, so a queue's later work reads what it wrote. Only the
	// legacy stream is waited for, not the queues, which run on. A failed
	// synchronise is a sticky context error the next call reports.
	r.s = cudaSession{c: r.c}
	r.f(&r.s)
	if r.c.hasQueues() {
		r.c.ctr.syncs.Add(1)
		r.c.drv.SyncLegacy()
	}
}

// cudaSession's methods run on the owner goroutine already, so they call
// straight through. It is a distinct type rather than a flag on cudaDev because
// a flag would have to be read by a goroutine that is not the owner, and a
// misread would run a driver call on the wrong thread -- the exact bug this
// whole mechanism exists to prevent.
//
// It is a POINTER so that BeginRecord can redirect launches onto the capture
// stream for the length of a recording. That state lives here rather than on
// cudaDev for the reason above: the value is made, mutated and read inside one
// Session that is already running on the owner.
type cudaSession struct {
	c *cudaDev
	// q is the queue this session runs on, nil on the legacy stream. Every
	// copy, launch, capture and wait of a queued session is on q's stream.
	q *cudaQueue
	// stream is where launches go: zero is the legacy stream, non-zero only
	// while a capture is open.
	stream cuda.CUstream
	// qcap is set while this queued session holds c.capturing for a capture.
	qcap bool
	// marks collects a timed capture's per-launch events; nil otherwise.
	// It points at recMarks, which holds them between BeginRecord and
	// EndRecord.
	marks    *[]kernMark
	recMarks []kernMark
	// trial says this session's launches are a tuner's trial (MarkTrial):
	// the timing instrument names them under TrialPrefix.
	trial bool
}

// MarkTrial implements TrialMarker.
func (s *cudaSession) MarkTrial() { s.trial = true }

func (s *cudaSession) Write(b Buf, p []byte) error { return s.WriteAt(b, 0, p) }

func (s *cudaSession) WriteAt(b Buf, off int, p []byte) error {
	if len(p) == 0 {
		return nil
	}
	s.c.ctr.hostWrites.Add(1)
	if s.q != nil {
		return s.q.write(b.(*cudaBuf).b, off, p)
	}
	s.c.ctr.hostCopies.Add(1)
	return b.(*cudaBuf).b.WriteAt(off, unsafe.Pointer(&p[0]), len(p))
}

// WriteAtPinned implements PinnedWriter: on a queue the copy leaves from p
// itself, where WriteAt copies p into the queue's arena first.
func (s *cudaSession) WriteAtPinned(b Buf, off int, p []byte) error {
	if len(p) == 0 {
		return nil
	}
	s.c.ctr.hostWrites.Add(1)
	if s.q != nil {
		if err := s.q.send(); err != nil {
			return err
		}
		s.c.ctr.hostCopies.Add(1)
		return b.(*cudaBuf).b.WriteAtOn(s.q.st, off, unsafe.Pointer(&p[0]), len(p))
	}
	s.c.ctr.hostCopies.Add(1)
	return b.(*cudaBuf).b.WriteAt(off, unsafe.Pointer(&p[0]), len(p))
}

func (s *cudaSession) Read(b Buf, p []byte) error {
	if len(p) == 0 {
		return nil
	}
	s.c.ctr.countRead(len(p))
	if s.q != nil {
		return s.q.read(b.(*cudaBuf).b, p)
	}
	return b.(*cudaBuf).b.Read(unsafe.Pointer(&p[0]), len(p))
}

// Launch fills the module's own argument array in place, so a launch
// allocates nothing. The scratch is per-module state, safe because every call
// here is on one thread; see cuda.Module.args.
func (s *cudaSession) Launch(k Kernel, groups, width int, bufs ...Buf) error {
	ck := k.(*cudaKern)
	if err := checkWidth("ptx", ck.name, ck.group, width); err != nil {
		return err
	}
	if err := checkGrid("ptx", ck.name, ck.grid, groups, ck.resident, ck.residentErr); err != nil {
		return err
	}
	m := ck.m
	var args []unsafe.Pointer
	var rec *cuda.LaunchRecord
	if s.q != nil && !s.qcap {
		if err := s.q.send(); err != nil {
			return err
		}
	}
	if s.q != nil {
		// The module's argument array and launch record are shared by every
		// caller of the kernel, and two queues launch it at once: a queued
		// session fills its own.
		if len(bufs) > len(s.q.args) {
			s.q.args = make([]unsafe.Pointer, len(bufs))
		}
		args = s.q.args[:len(bufs)]
		rec = &s.q.rec
	} else {
		args = m.Args(len(bufs))
	}
	for i, b := range bufs {
		// A nil buffer is an error, not a panic: every caller can fall back to
		// the host, and a panic here would take a server down.
		cb, ok := b.(*cudaBuf)
		if !ok || cb == nil {
			return fmt.Errorf("backend: cuda: kernel argument %d of %d is nil", i, len(bufs))
		}
		args[i] = cb.b.Arg()
	}
	// No Sync: see the Session interface. cuMemcpyDtoH on the legacy stream
	// waits for prior work on it and on every blocking stream, so the readback
	// orders this whether it ran here or inside a replayed graph.
	st := s.stream
	if st == 0 && s.q != nil {
		st = s.q.st.Handle()
	}
	// Outside a capture the timing instrument is an event pair around the
	// launch itself, read back by CUDAKernelTimes.
	var t0 *cuda.Event
	if s.marks == nil && !s.qcap && s.stream == 0 && s.c.ctr.cudaKernTiming.Load() && s.c.drv.EventsAvailable() {
		if e, err := s.c.event(); err == nil && e.RecordOn(st) == nil {
			t0 = e
		}
	}
	if err := m.LaunchArgs(st, groups, width, args, rec); err != nil {
		return err
	}
	if s.stream == 0 {
		s.c.ctr.launches.Add(1)
	}
	ck.noteRan()
	name := ck.name
	if s.trial && (t0 != nil || s.marks != nil) {
		name = TrialPrefix + name
	}
	if t0 != nil {
		if e, err := s.c.event(); err == nil && e.RecordOn(st) == nil {
			s.c.ctr.directMarks.add(kernPair{t0, e, name, s.c})
		}
	}
	if s.marks != nil {
		// Inside a timed capture: an event NODE after the launch, so a replay
		// stamps each kernel's end with no host in the loop.
		if e, err := s.c.drv.NewEvent(); err == nil && e.RecordNode(s.stream) == nil {
			*s.marks = append(*s.marks, kernMark{e, name})
		}
	}
	return nil
}

// event is one of c's free timing events, or a new one.
func (c *cudaDev) event() (*cuda.Event, error) {
	c.evMu.Lock()
	if n := len(c.evFree); n > 0 {
		e := c.evFree[n-1]
		c.evFree = c.evFree[:n-1]
		c.evMu.Unlock()
		return e, nil
	}
	c.evMu.Unlock()
	return c.drv.NewEvent()
}

// putEvent gives a settled event back to c's free list. A re-record resets an
// event, so nothing else is needed between two uses of one.
func (c *cudaDev) putEvent(e *cuda.Event) {
	c.evMu.Lock()
	c.evFree = append(c.evFree, e)
	c.evMu.Unlock()
}

// freeEvents destroys the free list, before the context that owns it.
func (c *cudaDev) freeEvents() {
	c.evMu.Lock()
	for _, e := range c.evFree {
		e.Destroy()
	}
	c.evFree = nil
	c.evMu.Unlock()
}

// kernMark is one captured launch's end event: kernel i's device time is its
// event minus kernel i-1's (the capture's first mark is a bare start event).
type kernMark struct {
	ev   *cuda.Event
	name string
}

// kernPair is one launch outside a capture, between two events.
type kernPair struct {
	start, end *cuda.Event
	name       string
	dev        *cudaDev
}

type kernPairs struct {
	sync.Mutex
	p []kernPair
	// prev is the last settled launch's end event, held rather than released
	// so the device clock reads the GAP to the next launch's start as well as
	// each kernel's own time. Events on one stream are stamped in the order
	// the stream reaches them, so a kernel's time and the idle before it are
	// consecutive intervals that cannot overlap: their sum is the span the
	// launches covered, which is what a wall may be set against without
	// assuming anything about what overlapped what. prevDev owns prev.
	prev    *cuda.Event
	prevDev *cudaDev
}

func (k *kernPairs) add(p kernPair) {
	k.Lock()
	k.p = append(k.p, p)
	k.Unlock()
}

// settle adds every completed pair to t -- each kernel's device time and the
// device idle before it -- and keeps the rest.
func (k *kernPairs) settle(t *kernTotals) {
	k.Lock()
	defer k.Unlock()
	keep := k.p[:0]
	for _, p := range k.p {
		if !p.end.Done() {
			keep = append(keep, p)
			continue
		}
		if ms, err := cuda.Elapsed(p.start, p.end); err == nil {
			t.add(p.name, ms*1e3)
		}
		if k.prev != nil {
			if ms, err := cuda.Elapsed(k.prev, p.start); err == nil {
				t.addGap(p.name, ms*1e3)
			}
			k.prevDev.putEvent(k.prev)
		}
		p.dev.putEvent(p.start)
		k.prev, k.prevDev = p.end, p.dev
	}
	k.p = keep
}

// release drops the held end event: the timeline that follows starts afresh,
// so the first launch after a read has no gap before it rather than a gap
// spanning the read.
func (k *kernPairs) release() {
	k.Lock()
	if k.prev != nil {
		k.prevDev.putEvent(k.prev)
		k.prev, k.prevDev = nil, nil
	}
	k.Unlock()
}

// settleMarks adds a completed replay's per-kernel times to the kernel
// totals.
func (c *Counters) settleMarks(m []kernMark) {
	for i := 1; i < len(m); i++ {
		if ms, err := cuda.Elapsed(m[i-1].ev, m[i].ev); err == nil {
			c.kernTimes.add(m[i].name, ms*1e3)
		}
	}
}

type kernTotals struct {
	sync.Mutex
	us map[string]float64
	n  map[string]int
	// gapUS and gapN are the device idle BEFORE each named launch, and neg
	// counts the gaps that came out of order -- a negative gap means the
	// launches timed were not one stream's, and the timeline does not hold.
	gapUS map[string]float64
	gapN  map[string]int
	neg   int
}

func (t *kernTotals) add(name string, us float32) {
	t.Lock()
	defer t.Unlock()
	if t.us == nil {
		t.us, t.n = map[string]float64{}, map[string]int{}
	}
	t.us[name] += float64(us)
	t.n[name]++
}

func (t *kernTotals) addGap(name string, us float32) {
	t.Lock()
	defer t.Unlock()
	if t.gapUS == nil {
		t.gapUS, t.gapN = map[string]float64{}, map[string]int{}
	}
	if us < 0 {
		t.neg++
		return
	}
	t.gapUS[name] += float64(us)
	t.gapN[name]++
}

func (s *cudaSession) Sync() error {
	s.c.ctr.syncs.Add(1)
	if s.q != nil {
		return s.q.sync()
	}
	return s.c.syncAll()
}

// BeginRecord starts capturing this session's launches into a graph instead
// of running them. It redirects the launches rather than intercepting them, so
// a caller records with the same code it would otherwise run and the two
// cannot drift apart (see Record).
func (s *cudaSession) BeginRecord() error {
	if !s.c.drv.GraphsAvailable() {
		return fmt.Errorf("backend: cuda: this driver has no stream capture")
	}
	if s.q != nil {
		// A queue captures on its own stream: it is already not the legacy
		// stream, and its copies are on it too.
		if err := s.q.send(); err != nil {
			return err
		}
		s.c.capturing.RLock()
		if err := s.q.st.BeginCapture(); err != nil {
			s.c.capturing.RUnlock()
			return err
		}
		s.qcap = true
		s.stream = s.q.st.Handle()
		s.armMarks()
		return nil
	}
	if s.c.cap == nil {
		if s.c.noCap {
			return fmt.Errorf("backend: cuda: no capture stream")
		}
		st, err := s.c.d.NewStream()
		if err != nil {
			s.c.noCap = true
			return err
		}
		s.c.cap = st
	}
	if err := s.c.cap.BeginCapture(); err != nil {
		return err
	}
	s.stream = s.c.cap.Handle()
	s.armMarks()
	return nil
}

// armMarks starts a capture's kernel-timing event nodes when
// SetCUDAKernelTiming is on, on whichever stream the capture runs.
func (s *cudaSession) armMarks() {
	s.recMarks = nil
	if s.c.ctr.cudaKernTiming.Load() && s.c.drv.EventsAvailable() {
		if e, err := s.c.drv.NewEvent(); err == nil && e.RecordNode(s.stream) == nil {
			s.recMarks = []kernMark{{e, ""}}
			s.marks = &s.recMarks
		}
	}
}

// EndRecord closes the capture BeginRecord opened and returns its graph.
func (s *cudaSession) EndRecord() (Recording, error) {
	marks := s.recMarks
	s.stream, s.marks, s.recMarks = 0, nil, nil
	capSt := s.c.cap
	if s.q != nil {
		capSt = s.q.st
	}
	// EndCapture runs even when the launches failed: a stream left capturing
	// refuses every later launch on it, and its error is the informative one.
	g, err := capSt.EndCapture()
	if s.qcap {
		s.qcap = false
		s.c.capturing.RUnlock()
	}
	if err != nil {
		return nil, err
	}
	s.c.ctr.ownedRecordings.Add(1)
	return &cudaGraph{g: g, dev: s.c, marks: marks}, nil
}

func (s *cudaSession) Replay(r Recording) error {
	cg := r.(*cudaGraph)
	if len(cg.marks) > 0 {
		// The previous timed replay is done: decode read its token back. A
		// session on a queue is no different here; settling only on the
		// legacy stream left both timing instruments silent for every decode
		// that runs on a queue, which is every decode of a session.
		s.c.ctr.settleMarks(s.c.lastMarks)
		s.c.lastMarks = cg.marks
	}
	st := s.c.cap
	if s.q != nil {
		if err := s.q.send(); err != nil {
			return err
		}
		st = s.q.st
	}
	s.c.ctr.replays.Add(1)
	if !s.c.ctr.cudaTiming.Load() || !s.c.drv.EventsAvailable() {
		return cg.g.Launch(st)
	}
	return s.c.timeReplay(cg.g, st)
}

// timeReplay is Replay between two events on the stream it runs on. Replay i's
// pair is read at replay i+1: its graph is done by then, because decode reads
// the token back between them (a legacy-stream copy waits for this stream),
// and so is replay i-1's after-event, which makes the gap between two graphs
// -- the device idle while the host takes the token and issues the next --
// a device-clock number too.
func (c *cudaDev) timeReplay(g *cuda.Graph, st *cuda.Stream) error {
	cur := &c.tev[c.ti%3]
	for i := range cur {
		if cur[i] == nil {
			e, err := c.drv.NewEvent()
			if err != nil {
				return g.Launch(st)
			}
			cur[i] = e
		}
	}
	if c.ti >= 1 {
		prev := c.tev[(c.ti-1)%3]
		busy, err := cuda.Elapsed(prev[0], prev[1])
		gap := float32(-1)
		if err == nil && c.ti >= 2 {
			if g2, e2 := cuda.Elapsed(c.tev[(c.ti-2)%3][1], prev[0]); e2 == nil {
				gap = g2
			}
		}
		if err == nil {
			c.ctr.graphTimes.add(busy, gap)
		}
	}
	if err := cur[0].Record(st); err != nil {
		return err
	}
	if err := g.Launch(st); err != nil {
		return err
	}
	c.ti++
	return cur[1].Record(st)
}

type replayTimes struct {
	sync.Mutex
	busy, gap []float32
}

func (t *replayTimes) add(busyMs, gapMs float32) {
	t.Lock()
	defer t.Unlock()
	if len(t.busy) >= 1<<16 {
		t.busy, t.gap = t.busy[:0], t.gap[:0]
	}
	t.busy = append(t.busy, busyMs*1e3)
	t.gap = append(t.gap, gapMs*1e3)
}

// cudaGraph is a Recording. Free hops to the owner goroutine the way cudaBuf's
// does, because destroying a graph is a driver call like any other while the
// caller releasing one is the tier, on whatever goroutine decode runs on.
type cudaGraph struct {
	once
	g     *cuda.Graph
	dev   *cudaDev
	marks []kernMark // SetCUDAKernelTiming's event nodes, if it was armed
}

func (g *cudaGraph) Free() {
	g.release(&g.dev.ctr.ownedRecordings)
	g.dev.do(func() {
		g.g.Destroy()
		if len(g.marks) > 0 && len(g.dev.lastMarks) > 0 && &g.dev.lastMarks[0] == &g.marks[0] {
			g.dev.ctr.settleMarks(g.dev.lastMarks) // freed while pending: its last replay is done by now
			g.dev.lastMarks = nil
		}
		for _, m := range g.marks {
			m.ev.Destroy()
		}
	})
}

// errCUDAClosed is what a call that returns something answers on a closed
// device. Each such call starts its error at this and lets f overwrite it, so
// the dropped call below is a refusal rather than a success with nothing done
// -- an Alloc that answered a buffer with no memory behind it, or a Read that
// left the caller's bytes as they were.
const errCUDAClosed backendError = "backend: cuda: the device is closed"

// do runs f on the device-owning goroutine and waits for it.
//
// A closed device is a no-op, not a hang: Close nils c.reqs, and a send on a nil
// channel blocks forever. Dropping the work is correct for a release, because
// cuCtxDestroy already reclaimed every allocation, stream and module of the
// context; a call that answers something reports errCUDAClosed instead.
//
// A call from the owner's own thread (that is, from inside a Session) runs
// inline, because posting it would wait on itself forever. Such calls are
// counted (OwnerCalls) so gates can hold the tier to issuing none.
//
// A panic inside a posted request is re-raised on the caller, so it names the
// caller's stack and does not kill the owner.
func (c *cudaDev) do(f func()) {
	tid := threadID()
	if tid >= 0 && (tid == c.owner || tid == c.in.Load() || c.inQueue(tid) || c.inLane(tid)) {
		c.ctr.ownerCalls.Add(1)
		f()
		return
	}
	if !c.posted && tid >= 0 && c.inline(f) {
		return
	}
	c.mu.Lock()
	reqs := c.reqs
	c.mu.Unlock()
	if reqs == nil {
		return
	}
	c.ctr.postedCalls.Add(1)
	done := make(chan struct{})
	var pv any
	// The send is on the SNAPSHOT, not c.reqs: Close cannot nil a local, and it
	// cannot close the channel either while its own lock below is held.
	sent := func() (ok bool) {
		defer func() {
			// A Close that won the race closed the channel between the snapshot
			// and the send. The work is moot (cuCtxDestroy reclaimed it), and a
			// panic out of a Free would kill the process.
			if recover() != nil {
				ok = false
			}
		}()
		reqs <- func() {
			defer func() { pv = recover(); close(done) }()
			f()
		}
		return true
	}()
	if !sent {
		return
	}
	spinWait(done, callerSpin)
	if pv != nil {
		panic(pv)
	}
}

// inline runs f on the calling thread with the device's context made current
// there, under run, and reports false only when the device is closed. The
// thread's own context is current again after: a call into this device from
// another's work leaves that work its context.
//
// Posting to the owner costs two goroutine wakeups per Session, a measurable
// share of a device decode token. A context can be current on any number of
// threads; what the owner provided was serialisation, and run gives that without
// moving the work. The thread is locked for the call so the context stays
// current.
func (c *cudaDev) inline(f func()) bool {
	c.run.Lock()
	defer c.run.Unlock()
	c.mu.Lock()
	open := c.reqs != nil
	c.mu.Unlock()
	if !open {
		return false
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	tid := threadID()
	c.in.Store(tid)
	defer c.in.Store(-1)
	if err := c.d.Swap(&c.prev); err != nil {
		return false
	}
	defer c.d.Restore(c.prev)
	f()
	return true
}

// Both ends of the ownership hop poll before they park, because waking a
// parked goroutine costs tens of microseconds with the card idle meanwhile
// (CUDA's own synchronise spins for the same reason). The owner polls for its
// next request for ownerSpin, and a caller polls for its result for
// callerSpin, which is longer than a decode token.
//
// Each poll yields: the owner still needs a P, and a caller spinning without
// yielding starves it until preemption.
//
// The windows are fixed and cost one host core while a device call runs; make
// them options if a host needs that core back during device decode.
const (
	ownerSpin  = 2 * time.Millisecond
	callerSpin = 50 * time.Millisecond
)

func spinRecv(c chan func(), d time.Duration) (func(), bool) {
	t0 := time.Now()
	for time.Since(t0) < d {
		select {
		case f, ok := <-c:
			return f, ok
		default:
			runtime.Gosched()
		}
	}
	f, ok := <-c
	return f, ok
}

func spinWait(done chan struct{}, d time.Duration) {
	t0 := time.Now()
	for time.Since(t0) < d {
		select {
		case <-done:
			return
		default:
			runtime.Gosched()
		}
	}
	<-done
}

// Name is ordinal, card and PTX target together -- "#0 <card name> (sm_86)".
//
// Target alone is a capability, not an identity: tier.deviceKey hashes
// API()+"/"+Name() for its probe cache, and two cards share a target. The
// ordinal separates two identical cards, which share a name too.
func (c *cudaDev) Name() string { return c.d.Label() }
func (c *cudaDev) API() string  { return "ptx" }

// Ordinal is which CUDA device this is, for a caller placing work across
// several. It is an OPTIONAL interface for the same reason Mem is: the other
// two backends enumerate differently, and a caller that does not need it must
// not have to know.
func (c *cudaDev) Ordinal() int { return c.d.Ordinal() }

// Slots comes from the driver: SM count times max threads per SM.
func (c *cudaDev) Slots() int { return c.d.Slots() }

func (c *cudaDev) Multiprocessors() int { return c.d.Multiprocessors() }

func (c *cudaDev) SharedPerMultiprocessor() int { return c.d.SharedPerMultiprocessor() }

// SharedPerWorkgroup is the most a block may declare with its dynamic memory
// opted in, as a launch past 48 KiB does (Module.SetDynamicShared).
func (c *cudaDev) SharedPerWorkgroup() int { return c.d.SharedPerBlock() }

func (c *cudaDev) ThreadRegisters() int { return c.d.ThreadRegisters() }

// MostThreadRegisters is the device's per-thread limit, or the .maxnreg every
// kernel is compiled under (Opts.CUDAMaxRegs) where that is lower.
func (c *cudaDev) MostThreadRegisters() int {
	if c.maxRegs > 0 {
		return min(c.maxRegs, c.d.MostThreadRegisters())
	}
	return c.d.MostThreadRegisters()
}

func (c *cudaDev) L2Bytes() int { return c.d.L2Bytes() }

// Mem is free and total device memory. It is an optional interface rather than
// a Device method so a backend that cannot say need not invent a number.
// CUDA's figure is machine-wide; Vulkan's (VK_EXT_memory_budget) accounts for
// other processes; Metal's counts only this process and is a slice of host RAM.
//
// cuMemGetInfo answers for the current context, so cuda.Device.Mem binds this
// device's context before asking.
func (c *cudaDev) Mem() (free, total uint64, err error) {
	err = errCUDAClosed
	c.do(func() { free, total, err = c.d.Mem() })
	return
}

// FreeMem is Mem on the calling thread rather than the owner's: the context
// is bound there and the driver asked, with nothing allocated
// (FreeReader). The caller locks its goroutine to its OS thread.
func (c *cudaDev) FreeMem() (free, total uint64, err error) { return c.d.Mem() }

// Close destroys the context on the owner goroutine and only then releases it,
// so the OS thread that held the context outlives the context; see
// cuda.Device.Close.
func (c *cudaDev) Close() {
	// No inline call and no Session on a queue may be running on the context
	// while it is destroyed.
	c.run.Lock()
	defer c.run.Unlock()
	c.life.Lock()
	defer c.life.Unlock()
	c.mu.Lock()
	if c.reqs == nil {
		c.mu.Unlock()
		return
	}
	c.mu.Unlock()
	done := make(chan struct{})
	c.reqs <- func() {
		// The streams go before the context that owns them.
		c.freeEvents()
		c.cap.Destroy()
		c.qmu.Lock()
		for q := range c.queues {
			q.st.Destroy()
			if q.stage != nil {
				c.drv.FreeHost(q.stage)
				q.stage = nil
			}
		}
		for _, q := range c.idle {
			q.st.Destroy()
			if q.stage != nil {
				c.drv.FreeHost(q.stage)
			}
		}
		c.queues, c.idle = nil, nil
		for l := range c.lanes {
			l.free()
		}
		c.lanes = nil
		c.qmu.Unlock()
		c.d.Close()
		close(done)
	}
	<-done
	c.ctr.ownedDevices.Add(-1)
	c.mu.Lock()
	close(c.reqs)
	c.reqs = nil
	c.mu.Unlock()
}

func (c *cudaDev) Alloc(n int) (Buf, error) {
	if n > 0 && n <= smallMax {
		return c.allocSmall(n)
	}
	var b *cuda.Buffer
	var err error = errCUDAClosed
	c.do(func() { b, err = c.d.Alloc(n) })
	if err != nil {
		if errors.Is(err, cuda.ErrOutOfMemory) {
			c.ctr.allocRefused.Add(1)
		}
		return nil, err
	}
	return &cudaBuf{b: b, dev: c, acc: c.take(n, cudaFootprint(n))}, nil
}

// PinHost is cuda.HostAlloc on the owner goroutine (backend.HostPinner).
func (c *cudaDev) PinHost(n int) ([]byte, error) {
	var b []byte
	var err error = errCUDAClosed
	c.do(func() { b, err = c.hostAlloc(n) })
	return b, err
}

// hostAlloc is cuda.HostAlloc with the pages on the card's node: a copy
// from memory on the other socket crosses the interconnect too, measured
// about a quarter slower than from the card's own node.
func (c *cudaDev) hostAlloc(n int) ([]byte, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	restore := preferNode(c.node)
	defer restore()
	return c.drv.HostAlloc(n)
}

// ImportAlign and Import are cuda.Device's host-pointer import
// (backend.HostImport) on the owner goroutine. The buffer is not counted: the
// card did not allocate it.
func (c *cudaDev) ImportAlign() int { return c.d.ImportAlign() }

func (c *cudaDev) Import(p unsafe.Pointer, n int) (Buf, error) {
	r := c.takeImport()
	r.p, r.n, r.err = p, n, errCUDAClosed
	c.do(r.reg)
	if err := r.err; err != nil {
		c.putImport(r)
		return nil, err
	}
	return &r.buf, nil
}

// cudaImport is one host registration: the buffer Import answers and the
// calls that register and unregister it, each built once. A freed
// registration goes back on the device's free list (impFree), so memory
// registered over and over, as a pager's frames are, allocates nothing once
// the list holds as many as are registered at once.
type cudaImport struct {
	c          *cudaDev
	buf        cudaBuf
	b          cuda.Buffer
	p          unsafe.Pointer
	n          int
	err        error
	reg, unreg func()
}

func (r *cudaImport) register() { r.err = r.c.d.ImportInto(&r.b, r.p, r.n) }

func (r *cudaImport) unregister() { r.b.Free() }

func (c *cudaDev) takeImport() *cudaImport {
	c.impMu.Lock()
	defer c.impMu.Unlock()
	if n := len(c.impFree); n > 0 {
		r := c.impFree[n-1]
		c.impFree = c.impFree[:n-1]
		return r
	}
	return c.newImport()
}

func (c *cudaDev) newImport() *cudaImport {
	r := &cudaImport{c: c}
	r.buf = cudaBuf{b: &r.b, dev: c, imp: r}
	r.reg, r.unreg = r.register, r.unregister
	return r
}

// Reserve puts n more registrations on the free list, with room on it for
// every one to come back.
func (c *cudaDev) Reserve(n int) {
	if n <= 0 {
		return
	}
	c.impMu.Lock()
	defer c.impMu.Unlock()
	c.impFree = slices.Grow(c.impFree, n)
	for range n {
		c.impFree = append(c.impFree, c.newImport())
	}
}

func (c *cudaDev) putImport(r *cudaImport) {
	r.p, r.n, r.err, r.b = nil, 0, nil, cuda.Buffer{}
	c.impMu.Lock()
	c.impFree = append(c.impFree, r)
	c.impMu.Unlock()
}

// UnifiedMemory is CU_DEVICE_ATTRIBUTE_INTEGRATED: a Jetson's memory is the
// host's, a discrete card's is not (backend.Unified).
func (c *cudaDev) UnifiedMemory() bool { return c.d.Integrated() }

// KernelResources is every kernel this card compiled, as the driver reports
// ptxas's allocation of it.
func (c *cudaDev) KernelResources() []KernelResources { return c.res.list() }

// UnpinHost gives PinHost's memory back.
func (c *cudaDev) UnpinHost(b []byte) { c.do(func() { c.drv.FreeHost(b) }) }

// GuaranteedLanes: a CUDA warp is 32 threads on every architecture NVIDIA has
// shipped, WARP_SIZE is 32 in every CUDA toolkit, and ptx.Lower emits
// shfl.sync with a full member mask and maxLane 31 -- one segment, the whole
// warp. So 32 is guaranteed by the target and nothing else is offered: a width
// this backend cannot produce is refused rather than approximated.
//
// It is not read from the device (CU_DEVICE_ATTRIBUTE_WARP_SIZE): what matters
// is the width the lowerer assumed, a compile-time 32. A device reporting
// anything else would need a different lowering, not a different check.
func (c *cudaDev) GuaranteedLanes(w int) (bool, string) {
	if w == ir.SubgroupLanes {
		return true, ""
	}
	return false, fmt.Sprintf("a CUDA warp is %d lanes and ptx emits shfl.sync over exactly "+
		"those; %d cannot be asked for", ir.SubgroupLanes, w)
}

func ptxOptions(o Opts) []ptx.Option {
	var out []ptx.Option
	if o.BreakGridBarrier {
		out = append(out, ptx.BrokenGridBarrier())
	}
	if o.BreakDepWait {
		out = append(out, ptx.BrokenDepWait())
	}
	return out
}

// lowersTile is ptx's answer for s at the target the device's compute
// capability names (cuDeviceGetAttribute), or the one Opts.CUDATarget set.
func (c *cudaDev) lowersTile(s TileShape) error {
	a, b, acc := s.types()
	return ptx.LowersTile(c.d.Target, a, b, acc)
}

// ConcurrentCompile: Compile lowers its kernel to PTX on the calling
// goroutine, beside the others, and loads the module through do, which runs
// one call at a time on the context's thread.
func (c *cudaDev) ConcurrentCompile() bool { return true }

func (c *cudaDev) ptxTarget() string { return c.d.Target }

// Arch is the compute capability the driver named (Architected), which the
// documented figures of this architecture are keyed on, or the one
// Opts.CUDATarget set.
func (c *cudaDev) Arch() string { return c.d.Target }

// ClockHz, MemoryClockHz and MemoryBusBits are the driver's (Clocked).
func (c *cudaDev) ClockHz() float64       { return c.d.ClockHz() }
func (c *cudaDev) MemoryClockHz() float64 { return c.d.MemoryClockHz() }
func (c *cudaDev) MemoryBusBits() int     { return c.d.MemoryBusBits() }

func (c *cudaDev) Compile(k *ir.Kernel) (Kernel, error) {
	c.ctr.compiled(k.Name)
	if n, most := ir.SharedBytes(k), c.SharedPerWorkgroup(); most > 0 && n > most {
		return nil, fmt.Errorf("cuda: %s declares %d bytes of workgroup memory, past the device's opt-in %d a block (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)", k.Name, n, most)
	}
	src, err := cudaSource(k, c.d.Target, c.lower, c.maxRegs)
	if err != nil {
		return nil, err
	}
	var m *cuda.Module
	var a cuda.Attrs
	var attrsOK bool
	err = errCUDAClosed
	ck := &cudaKern{dev: c, name: k.Name, group: k.Group, src: k, grid: k.GridSync()}
	c.do(func() {
		if m, err = c.d.Load(src, k.Name); err != nil {
			return
		}
		// Its argument array at the kernel's width, so no launch grows it.
		m.Args(len(k.Params))
		if n := ptx.DynamicShared(k); n > 0 {
			if err = m.SetDynamicShared(n); err != nil {
				m.Unload()
				return
			}
		}
		a, attrsOK = m.Attrs(k.Group[0])
		if !k.GridSync() {
			return
		}
		// A grid barrier runs cooperatively, on a grid the occupancy
		// calculator says is resident at once (cuda/coop.go).
		m.Coop = true
		ck.resident, ck.residentErr = m.Resident(k.Group[0])
	})
	if err != nil {
		return nil, err
	}
	if attrsOK && a.MaxThreads > 0 && a.MaxThreads < k.Group[0] {
		// The driver refuses the launch (too many resources requested); a
		// refusal here lets the caller keep another kernel instead.
		c.do(m.Unload)
		return nil, &GroupTooWide{Kernel: k.Name, Want: k.Group[0], Allowed: a.MaxThreads, Why: fmt.Sprintf("%d registers a thread", a.Regs)}
	}
	ck.m = m
	c.ctr.ownedKernels.Add(1)
	if attrsOK {
		ck.res = KernelResources{Name: k.Name, API: "cuda", Group: k.Group[0], Regs: a.Regs,
			SpillBytes: a.Local, SharedBytes: a.Shared, MaxGroup: a.MaxThreads,
			Resident: a.Blocks, ResidentThreads: a.Blocks * k.Group[0], MaxThreads: c.d.MaxThreadsPerSM()}
		ck.resOK = true
		c.res.note(ck.res)
	}
	return ck, nil
}

// GridLimit is the most workgroups a launch of k may carry when k has a grid
// barrier: the occupancy calculator's resident blocks (cuda.Module.Resident).
func (c *cudaDev) GridLimit(k Kernel) (int, error) {
	ck := k.(*cudaKern)
	if !ck.src.GridSync() {
		return 0, fmt.Errorf("backend: cuda: %s has no grid barrier", ck.name)
	}
	return ck.resident, ck.residentErr
}

type cudaBuf struct {
	b   *cuda.Buffer
	dev *cudaDev
	acc *counted
	// piece is the shared piece a small buffer is a slot of, at off; nil
	// for a buffer of its own.
	piece *smallPiece[*cuda.Buffer]
	off   int
	// imp is the registration an imported buffer is (Import); nil otherwise.
	imp *cudaImport
}

// Write and Read are real device copies here, unlike the mapped backends. That
// asymmetry is why Buf is not a []byte.
func (b *cudaBuf) Write(p []byte) error {
	if len(p) == 0 {
		return nil
	}
	return b.WriteAt(0, p)
}

func (b *cudaBuf) WriteAt(off int, p []byte) error {
	if len(p) == 0 {
		return nil
	}
	if q := b.dev.curQueue(); q != nil {
		return q.write(b.b, off, p)
	}
	r := b.dev.writes.Get().(*cudaWrite)
	*r = cudaWrite{b: b, off: off, p: p, err: errCUDAClosed, fn: r.fn}
	b.dev.do(r.fn)
	err := r.err
	*r = cudaWrite{fn: r.fn}
	b.dev.writes.Put(r)
	return err
}

// cudaWrite is one WriteAt outside a queue, with the function the owner
// goroutine runs for it, kept as cudaCopy is: a closure over WriteAt's locals
// was a heap object per write.
type cudaWrite struct {
	b   *cudaBuf
	off int
	p   []byte
	err error
	fn  func()
}

func newCudaWrite() any {
	r := &cudaWrite{}
	r.fn = r.run
	return r
}

func (r *cudaWrite) run() {
	d := r.b.dev
	// Outside a queue the legacy stream does not wait for one, and a write
	// must land after everything before it.
	queues := d.hasQueues()
	if queues {
		if r.err = d.syncAll(); r.err != nil {
			return
		}
	}
	r.err = r.b.b.WriteAt(r.off, unsafe.Pointer(&r.p[0]), len(r.p))
	// From pageable memory the copy returns once the driver has staged the
	// bytes, not once they have landed: a queue's next launch, on a stream
	// that does not wait for the legacy one, could read the old ones.
	if r.err == nil && queues {
		r.err = d.drv.SyncLegacy()
	}
}

func (b *cudaBuf) Read(p []byte) error {
	if len(p) == 0 {
		return nil
	}
	b.dev.ctr.countRead(len(p))
	if q := b.dev.curQueue(); q != nil {
		return q.read(b.b, p)
	}
	r := b.dev.reads.Get().(*cudaRead)
	*r = cudaRead{b: b, p: p, err: errCUDAClosed, fn: r.fn}
	b.dev.do(r.fn)
	err := r.err
	*r = cudaRead{fn: r.fn}
	b.dev.reads.Put(r)
	return err
}

// cudaRead is one Read outside a queue, kept as cudaWrite is: a closure over
// Read's locals was two heap objects per read.
type cudaRead struct {
	b   *cudaBuf
	p   []byte
	err error
	fn  func()
}

func newCudaRead() any {
	r := &cudaRead{}
	r.fn = r.run
	return r
}

func (r *cudaRead) run() {
	d := r.b.dev
	if d.hasQueues() {
		if r.err = d.syncAll(); r.err != nil {
			return
		}
	}
	r.err = r.b.b.Read(unsafe.Pointer(&r.p[0]), len(r.p))
}

func (b *cudaBuf) Free() {
	if p := b.piece; p != nil {
		b.piece = nil
		b.acc.give()
		b.dev.freeSmall(p, b.off)
		return
	}
	if r := b.imp; r != nil {
		b.dev.do(r.unreg)
		b.dev.putImport(r)
		return
	}
	b.dev.do(func() { b.b.Free() })
	b.acc.give()
}

// Copy is cuMemcpyDtoD on the legacy stream, which waits for every launch
// before it on that stream and on every blocking stream, followed by a
// context synchronise so the bytes have landed when it returns.
func (c *cudaDev) Copy(dst Buf, dstOff int, src Buf, srcOff, n int) error {
	db, ok := dst.(*cudaBuf)
	sb, ok2 := src.(*cudaBuf)
	if !ok || !ok2 || db == nil || sb == nil || db.dev != c || sb.dev != c {
		return fmt.Errorf("backend: cuda: a copy between buffers this device did not allocate")
	}
	if err := copyRange(db.b.Len(), dstOff, sb.b.Len(), srcOff, n, db.b == sb.b); err != nil || n == 0 {
		return err
	}
	r := c.copies.Get().(*cudaCopy)
	*r = cudaCopy{c: c, db: db, sb: sb, dOff: dstOff, sOff: srcOff, n: n, err: errCUDAClosed, fn: r.fn}
	c.do(r.fn)
	err := r.err
	*r = cudaCopy{fn: r.fn}
	c.copies.Put(r)
	return err
}

// CopyList is Copy for every range of cs, under one ownership hop and one
// wait: the context is synchronised once before the list (as Copy does with
// queues open) and once after it, not around each copy.
func (c *cudaDev) CopyList(cs []CopyRange) error {
	for _, r := range cs {
		db, ok := r.Dst.(*cudaBuf)
		sb, ok2 := r.Src.(*cudaBuf)
		if !ok || !ok2 || db == nil || sb == nil || db.dev != c || sb.dev != c {
			return fmt.Errorf("backend: cuda: a copy between buffers this device did not allocate")
		}
		if err := copyRange(db.b.Len(), r.DstOff, sb.b.Len(), r.SrcOff, r.N, db.b == sb.b); err != nil {
			return err
		}
	}
	l := c.copyLists.Get().(*cudaCopyList)
	l.c, l.cs, l.err = c, cs, errCUDAClosed
	c.do(l.fn)
	err := l.err
	l.c, l.cs, l.err = nil, nil, nil
	c.copyLists.Put(l)
	return err
}

// cudaCopyList is CopyList's request, kept like cudaCopy's so a list makes no
// heap object per call.
type cudaCopyList struct {
	c   *cudaDev
	cs  []CopyRange
	err error
	fn  func()
}

func newCudaCopyList() any {
	l := &cudaCopyList{}
	l.fn = l.run
	return l
}

func (l *cudaCopyList) run() {
	c := l.c
	if c.hasQueues() {
		if l.err = c.syncAll(); l.err != nil {
			return
		}
	}
	for _, r := range l.cs {
		if r.N == 0 {
			continue
		}
		if l.err = c.drv.CopyDtoD(r.Dst.(*cudaBuf).b, r.DstOff, r.Src.(*cudaBuf).b, r.SrcOff, r.N); l.err != nil {
			return
		}
	}
	l.err = c.syncAll()
}

// cudaCopy is one Copy's arguments with the function the owner goroutine runs
// for it, made once a request and the requests kept (cudaCopies): a closure
// over Copy's locals was a heap object per copy, and a recurrent block's
// zeroing makes four a block every prompt.
type cudaCopy struct {
	c             *cudaDev
	db, sb        *cudaBuf
	dOff, sOff, n int
	err           error
	fn            func()
}

func newCudaCopy() any {
	r := &cudaCopy{}
	r.fn = r.run
	return r
}

func (r *cudaCopy) run() {
	c := r.c
	// The legacy stream does not wait for a queue's non-blocking stream, so
	// with queues open the copy waits for the whole context first.
	if c.hasQueues() {
		if r.err = c.syncAll(); r.err != nil {
			return
		}
	}
	if r.err = r.c.drv.CopyDtoD(r.db.b, r.dOff, r.sb.b, r.sOff, r.n); r.err == nil {
		r.err = c.syncAll()
	}
}

type cudaKern struct {
	once
	m    *cuda.Module
	dev  *cudaDev
	name string // ir.Kernel.Name, for SetCUDAKernelTiming and checkWidth
	// group is the declared workgroup. CUDA runs the launch's width, so a
	// mismatch computes here and not on Vulkan; checkWidth refuses it on both.
	group [3]int
	// src is the kernel's IR (IRSource); resident and residentErr its
	// co-residency limit when it has a grid barrier (GridLimit).
	src         *ir.Kernel
	resident    int
	grid        bool // src has a grid barrier: decided once at compile, read by every launch
	residentErr error
	// res is what the driver reported for this compile (resOK false where it
	// would not say); see KernelResourcesOf.
	res   KernelResources
	resOK bool
	// ran is set at the first launch, which marks the kernel in the device's
	// ledger as one that ran rather than one compiled and passed over.
	ran atomic.Bool
}

func (k *cudaKern) resources() (KernelResources, bool) { return k.res, k.resOK }

// noteRan is one atomic load a launch; the first launch records it.
func (k *cudaKern) noteRan() {
	if !k.ran.Load() && k.ran.CompareAndSwap(false, true) {
		k.dev.res.ran(k.name)
	}
}

func (k *cudaKern) IR() *ir.Kernel { return k.src }

// Launch synchronises before returning. cuLaunchKernel is asynchronous and the
// Vulkan and Metal arms block, so without this the interface would mean two
// things per backend, and timing a launch would measure only the enqueue.
func (k *cudaKern) Launch(groups, width int, bufs ...Buf) error {
	if err := checkWidth("ptx", k.name, k.group, width); err != nil {
		return err
	}
	if err := checkGrid("ptx", k.name, k.grid, groups, k.resident, k.residentErr); err != nil {
		return err
	}
	cb := make([]*cuda.Buffer, len(bufs))
	for i, b := range bufs {
		cb[i] = b.(*cudaBuf).b
	}
	var err error = errCUDAClosed
	k.dev.do(func() {
		if err = k.m.Launch(groups, width, cb...); err == nil {
			k.noteRan()
			err = k.dev.syncAll()
		}
	})
	return err
}

func (k *cudaKern) Close() {
	k.release(&k.dev.ctr.ownedKernels)
	k.dev.do(func() { k.m.Unload() })
}

func (k *cudaKern) Name() string { return k.name }

// cudaQueue is one non-blocking stream, with the argument array and launch
// record its sessions launch from (cuda.Module's own are shared by every
// caller of the kernel) and the session SessionOn hands out, reused so a call
// allocates nothing.
type cudaQueue struct {
	once
	c    *cudaDev
	st   *cuda.Stream
	mu   sync.Mutex
	args []unsafe.Pointer
	rec  cuda.LaunchRecord
	s    cudaSession
	// prev is the context a Session on the queue found current (Swap).
	prev cuda.CUctx
	// stage is page-locked host memory every copy of this queue goes through,
	// used from the front and reset once the stream has drained. A copy from
	// pageable memory is staged by the driver synchronously, which stalls the
	// other queues' work as well as this one's: two sessions' kernels then run
	// one after another whatever streams they are on.
	stage []byte
	used  int
	// batch is the writes the stream has not been given yet (cuda.Batch),
	// sent ahead of anything else put on it; sendErr is a send that failed at
	// a session's end, where nothing could return it.
	batch   cuda.Batch
	sendErr error
}

// stageMin is a queue's first staging arena: a decode token's writes (the
// position, the descriptors, the embedding row) and its readback fit many
// times over.
const stageMin = 1 << 20

// stageWrites is how many writes of the largest size seen the arena holds
// before it drains.
const stageWrites = 8

// room returns n bytes of the staging arena, draining the stream first when
// they are not free and growing the arena when n is more than all of it.
func (q *cudaQueue) room(n int) ([]byte, error) {
	if q.used+n > len(q.stage) {
		if err := q.send(); err != nil {
			return nil, err
		}
		if err := q.st.Sync(); err != nil {
			return nil, err
		}
		q.used = 0
	}
	if n > len(q.stage) {
		if q.stage != nil {
			q.c.drv.FreeHost(q.stage)
			q.stage = nil
		}
		// Room for stageWrites writes of this size: an arena grown to exactly
		// n is full after one, and every write after it -- the next sheet, or a
		// decode token's few words -- drained the stream first. A hybrid
		// expert cache sending 2.9 MB sheets waited on the card at each.
		b, err := q.c.hostAlloc(max(n*stageWrites, stageMin))
		if err != nil {
			return nil, err
		}
		q.stage = b
	}
	p := q.stage[q.used : q.used+n : q.used+n]
	q.used += n
	return p, nil
}

// write stages p and holds the copy in the batch, sent with the others at the
// stream's next use: a decode token's handful of small writes are then one
// driver call. A write that partly meets one the batch holds sends the batch
// first, since the copies within one run in no order. Inside a capture the
// copy goes on the stream itself, as it would without a batch.
func (q *cudaQueue) write(b *cuda.Buffer, off int, p []byte) error {
	batched := q.c.drv.BatchAvailable() && !q.s.qcap
	if batched && (q.batch.Full() || q.batch.Overlaps(b, off, len(p))) {
		if err := q.send(); err != nil {
			return err
		}
	}
	st, err := q.room(len(p))
	if err != nil {
		return err
	}
	copy(st, p)
	if batched {
		return q.batch.Add(b, off, unsafe.Pointer(&st[0]), len(p))
	}
	q.c.ctr.hostCopies.Add(1)
	return b.WriteAtOn(q.st, off, unsafe.Pointer(&st[0]), len(p))
}

// send gives the stream the writes the batch holds.
func (q *cudaQueue) send() error {
	if err := q.sendErr; err != nil {
		q.sendErr = nil
		return err
	}
	if q.batch.Len() == 0 {
		return nil
	}
	q.c.ctr.hostCopies.Add(1)
	return q.batch.Send(q.st)
}

func (q *cudaQueue) read(b *cuda.Buffer, p []byte) error {
	if err := q.send(); err != nil {
		return err
	}
	st, err := q.room(len(p))
	if err != nil {
		return err
	}
	if err := b.ReadOn(q.st, unsafe.Pointer(&st[0]), len(p)); err != nil {
		return err
	}
	copy(p, st)
	q.used = 0 // ReadOn drained the stream
	return nil
}

func (q *cudaQueue) sync() error {
	if err := q.send(); err != nil {
		return err
	}
	if err := q.st.Sync(); err != nil {
		return err
	}
	q.used = 0
	return nil
}

// NewQueue is a non-blocking stream on this device (backend.Queued).
func (c *cudaDev) NewQueue() (Queue, error) {
	if !c.drv.QueuesAvailable() {
		return nil, fmt.Errorf("backend: cuda: this driver has no non-blocking streams")
	}
	var q *cudaQueue
	c.qmu.Lock()
	if n := len(c.idle); n > 0 && c.queues != nil {
		q, c.idle = c.idle[n-1], c.idle[:n-1]
	}
	c.qmu.Unlock()
	if q == nil {
		var st *cuda.Stream
		var err error = errCUDAClosed
		c.do(func() { st, err = c.d.NewQueue() })
		if err != nil {
			return nil, err
		}
		q = &cudaQueue{c: c, st: st}
	}
	c.ctr.ownedQueues.Add(1)
	c.qmu.Lock()
	if c.queues == nil {
		c.queues = map[*cudaQueue]bool{}
	}
	c.queues[q] = true
	c.qmu.Unlock()
	return q, nil
}

// Close ends the queue after everything queued on it. Its stream, drained,
// and its staging arena go to the device's idle streams for a later
// NewQueue (cudaDev.idle); one that did not drain is destroyed.
func (q *cudaQueue) Close() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.release(&q.c.ctr.ownedQueues)
	c := q.c
	c.qmu.Lock()
	open := c.queues[q]
	delete(c.queues, q)
	c.qmu.Unlock()
	if !open {
		return // the device closed it
	}
	c.do(func() {
		drained := q.st.Sync() == nil
		c.qmu.Lock()
		if drained && c.queues != nil {
			c.idle = append(c.idle, &cudaQueue{c: c, st: q.st, stage: q.stage})
			q.stage = nil
			c.qmu.Unlock()
			return
		}
		c.qmu.Unlock()
		q.st.Destroy()
		if q.stage != nil {
			q.c.drv.FreeHost(q.stage)
			q.stage = nil
		}
	})
}

// SessionOn runs f on the calling thread, the context bound there, its work on
// q's stream. Unlike Session it takes no device-wide lock: sessions on two
// queues run at once, each waiting on its own stream alone.
func (c *cudaDev) SessionOn(q Queue, f func(Session)) {
	cq := q.(*cudaQueue)
	cq.mu.Lock()
	defer cq.mu.Unlock()
	c.life.RLock()
	defer c.life.RUnlock()
	c.qmu.Lock()
	open := c.queues[cq]
	c.qmu.Unlock()
	if !open {
		return
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	tid := threadID()
	c.enterQueue(tid, cq)
	defer c.leaveQueue(tid)
	if err := c.d.Swap(&cq.prev); err != nil {
		return
	}
	defer c.d.Restore(cq.prev)
	cq.s = cudaSession{c: c, q: cq}
	f(&cq.s)
	// Nothing the session wrote waits past it: another thread's syncAll
	// waits for what is on the stream, not for what is held here.
	if err := cq.send(); err != nil {
		cq.sendErr = err
	}
}

// qRef is the queue a thread's Session runs on, and how deep.
type qRef struct {
	q *cudaQueue
	n int
}

func (c *cudaDev) enterQueue(tid int64, q *cudaQueue) {
	c.qmu.Lock()
	if c.queued == nil {
		c.queued = map[int64]qRef{}
	}
	r := c.queued[tid]
	c.queued[tid] = qRef{q, r.n + 1}
	c.qmu.Unlock()
	c.nQueued.Add(1)
}

func (c *cudaDev) leaveQueue(tid int64) {
	c.nQueued.Add(-1)
	c.qmu.Lock()
	if r := c.queued[tid]; r.n <= 1 {
		delete(c.queued, tid)
	} else {
		c.queued[tid] = qRef{r.q, r.n - 1}
	}
	c.qmu.Unlock()
}

// queueOf is the queue the calling thread is running a Session on, or nil.
func (c *cudaDev) queueOf(tid int64) *cudaQueue {
	if tid < 0 || c.nQueued.Load() == 0 {
		return nil
	}
	c.qmu.Lock()
	defer c.qmu.Unlock()
	return c.queued[tid].q
}

// inQueue reports whether tid is running a Session on a queue.
func (c *cudaDev) inQueue(tid int64) bool { return c.queueOf(tid) != nil }

// curQueue is queueOf for the calling thread.
func (c *cudaDev) curQueue() *cudaQueue {
	if c.nQueued.Load() == 0 {
		return nil
	}
	return c.queueOf(threadID())
}

// syncAll is cuCtxSynchronize, held off while any queue is capturing (see
// capturing). A thread inside a queue's Session holds the read side already
// and calls straight through: waiting for itself would never return.
func (c *cudaDev) syncAll() error {
	if q := c.curQueue(); q != nil {
		// The wait covers what is on the streams: the queue's held writes go
		// on its stream first.
		if err := q.send(); err != nil {
			return err
		}
	} else {
		c.capturing.Lock()
		defer c.capturing.Unlock()
	}
	return c.drv.Sync()
}

func (c *cudaDev) hasQueues() bool {
	c.qmu.Lock()
	defer c.qmu.Unlock()
	return len(c.queues) > 0
}

// SetSyncSchedule implements SyncScheduler on the context's owner.
func (c *cudaDev) SetSyncSchedule(m SyncSchedule) error {
	if m > SyncBlock {
		return fmt.Errorf("cuda: no wait schedule %d", m)
	}
	flag := cudaSched(m)
	var err error = errCUDAClosed
	c.do(func() { err = c.d.SetSchedule(flag) })
	return err
}

// cudaSched is m's context flag.
func cudaSched(m SyncSchedule) uint32 {
	return [...]uint32{cuda.SchedAuto, cuda.SchedSpin, cuda.SchedYield, cuda.SchedBlocking}[min(m, SyncBlock)]
}

// cudaLane is Lane: a non-blocking stream of its own and the event Wait
// polls. Its calls go straight to the driver, never through do: a session
// holding the device waits on what it queues.
type cudaLane struct {
	c    *cudaDev
	st   *cuda.Stream
	mark *cuda.Event
	// tid is the thread Bind bound, -1 for none.
	tid int64
}

// inLane says thread tid drives a lane: its context is current there, and a
// device call it makes -- a frame it registers as a fill reads it -- runs
// straight through rather than waiting for a session that waits on the lane.
func (c *cudaDev) inLane(tid int64) bool {
	if c.nLane.Load() == 0 {
		return false
	}
	c.qmu.Lock()
	defer c.qmu.Unlock()
	return c.laneOn[tid]
}

// NewLane implements Laner.
func (c *cudaDev) NewLane() (Lane, error) {
	l := &cudaLane{c: c, tid: -1}
	var err error = errCUDAClosed
	c.do(func() {
		if l.st, err = c.d.NewQueue(); err != nil {
			return
		}
		if l.mark, err = c.drv.NewMark(); err != nil {
			l.st.Destroy()
		}
	})
	if err != nil {
		return nil, err
	}
	c.qmu.Lock()
	defer c.qmu.Unlock()
	if c.lanes == nil {
		c.lanes = map[*cudaLane]bool{}
	}
	c.lanes[l] = true
	return l, nil
}

func (l *cudaLane) Bind() error {
	var prev cuda.CUctx
	if err := l.c.d.Swap(&prev); err != nil {
		return err
	}
	tid := threadID()
	if tid < 0 {
		return nil
	}
	l.c.qmu.Lock()
	defer l.c.qmu.Unlock()
	if l.c.laneOn == nil {
		l.c.laneOn = map[int64]bool{}
	}
	l.c.laneOn[tid], l.tid = true, tid
	l.c.nLane.Add(1)
	return nil
}

func (l *cudaLane) WriteAt(b Buf, off int, p []byte) error {
	if len(p) == 0 {
		return nil
	}
	l.c.ctr.hostCopies.Add(1)
	return b.(*cudaBuf).b.WriteAtOn(l.st, off, unsafe.Pointer(&p[0]), len(p))
}

func (l *cudaLane) Wait(bound time.Duration) error {
	if err := l.mark.Record(l.st); err != nil {
		return err
	}
	t0 := time.Now()
	for !l.mark.Done() {
		if time.Since(t0) > bound {
			return fmt.Errorf("cuda: a lane's copies did not land within %v", bound)
		}
	}
	return nil
}

func (l *cudaLane) Close() {
	l.c.qmu.Lock()
	held := l.c.lanes[l]
	delete(l.c.lanes, l)
	if l.tid >= 0 && l.c.laneOn[l.tid] {
		delete(l.c.laneOn, l.tid)
		l.c.nLane.Add(-1)
	}
	l.c.qmu.Unlock()
	if held {
		l.c.do(l.free)
	}
}

// free destroys the lane's stream and event, on a thread with the context
// current.
func (l *cudaLane) free() {
	l.st.Destroy()
	l.mark.Destroy()
}
