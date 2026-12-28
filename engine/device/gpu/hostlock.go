package gpu

import (
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/jlm"
)

// A card streaming its experts out of the host's frames sends each sheet
// from the frame it lies in, where that frame is page-locked: the host's
// expert pages of the blocks it streams are registered with the card's
// backend while resident (jlm.Frames.LockExperts), so a miss is one
// transfer and no copy. The registration is the backend's import of host
// memory (backend.HostImport; on CUDA cuMemHostRegister with
// CU_MEMHOSTREGISTER_PORTABLE, which the CUDA driver API documents as
// pinned for every context, so one registration serves every card of the
// host). Unregistering waits for the card, so the queues run on a goroutine
// of their own (hostLocker.run) that no reader and no fill waits for, and
// never while a token waits behind a page gate (cardWaits): the card would
// wait for a fill whose calls into it wait behind the unregistration, until
// the gate's bound faults the token. A fill about to send a page still
// queued registers it itself (jlm.Frames.Locked), on its session, where the
// call into the card waits for nothing.

// hostLocker registers one host frames' expert pages with one card
// (jlm.FrameLocker).
type hostLocker struct {
	imp   backend.HostImport
	align int
	fr    *jlm.Frames
	// regs is each page's registration, nil where it has none. Only run and
	// stop touch it, one at a time.
	regs []backend.Buf
	size []int
	due  chan struct{}
	quit chan struct{}
	done sync.WaitGroup
	// bytes is what is registered now.
	bytes atomic.Int64
	// quiet is the card's cardWaits, held while the queues run.
	quiet *sync.Mutex
}

// lockHost has the host's frames fr page-locked for this card over expert
// pages [lo, hi), where its backend registers host memory and the card's
// memory is not the host's (a unified device's sends are host to host:
// SUBTRACT, DO NOT ADD). Callers hold g.mu.
func (g *devTier) lockHost(fr *jlm.Frames, lo, hi int) {
	if fr == nil || lo >= hi || g.StreamNoPin || g.StreamPageableFrames || unified(g.dev) {
		return
	}
	if _, ok := g.dev.(backend.HostPinner); !ok {
		return
	}
	imp, ok := g.dev.(backend.HostImport)
	if !ok || imp.ImportAlign() <= 0 {
		return
	}
	g.framesMu.Lock()
	defer g.framesMu.Unlock()
	if h := g.frames.locks[fr]; h != nil {
		if added, ok := fr.LockExperts(h, lo, hi); ok {
			imp.Reserve(added)
		}
		return
	}
	n := fr.File().NPages()
	h := &hostLocker{imp: imp, align: imp.ImportAlign(), fr: fr, regs: make([]backend.Buf, n), size: make([]int, n),
		due: make(chan struct{}, 1), quit: make(chan struct{}), quiet: &g.cardWaits}
	h.done.Add(1)
	go h.run()
	// Frames another card locks already are page-locked for this one too.
	added, ok := fr.LockExperts(h, lo, hi)
	if !ok {
		h.stop()
		return
	}
	// A registration made as a page is paged in takes one of these.
	imp.Reserve(added)
	if g.frames.locks == nil {
		g.frames.locks = map[*jlm.Frames]*hostLocker{}
	}
	g.frames.locks[fr] = h
}

// hostLocked is the host memory this card has registered now.
func (g *devTier) hostLocked() int64 {
	g.framesMu.Lock()
	defer g.framesMu.Unlock()
	var n int64
	for _, h := range g.frames.locks {
		n += h.bytes.Load()
	}
	return n
}

func (h *hostLocker) run() {
	defer h.done.Done()
	for {
		select {
		case <-h.quit:
			return
		case <-h.due:
			h.quiet.Lock()
			h.fr.RunLocks()
			h.quiet.Unlock()
		}
	}
}

// stop ends the locker's goroutine and unregisters every page it
// registered.
func (h *hostLocker) stop() {
	close(h.quit)
	h.done.Wait()
	h.fr.UnlockExperts(h)
}

func (h *hostLocker) Due() {
	select {
	case h.due <- struct{}{}:
	default:
	}
}

func (h *hostLocker) LockFrame(p int, b []byte) bool {
	if p < 0 || p >= len(h.regs) || h.regs[p] != nil || len(b) == 0 || len(b)%h.align != 0 ||
		uintptr(unsafe.Pointer(unsafe.SliceData(b)))%uintptr(h.align) != 0 {
		return false
	}
	buf, err := h.imp.Import(unsafe.Pointer(unsafe.SliceData(b)), len(b))
	if err != nil {
		return false
	}
	h.regs[p], h.size[p] = buf, len(b)
	h.bytes.Add(int64(len(b)))
	return true
}

func (h *hostLocker) UnlockFrame(p int) {
	if p < 0 || p >= len(h.regs) || h.regs[p] == nil {
		return
	}
	h.regs[p].Free()
	h.regs[p] = nil
	h.bytes.Add(-int64(h.size[p]))
}
