package jlm

import (
	"sync"
	"unsafe"
)

// A device that sends expert pages out of the host's frames -- a card
// uploading the experts it streams -- sends at the link's rate only from
// page-locked memory; out of a pageable frame each sheet is copied into
// page-locked staging first. LockExperts has the expert pages of a range
// page-locked while they are resident, by the device's own registration of
// host memory (FrameLocker), so the device sends a sheet from the frame it
// lies in (Locked). A page placed is queued to be locked and a locked page
// evicted is queued to be unlocked, its memory going back to the system only
// once it is: a registration pins the physical pages, and memory dropped
// under it would leave the device reading pages the frame no longer has.
// The locker runs the queues (RunLocks) where waiting for the device stalls
// no reader; a device about to send a page still queued registers it itself
// (Locked), where it can call into itself without waiting.

// FrameLocker page-locks the frames' memory for a device. LockFrame
// registers page p's frame b and reports whether it did; UnlockFrame
// unregisters page p's, and does nothing for a page it did not register. Due
// says there is work queued for RunLocks: it is called with the frames' lock
// held and must not block.
type FrameLocker interface {
	LockFrame(p int, b []byte) bool
	UnlockFrame(p int)
	Due()
}

// A page's lock state.
const (
	lockNone      uint8 = iota
	lockQueued          // to be locked
	lockBusy            // being locked
	lockBusyGone        // evicted while being locked: to be unlocked once it is
	lockHeld            // locked
	lockDropping        // evicted while locked: queued to be unlocked, then its memory dropped
	lockUnlocking       // being unlocked
)

// lockCore is the frames' page locking. Guarded by mu, but lockRun.
type lockCore struct {
	locker FrameLocker
	// lockWant marks the pages to lock, lockSt each page's state.
	lockWant []bool
	lockSt   []uint8
	// lockQ and unlockQ are the pages queued, and lockQs and unlockQs the
	// arrays RunLocks last emptied, for the next queue.
	lockQ, unlockQ   []int
	lockQs, unlockQs []int
	// lockedN is the pages locked, lockFails the registrations refused.
	lockedN, lockFails int
	// lockRun is held by the one RunLocks running.
	lockRun sync.Mutex
}

// LockExperts has expert pages [lo, hi) page-locked by l while they are
// resident, from the pages resident now on, and reports whether l locks
// these frames: only where the expert pages lie in the host's reservation
// (exparena.go), and one locker at a time; added is how many of the pages
// were not wanted locked before.
func (f *Frames) LockExperts(l FrameLocker, lo, hi int) (added int, ok bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed || l == nil || f.locker != nil && f.locker != l {
		return 0, false
	}
	lo, hi = max(lo, 0), min(hi, len(f.pages))
	if f.exp == nil && !f.expNone && lo < hi {
		if _, err := f.expFrame(lo, 0); err != nil {
			return 0, false
		}
	}
	if f.exp == nil {
		return 0, false
	}
	if f.lockSt == nil {
		n := len(f.pages)
		f.lockWant, f.lockSt = make([]bool, n), make([]uint8, n)
		f.lockQ, f.unlockQ = make([]int, 0, n), make([]int, 0, n)
		f.lockQs, f.unlockQs = make([]int, 0, n), make([]int, 0, n)
	}
	f.locker = l
	queued := false
	for p := lo; p < hi; p++ {
		if !f.file.expertPage(p) {
			continue
		}
		if !f.lockWant[p] {
			f.lockWant[p] = true
			added++
		}
		if f.pages[p] != nil && f.inExp(f.pages[p]) && f.lockSt[p] == lockNone {
			f.lockSt[p] = lockQueued
			f.lockQ = append(f.lockQ, p)
			queued = true
		}
	}
	if queued {
		l.Due()
	}
	return added, true
}

// UnlockExperts unlocks every page l locked and stops locking: the device
// goes. It waits for a RunLocks under way.
func (f *Frames) UnlockExperts(l FrameLocker) {
	if l == nil {
		return
	}
	f.lockRun.Lock()
	defer f.lockRun.Unlock()
	f.mu.Lock()
	if f.locker != l {
		f.mu.Unlock()
		return
	}
	f.locker = nil
	var ps []int
	for p, st := range f.lockSt {
		if st != lockNone {
			ps = append(ps, p)
		}
	}
	clear(f.lockWant)
	f.lockQ, f.unlockQ = f.lockQ[:0], f.unlockQ[:0]
	f.mu.Unlock()
	for _, p := range ps {
		l.UnlockFrame(p)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, p := range ps {
		if (f.lockSt[p] == lockDropping || f.lockSt[p] == lockBusyGone) && f.pages[p] == nil {
			f.dropSlot(p)
		}
		f.lockSt[p] = lockNone
	}
	f.lockedN = 0
}

// RunLocks runs the queues: the pages evicted unlocked and their memory
// dropped, then the pages placed locked. The locker calls it where nothing
// waits for it.
func (f *Frames) RunLocks() {
	f.lockRun.Lock()
	defer f.lockRun.Unlock()
	for {
		f.mu.Lock()
		l, uq, lq := f.locker, f.unlockQ, f.lockQ
		if l == nil || len(uq) == 0 && len(lq) == 0 {
			f.mu.Unlock()
			return
		}
		f.unlockQ, f.lockQ = f.unlockQs[:0], f.lockQs[:0]
		// A page placed again before its unlock ran kept its memory, and its
		// registration with it (lockPlaced): it is not unlocked.
		n := 0
		for _, p := range uq {
			if f.lockSt[p] == lockDropping {
				f.lockSt[p] = lockUnlocking
				uq[n] = p
				n++
			}
		}
		f.mu.Unlock()
		for _, p := range uq[:n] {
			l.UnlockFrame(p)
		}
		f.mu.Lock()
		for _, p := range uq[:n] {
			f.lockSt[p] = lockNone
			switch {
			case f.pages[p] == nil:
				f.dropSlot(p)
			case f.lockWant[p]:
				// Placed again while it was being unlocked, into the memory
				// it had: locked again as any page placed.
				f.lockSt[p] = lockQueued
			}
		}
		f.mu.Unlock()
		for _, p := range lq {
			f.mu.Lock()
			b := f.claimLock(p)
			f.mu.Unlock()
			if b != nil {
				f.landLock(p, l.LockFrame(p, b))
			}
		}
		f.mu.Lock()
		f.unlockQs, f.lockQs = uq[:0], lq[:0]
		f.mu.Unlock()
	}
}

// Locked reports whether p lies wholly in an expert page's frame that is
// page-locked, locking the page first, on the caller, where it is queued to
// be: the caller is the device, about to send p, and holds the page (Hold,
// Sheet), which keeps the answer true until it lets go.
func (f *Frames) Locked(p []byte) bool {
	if len(p) == 0 {
		return false
	}
	f.mu.Lock()
	if f.lockSt == nil || !f.inExp(p) {
		f.mu.Unlock()
		return false
	}
	pg, slot := f.expPageAt(p)
	if pg < 0 || uintptr(unsafe.Pointer(unsafe.SliceData(p)))+uintptr(len(p)) > slot+uintptr(f.file.H.ExpPageSize) {
		f.mu.Unlock()
		return false
	}
	var b []byte
	l := f.locker
	if f.lockSt[pg] == lockQueued && l != nil {
		b = f.claimLock(pg)
	}
	held := f.lockSt[pg] == lockHeld
	f.mu.Unlock()
	if b == nil {
		return held
	}
	return f.landLock(pg, l.LockFrame(pg, b))
}

// claimLock is page p's frame to lock, marked being locked, where the page
// is queued and resident; nil otherwise. Callers hold f.mu.
func (f *Frames) claimLock(p int) []byte {
	if f.lockSt[p] != lockQueued || f.pages[p] == nil || f.exp == nil {
		return nil
	}
	f.lockSt[p] = lockBusy
	return f.lockSlot(p)
}

// landLock records page p's registration and reports whether the page is
// locked now. A page evicted while it was being registered kept its memory
// (lockDropped): placed again, it is locked as it is; else the registration
// is queued to be undone and the memory dropped after it.
func (f *Frames) landLock(p int, ok bool) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.lockSt[p] == lockBusyGone {
		switch {
		case ok && f.pages[p] != nil:
			f.lockSt[p] = lockHeld
			f.lockedN++
			return true
		case ok:
			f.lockSt[p] = lockDropping
			f.unlockQ = append(f.unlockQ, p)
			if f.locker != nil {
				f.locker.Due()
			}
		case f.pages[p] == nil:
			f.lockSt[p] = lockNone
			f.dropSlot(p)
		default:
			f.lockSt[p] = lockNone
			f.lockPlaced(p)
		}
		return false
	}
	if f.lockSt[p] != lockBusy {
		return false
	}
	if ok {
		f.lockSt[p] = lockHeld
		f.lockedN++
	} else {
		f.lockSt[p] = lockNone
		f.lockFails++
	}
	return ok
}

// LockOn reports whether a locker page-locks these frames' expert pages.
func (f *Frames) LockOn() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.locker != nil
}

// LockStats is the pages locked now, the pages queued to be locked or
// unlocked, and the registrations the locker refused.
func (f *Frames) LockStats() (locked, queued, refused int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.lockedN, len(f.lockQ) + len(f.unlockQ), f.lockFails
}

// lockPlaced queues page p, placed in its frame, to be locked where it is
// wanted. The locker does not take it: a page placed is locked by the
// device that sends it (Locked), so a fill never finds it half registered
// by the locker, and a page nothing sends is never registered. A page
// evicted while locked and placed again before its unlock ran is in the
// memory it had, still registered: locked again as it is. Callers hold
// f.mu.
func (f *Frames) lockPlaced(p int) {
	if f.locker == nil || !f.lockWant[p] {
		return
	}
	switch f.lockSt[p] {
	case lockDropping:
		f.lockSt[p] = lockHeld
		f.lockedN++
		return
	case lockNone:
	default:
		return
	}
	f.lockSt[p] = lockQueued
}

// lockDropped reports whether expert frame b, evicted, is locked or being
// locked: its memory then stays until it is unlocked (RunLocks), which this
// queues. A page only queued is not locked, and leaves the queue. Callers
// hold f.mu.
func (f *Frames) lockDropped(b []byte) bool {
	if f.lockSt == nil {
		return false
	}
	p, _ := f.expPageAt(b)
	if p < 0 {
		return false
	}
	switch f.lockSt[p] {
	case lockNone:
		return false
	case lockQueued:
		f.lockSt[p] = lockNone
		return false
	case lockHeld:
		f.lockedN--
	case lockBusy:
		// Its registration lands as lockDropping and queues the unlock
		// (landLock).
		f.lockSt[p] = lockBusyGone
		return true
	default:
		return true
	}
	f.lockSt[p] = lockDropping
	if f.locker == nil {
		return true
	}
	f.unlockQ = append(f.unlockQ, p)
	f.locker.Due()
	return true
}

// expPageAt is the expert page whose slot of the reservation b starts in,
// and that slot's address; -1 for none. Callers hold f.mu.
func (f *Frames) expPageAt(b []byte) (int, uintptr) {
	ps := uintptr(f.file.H.ExpPageSize)
	if ps == 0 || f.exp == nil {
		return -1, 0
	}
	base := uintptr(unsafe.Pointer(unsafe.SliceData(f.exp)))
	x := int((uintptr(unsafe.Pointer(unsafe.SliceData(b))) - base) / ps)
	p := x + int(f.file.H.NBlocks) + int(f.file.H.NRunBlocks)
	if p >= len(f.pages) {
		return -1, 0
	}
	return p, base + uintptr(x)*ps
}

// lockSlot is page p's frame as it is locked: its bytes in the reservation,
// in whole host pages. Callers hold f.mu.
func (f *Frames) lockSlot(p int) []byte {
	at := uint64(p-int(f.file.H.NBlocks)-int(f.file.H.NRunBlocks)) * f.file.H.ExpPageSize
	_, size := f.file.pageAt(p)
	n := min((size+Align-1)/Align*Align, f.file.H.ExpPageSize)
	return f.exp[at : at+n : at+n]
}

// dropSlot gives page p's frame, evicted and unlocked, back to the system.
// Callers hold f.mu.
func (f *Frames) dropSlot(p int) {
	if f.exp != nil {
		f.expCom.Drop(f.lockSlot(p))
	}
}
