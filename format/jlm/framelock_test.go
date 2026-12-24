package jlm_test

import (
	"bytes"
	"path/filepath"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// fakeLocker is a FrameLocker that records what is registered, and whether
// a registration's memory still held the page's bytes when it was undone.
type fakeLocker struct {
	mu      sync.Mutex
	regs    map[int][]byte
	want    map[int][]byte
	locks   int
	stale   []int
	refuse  bool
	doubles int
}

func (l *fakeLocker) LockFrame(p int, b []byte) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.refuse {
		return false
	}
	if _, ok := l.regs[p]; ok {
		l.doubles++
		return false
	}
	l.regs[p] = b
	l.locks++
	return true
}

func (l *fakeLocker) UnlockFrame(p int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	b, ok := l.regs[p]
	if !ok {
		return
	}
	// A registration pins the physical pages: memory dropped under it would
	// read back as zeros here.
	if w := l.want[p]; w != nil && !bytes.Equal(b[:len(w)], w) {
		l.stale = append(l.stale, p)
	}
	delete(l.regs, p)
}

func (l *fakeLocker) Due() {}

func (l *fakeLocker) registered() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.regs)
}

// TestFramesLockTheirExpertPages: frames page-locking their expert pages for
// a device (jlm.Frames.LockExperts) register each page of the range once
// while it is resident: the resident pages when they are asked, on the
// locker (RunLocks), and each page placed after on the device about to send
// it (Locked), never on the locker; an evicted page is unregistered (RunLocks) before its
// memory goes, and one placed again before that is locked as it is, with no
// second registration; a refused registration leaves the page unlocked and
// readable; UnlockExperts undoes every one. Every page reads the file's
// bytes throughout.
//
// VIOLATION SIGNATURE. Memory dropped at eviction under its registration
// (the frames' memory given back before RunLocks): the registration undone
// holds zeros, not the page (stale), and a page placed again is registered
// twice.
func TestFramesLockTheirExpertPages(t *testing.T) {
	src, _ := mixedExpertSource(t)
	dst := filepath.Join(t.TempDir(), "m.jlm")
	h, err := jlm.Write(dst, src, jlm.Fingerprint{Host: "t"})
	if err != nil {
		t.Fatal(err)
	}
	c, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ref, err := jlm.NewFrames(c)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	e0 := c.FirstExpertPage(0)
	if e0 < 0 || h.NExpPages < 3 {
		t.Fatalf("the fixture's block 0 has no expert pages (first %d, %d in all)", e0, h.NExpPages)
	}
	l := &fakeLocker{regs: map[int][]byte{}, want: map[int][]byte{}}
	for p := e0; p < e0+3; p++ {
		if err := ref.EnsurePage(p); err != nil {
			t.Fatal(err)
		}
		l.want[p] = bytes.Clone(ref.Page(p))
	}
	// The budget covers the always-resident dense region too, so room for
	// two expert pages is that region and two of them (Frames.pageShare).
	fr, err := jlm.NewFrames(c, jlm.Budget(h.DenseLen+2*h.ExpPageSize))
	if err != nil {
		t.Fatal(err)
	}
	defer fr.Close()
	check := func(what string, p int) {
		t.Helper()
		if !bytes.Equal(fr.Page(p), l.want[p]) {
			t.Fatalf("%s: expert page %d does not read the file's bytes", what, p)
		}
	}
	if err := fr.EnsurePage(e0); err != nil {
		t.Fatal(err)
	}
	if added, ok := fr.LockExperts(l, e0, e0+3); !ok || added != 3 {
		t.Fatal("the frames took no locker: the fixture's expert pages are not in the reservation, and this gate proves nothing")
	}
	if _, queued, _ := fr.LockStats(); queued != 1 {
		t.Fatalf("%d pages queued to lock with one resident", queued)
	}
	fr.RunLocks()
	if l.registered() != 1 || !fr.Locked(fr.Page(e0)) {
		t.Fatalf("the resident page: %d registered, locked %v", l.registered(), fr.Locked(fr.Page(e0)))
	}
	// Placed after: the device locks it itself before a send.
	if err := fr.EnsurePage(e0 + 1); err != nil {
		t.Fatal(err)
	}
	if !fr.Locked(fr.Page(e0 + 1)[8:16]) {
		t.Fatal("a page placed after was not locked on the caller")
	}
	fr.RunLocks()
	if l.registered() != 2 || l.locks != 2 {
		t.Fatalf("%d registered over %d registrations, want 2 and 2", l.registered(), l.locks)
	}
	check("locked", e0+1)
	// The third evicts the least recently used, e0: unlocked by RunLocks,
	// its memory held until then.
	if err := fr.EnsurePage(e0 + 2); err != nil {
		t.Fatal(err)
	}
	if fr.Resident(e0) {
		t.Fatal("a budget of two expert pages kept three")
	}
	if l.registered() != 2 {
		t.Fatalf("%d registered before RunLocks ran, want 2: the eviction undid a registration on the reader", l.registered())
	}
	fr.RunLocks()
	if _, ok := l.regs[e0]; ok || l.registered() != 1 {
		t.Fatalf("after RunLocks: page %d still registered %v, %d registered (want 1: the page placed is the sender's to lock)", e0, ok, l.registered())
	}
	if !fr.Locked(fr.Page(e0+2)) || l.registered() != 2 {
		t.Fatalf("page %d placed: locked on the caller %v, %d registered", e0+2, fr.Locked(fr.Page(e0+2)), l.registered())
	}
	check("placed", e0+2)
	// Evicted and placed again before RunLocks: the same memory, locked as
	// it is.
	locks := l.locks
	if err := fr.EnsurePage(e0); err != nil {
		t.Fatal(err)
	}
	evicted := e0 + 1
	if fr.Resident(evicted) {
		evicted = e0 + 2
	}
	if err := fr.EnsurePage(evicted); err != nil {
		t.Fatal(err)
	}
	fr.RunLocks()
	if !fr.Locked(fr.Page(evicted)) || l.locks != locks || l.doubles != 0 {
		t.Fatalf("a page placed again before its unlock: locked %v, %d registrations (want 0), %d refused as doubles",
			fr.Locked(fr.Page(evicted)), l.locks-locks, l.doubles)
	}
	// A page placed is left to the device that sends it: RunLocks did not
	// register e0, and the send does.
	if !fr.Locked(fr.Page(e0)) || l.locks != locks+1 {
		t.Fatalf("page %d placed: locked on the caller %v, %d registrations (want 1)", e0, fr.Locked(fr.Page(e0)), l.locks-locks)
	}
	check("placed again", evicted)
	check("placed", e0)
	// A refused registration: the page reads, unlocked.
	l.mu.Lock()
	l.refuse = true
	l.mu.Unlock()
	for p := e0; p < e0+3; p++ {
		if err := fr.EnsurePage(p); err != nil {
			t.Fatal(err)
		}
		fr.Locked(fr.Page(p))
		check("refused", p)
		fr.RunLocks()
	}
	if _, _, refused := fr.LockStats(); refused == 0 {
		t.Fatal("no registration was refused: the refusal arm did not run")
	}
	fr.UnlockExperts(l)
	if l.registered() != 0 || len(l.stale) != 0 {
		t.Fatalf("after UnlockExperts: %d still registered, pages %v unregistered over memory that no longer held them", l.registered(), l.stale)
	}
	if locked, queued, _ := fr.LockStats(); locked != 0 || queued != 0 || fr.LockOn() {
		t.Fatalf("after UnlockExperts: %d locked, %d queued, locker on %v", locked, queued, fr.LockOn())
	}
}
