package jlm

import "testing"

// newFake is frames over a File with no file behind it, so these gates need
// no container on disk: n pages of page bytes, then m of page2. fakeIn is
// EnsurePage's residency half with the read left out.
func newFake(n, page, m, page2 uint64) *Frames {
	f := &Frames{frameCore: &frameCore{file: &File{H: &Header{NBlocks: uint32(n + m), DataOff: 1 << 20}}}, bit: 1}
	f.views = []*Frames{f}
	off := f.file.H.DataOff
	for i := range n + m {
		size := page
		if i >= n {
			size = page2
		}
		f.file.pages = append(f.file.pages, pageEntry{off, size})
		off += size
	}
	f.pages = make([][]byte, int(n)+int(m))
	f.holders = make([]uint64, len(f.pages))
	f.free = map[uint64][][]byte{}
	f.recent = -1
	return f
}

func (f *Frames) fakeIn(i int, mark byte) {
	if f.pages[i] != nil {
		if f.holders[i]&f.bit == 0 {
			f.makeRoom(i, uint64(cap(f.pages[i])))
			f.retain(i)
		}
		f.recent = i
		return
	}
	_, size := f.file.pageAt(i)
	f.makeRoom(i, f.frameFor(i, size))
	b := f.take(size, f.frameFor(i, size))
	b[0] = mark
	f.pages[i], f.recent = b, i
	f.resident += uint64(cap(b))
	f.retain(i)
}

// TestBudgetReusesItsBuffers is a memory gate. A page can be over a gigabyte,
// so a page-in that evicts must land in the evicted page's frame rather than a
// fresh one: a fresh frame costs its page faults, and on the heap a dropped one
// was garbage the collector need not reclaim promptly. Under a budget of four
// pages, faulting eight blocks in turn must reuse the first four frames, and
// ReleasePages, which drops every page, must give every frame back.
func TestBudgetReusesItsBuffers(t *testing.T) {
	const page = 4096
	f := newFake(8, page, 0, Align)
	f.SetBudget(4 * page)
	first := map[*byte]bool{}
	for i := 0; i < 4; i++ {
		f.fakeIn(i, byte(i+1))
		first[&f.pages[i][0]] = true
	}
	for i := 4; i < 8; i++ {
		f.fakeIn(i, byte(i+1))
		if !first[&f.pages[i][0]] {
			t.Errorf("block %d got a new frame where an evicted one was free: %d bytes REALLOCATED", i, page)
		}
	}
	f.ReleasePages()
	if r, fb := f.ResidentBytes(), f.FreeBytes(); r != 0 || fb != 0 {
		t.Fatalf("ReleasePages left %d bytes resident and %d free", r, fb)
	}
}

// And the free list must not hand a small page's frame to a large page: a
// pool that ignored size would return a short buffer, a bounds panic at best.
// Under a budget below the pages a small page takes its size class's frame
// (frameFor), so the budget holds two of those.
func TestBudgetKeepsTheTwoPageSizesApart(t *testing.T) {
	const large, small = 8192, 4096
	f := newFake(4, large, 3, small)
	f.SetBudget(2 * large)

	f.fakeIn(0, 1) // a large page
	f.fakeIn(4, 2) // a small page
	if n := len(f.pages[0]); uint64(n) != large {
		t.Fatalf("block 0 got a %d-byte page, want %d", n, large)
	}
	if n := len(f.pages[4]); uint64(n) != small {
		t.Fatalf("block 4 got a %d-byte page, want %d", n, small)
	}
	// Evict both, then fault them in the opposite order: if the free list were
	// keyed by anything but size, the large page would come back short.
	f.ReleasePages()
	f.fakeIn(4, 3)
	f.fakeIn(1, 4)
	if n := len(f.pages[1]); uint64(n) != large {
		t.Fatalf("block 1 came back %d bytes, want %d -- the free list handed "+
			"back a small buffer", n, large)
	}
	if n := len(f.pages[4]); uint64(n) != small {
		t.Fatalf("block 4 came back %d bytes, want %d", n, small)
	}
}

// TestBudgetKeepsResidency is the gate on "why is it reading a block that is
// already in memory".
//
// Re-budgeting must not nil every page: with the budget set twice on a
// normal load a model would be read in, thrown away, and read again by the
// first token. Widening must be free and narrowing must evict exactly the excess.
func TestBudgetKeepsResidency(t *testing.T) {
	const blocks, page = 8, 4096
	f := newFake(blocks, page, 0, Align)
	f.SetBudget(blocks * page)
	for i := 0; i < 4; i++ {
		f.fakeIn(i, byte(i+1))
	}

	f.SetBudget(blocks * page) // same budget: nothing should be evicted
	for i := 0; i < 4; i++ {
		if !f.Resident(i) {
			t.Errorf("block %d stopped being resident across an identical re-budget", i)
		}
		if f.pages[i] == nil || f.pages[i][0] != byte(i+1) {
			t.Errorf("block %d lost its contents across an identical re-budget", i)
		}
	}

	// Widening is free too -- and it is what a picture input's Release hands back.
	f.SetBudget(blocks * page * 2)
	for i := 0; i < 4; i++ {
		if !f.Resident(i) {
			t.Errorf("block %d was evicted by WIDENING the budget", i)
		}
	}

	// A page-in with room to spare must not evict anything.
	f.fakeIn(4, 5)
	for i := 0; i < 4; i++ {
		if !f.Resident(i) {
			t.Fatalf("block %d was evicted to serve a page-in that had room", i)
		}
	}

	// Narrowing past the resident set does evict, which is the ask.
	f.SetBudget(2 * page)
	if f.ResidentBytes() > 2*page {
		t.Errorf("%d bytes resident under a %d-byte budget", f.ResidentBytes(), 2*page)
	}
	if n := f.ResidentPages(); n > 2 {
		t.Errorf("%d pages resident under a 2-page budget", n)
	}
}

// A budget below one page still serves the page: it is a configuration error
// the caller cannot recover from mid-token, and thrashing one page is better
// than failing a read.
func TestBudgetBelowOnePageStillServesIt(t *testing.T) {
	const page = 4096
	f := newFake(4, page, 0, Align)
	f.SetBudget(page / 2)
	f.fakeIn(0, 1)
	if !f.Resident(0) {
		t.Fatal("a budget below one page served no page at all")
	}
}

// TestASqueezedBudgetComesBackToItsFrames: a budget squeezed below its pages
// and given back, cycle after cycle, with pages of two sizes paging through
// while it is squeezed, holds every page in a frame of its own size once they
// all fit again, and its frames where the first cycle left them. The
// violation is the slack a squeezed budget lends a page (a free frame up to a
// quarter larger, take) staying once the budget holds every page: the larger
// page maps a fresh frame and the frames creep up.
func TestASqueezedBudgetComesBackToItsFrames(t *testing.T) {
	const small, large = 32 * Align, 36 * Align
	for _, sizes := range [][]uint64{
		{large, small, small, large, small, large, small, small},
		{small, large, small, small, large, small, large, large},
		{small, small, small, large, large, small, large, small, small, large, small},
	} {
		f := newFake(uint64(len(sizes)), large, 0, Align)
		f.file.extent = sizes
		var total uint64
		for _, s := range sizes {
			total += s
		}
		round := func() {
			for i := range sizes {
				f.fakeIn(i, byte(i+1))
				if f.pages[i][0] != byte(i+1) {
					t.Fatalf("block %d reads %d", i, f.pages[i][0])
				}
			}
		}
		// Asked for twice the pages, as an instance's quota is well above
		// its model; squeezed to five eighths of them.
		f.SetBudget(2 * total)
		round()
		var base uint64
		for cycle := 0; cycle < 4; cycle++ {
			f.SetBudget(total * 5 / 8)
			round()
			round()
			round()
			f.SetBudget(2 * total)
			round()
			round()
			r, fb := f.ResidentBytes(), f.FreeBytes()
			t.Logf("%d pages, cycle %d: %d bytes resident and %d free for %d of pages, %d fresh frames", len(sizes), cycle, r, fb, total, f.FreshFrames())
			if r != total {
				t.Errorf("%d pages, cycle %d: %d bytes resident for %d of pages", len(sizes), cycle, r, total)
			}
			if cycle == 0 {
				base = r + fb
				continue
			}
			if r+fb != base {
				t.Errorf("%d pages, cycle %d: %d bytes of frames, %d after the first cycle", len(sizes), cycle, r+fb, base)
			}
		}
	}
}
