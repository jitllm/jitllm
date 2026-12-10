package jlm

import "testing"

// TestADroppedPageIsNotAnEviction: a page given up with the budget's room to
// keep it -- a block a device holds a copy of (DropPage), a view let go
// (Release) -- is counted dropped, and only a page the budget made room by is
// an eviction. A budget that holds every page reports no eviction however
// many blocks went to a card.
//
// VIOLATION SIGNATURE. Counting every frame given back as an eviction
// reports evictions under a budget that holds the model.
func TestADroppedPageIsNotAnEviction(t *testing.T) {
	const blocks, page = 6, 4096
	f := newFake(blocks, page, 0, Align)
	f.SetBudget(blocks * page)
	for i := range 4 {
		f.fakeIn(i, byte(i+1))
	}
	f.DropPage(0)
	f.DropPage(1)
	if _, out := f.Faults(); out != 0 || f.Dropped() != 2 {
		t.Fatalf("two pages dropped under a budget that holds them: %d eviction(s), %d dropped, want 0 and 2", out, f.Dropped())
	}
	// Past the budget: the pages that go to make room are evictions.
	f.SetBudget(2 * page)
	f.fakeIn(4, 5)
	f.fakeIn(5, 6)
	_, out := f.Faults()
	if out != 2 || f.Dropped() != 2 {
		t.Fatalf("two page-ins beside two pages under a two-page budget: %d eviction(s), %d dropped, want 2 and 2", out, f.Dropped())
	}
	held := int64(f.ResidentPages())
	f.Release()
	if _, after := f.Faults(); after != out || f.Dropped() != 2+held {
		t.Fatalf("a release of %d page(s): %d eviction(s) (was %d), %d dropped, want %d", held, after, out, f.Dropped(), 2+held)
	}
}
