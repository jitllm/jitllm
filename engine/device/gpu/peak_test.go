package gpu

import "testing"

// TestThePeakSeesASpendPastTheBudget: a spend past the budget, an explicit
// charge's or a window's scratch, stays the peak Budgets reports after it
// is given back.
func TestThePeakSeesASpendPastTheBudget(t *testing.T) {
	g := &devTier{devShared: &devShared{Config: &Config{}, limit: 100}, devSess: &devSess{}, Stats: &Stats{}}
	g.charge(60)
	g.charge(50)
	g.refund(50)
	if g.used != 60 || g.peak != 110 {
		t.Fatalf("a charge past the budget given back: used %d, peak %d; want 60 and 110", g.used, g.peak)
	}
	g.settleScratch(70)
	g.settleScratch(-70)
	if g.peak != 130 {
		t.Fatalf("a window's scratch past the budget: peak %d, want 130", g.peak)
	}
}

// TestARoomCheckInsideAWindowCountsWhatItMade: a buffer a scratch window
// makes is charged at the window's close, and a room check between sees it,
// or a second spend takes the room the first one found.
func TestARoomCheckInsideAWindowCountsWhatItMade(t *testing.T) {
	d := &fakeDev{}
	g, err := New([]Slot{{Dev: d, Bytes: 1 << 20}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(g.Close)
	one := g.devs[0]
	one.mu.Lock()
	defer one.mu.Unlock()
	was, free := one.used, one.limit-one.used
	half := int(free/2) + 1
	if !one.room(uint64(half)) {
		t.Fatalf("no room for %d bytes of %d free", half, free)
	}
	m := one.scratchWin()
	b, err := one.alloc(half)
	if err != nil {
		t.Fatalf("alloc: %v", err)
	}
	if one.room(uint64(half)) {
		t.Errorf("inside the window that made %d bytes, room for %d more of %d free", half, half, free)
	}
	if !one.room(free - uint64(half)) {
		t.Errorf("inside the window that made %d bytes, no room for the %d left", half, free-uint64(half))
	}
	m.close()
	if one.used-was < uint64(half) {
		t.Fatalf("the window's close charged %d, want at least %d", one.used-was, half)
	}
	m = one.scratchWin()
	b.Free()
	m.close()
}
