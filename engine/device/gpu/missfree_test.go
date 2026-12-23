package gpu

import "testing"

// A miss the page space has a free slot for uploads while the rates are the
// steps' own, however much cheaper the host measured: the host's run of a
// page leaves the slot free, so a space whose misses all ran there would
// never fill. A full space, or rates the caller stated, keep the cost's
// choice.
func TestAMissWithAFreeSlotUploads(t *testing.T) {
	cheapHost := Stats{MissUpBytes: 1, MissUpSecs: 1, MissHostBytes: 1e9, MissHostSecs: 1}
	tier := func(rates [2]float64) *devTier {
		st := cheapHost
		cfg := &Config{}
		cfg.kb.missRates = rates
		cfg.kb.missRated = true
		return &devTier{devShared: &devShared{Config: cfg}, Stats: &st}
	}
	sp := newExpSpace(4, spaceAlign)
	g := tier([2]float64{})
	if !g.missUploads(sp, 4, 4, false) {
		t.Fatal("four misses into four free slots ran on the host")
	}
	if g.missUploads(sp, 5, 5, false) {
		t.Fatal("five misses into four free slots were all uploaded though the host measured cheaper")
	}
	if g.missUploads(nil, 1, 1, false) {
		t.Fatal("a miss with no space was uploaded though the host measured cheaper")
	}
	var st streamBank
	st.slotOf, st.pages = []int32{-1, -1, -1, -1}, slotList{-1, -1}
	for s := range int32(4) {
		sp.take(s, &st, uint32(s))
	}
	if g.missUploads(sp, 1, 1, false) {
		t.Fatal("a miss into a full space was uploaded though the host measured cheaper")
	}
	if tier([2]float64{1, 1e9}).missUploads(newExpSpace(4, spaceAlign), 1, 1, false) {
		t.Fatal("a miss was uploaded against the rates the caller stated")
	}
	unrated := tier([2]float64{})
	unrated.kb.missRated = false
	unrated.kb.missFrom = -1
	if !unrated.missUploads(nil, 9, 9, true) {
		t.Fatal("a step ran on the host with its start pages set off")
	}
	if !unrated.missUploads(nil, 1, 1, false) {
		t.Fatal("a miss ran on the host on measured rates nothing asked to decide")
	}
	unrated.kb.missFrom = 4
	if unrated.missFromPages() != 4 || (&devTier{devShared: &devShared{Config: &Config{}}}).missFromPages() != defaultMissFrom {
		t.Fatal("the pages a host run starts at were not the ones set, nor the default")
	}
	for _, c := range []struct {
		union  int
		oneRow bool
		up     bool
	}{{3, true, true}, {4, true, false}, {8, true, false}, {8, false, true}} {
		if got := unrated.missUploads(newExpSpace(2, spaceAlign), c.union, c.union, c.oneRow); got != c.up {
			t.Fatalf("%d pages of a one-row step %v: uploaded %v, want %v", c.union, c.oneRow, got, c.up)
		}
	}
}

// A missed expert is taken a page only where a slot is free or it has been
// selected before: the host runs the rest where they are.
func TestAMissIsAdmittedOnceSelectedTwice(t *testing.T) {
	sp := newExpSpace(2, spaceAlign)
	st := &streamBank{nExpert: 4, sp: sp}
	st.slotOf, st.pages = []int32{-1, -1, -1, -1}, slotList{-1, -1}
	st.heat = []uint32{5, 1, 3, 0}
	if !st.admits(sp.free.head, 3) {
		t.Fatal("a free slot was refused")
	}
	sp.take(0, st, 0)
	sp.take(1, st, 1)
	if !st.admits(0, 2) {
		t.Fatal("an expert selected 3 times was refused")
	}
	if st.admits(1, 1) {
		t.Fatal("an expert selected once took a page")
	}
}
