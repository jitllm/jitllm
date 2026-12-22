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
		return &devTier{devShared: &devShared{Config: cfg}, Stats: &st}
	}
	sp := newExpSpace(4, spaceAlign)
	g := tier([2]float64{})
	if !g.missUploads(sp, 4, 4) {
		t.Fatal("four misses into four free slots ran on the host")
	}
	if g.missUploads(sp, 5, 5) {
		t.Fatal("five misses into four free slots were all uploaded though the host measured cheaper")
	}
	if g.missUploads(nil, 1, 1) {
		t.Fatal("a miss with no space was uploaded though the host measured cheaper")
	}
	var st streamBank
	st.slotOf, st.pages = []int32{-1, -1, -1, -1}, slotList{-1, -1}
	for s := range int32(4) {
		sp.take(s, &st, uint32(s))
	}
	if g.missUploads(sp, 1, 1) {
		t.Fatal("a miss into a full space was uploaded though the host measured cheaper")
	}
	if tier([2]float64{1, 1e9}).missUploads(newExpSpace(4, spaceAlign), 1, 1) {
		t.Fatal("a miss was uploaded against the rates the caller stated")
	}
}
