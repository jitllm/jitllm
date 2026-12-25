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
	sp := newExpSpace([]spaceClass{{stride: spaceAlign, n: 4}})
	var st streamBank
	st.slotOf, st.pages, st.sp = []int32{-1, -1, -1, -1}, slotList{-1, -1}, sp
	g := tier([2]float64{})
	if !g.missUploads(&st, 4, 4, false) {
		t.Fatal("four misses into four free slots ran on the host")
	}
	if g.missUploads(&st, 5, 5, false) {
		t.Fatal("five misses into four free slots were all uploaded though the host measured cheaper")
	}
	if g.missUploads(&streamBank{}, 1, 1, false) {
		t.Fatal("a miss with no space was uploaded though the host measured cheaper")
	}
	for s := range int32(4) {
		sp.take(s, &st, uint32(s))
	}
	if g.missUploads(&st, 1, 1, false) {
		t.Fatal("a miss into a full space was uploaded though the host measured cheaper")
	}
	fresh := streamBank{sp: newExpSpace([]spaceClass{{stride: spaceAlign, n: 4}})}
	if tier([2]float64{1, 1e9}).missUploads(&fresh, 1, 1, false) {
		t.Fatal("a miss was uploaded against the rates the caller stated")
	}
	from := tier([2]float64{})
	from.kb.missFrom = 4
	for _, c := range []struct {
		union  int
		oneRow bool
		up     bool
	}{{3, true, true}, {4, true, false}, {8, true, false}, {8, false, false}} {
		if got := from.missUploads(&streamBank{sp: newExpSpace([]spaceClass{{stride: spaceAlign, n: 2}})}, c.union, c.union, c.oneRow); got != c.up {
			t.Fatalf("%d pages of a one-row step %v: uploaded %v, want %v", c.union, c.oneRow, got, c.up)
		}
	}
}

// A missed expert is taken a page only where a slot is free or it has been
// selected before: the host runs the rest where they are.
func TestAMissIsAdmittedOnceSelectedTwice(t *testing.T) {
	sp := newExpSpace([]spaceClass{{stride: spaceAlign, n: 2}})
	st := &streamBank{nExpert: 4, sp: sp}
	st.slotOf, st.pages = []int32{-1, -1, -1, -1}, slotList{-1, -1}
	st.heat = []uint32{5, 1, 3, 0}
	if !st.admits(sp.cls[0].free.head, 3) {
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

// A session with no host to run a miss on gates its misses only while the
// card waits no longer a byte on a gate's fill than on a mid-block read, and
// tries each path before choosing.
func TestAGateIsKeptWhereItBeatsTheRead(t *testing.T) {
	gate := func(st Stats) bool {
		g := &devTier{devShared: &devShared{Config: &Config{}}, devSess: &devSess{}, Stats: &st}
		g.door = &doorbell{}
		return g.gateOn()
	}
	for _, c := range []struct {
		name string
		st   Stats
		on   bool
	}{
		{"nothing measured", Stats{}, true},
		{"gates measured, reads not", Stats{GateBytes: 1e9, GateSecs: 1}, false},
		{"gates faster", Stats{GateBytes: 2e9, GateSecs: 1, MissUpBytes: 1e9, MissUpSecs: 1}, true},
		{"gates slower", Stats{GateBytes: 1e9, GateSecs: 1.1, MissUpBytes: 1e9, MissUpSecs: 1}, false},
	} {
		if got := gate(c.st); got != c.on {
			t.Fatalf("%s: gates %v, want %v", c.name, got, c.on)
		}
	}
	g := &devTier{devShared: &devShared{Config: &Config{NoCardGate: true}}, devSess: &devSess{}, Stats: &Stats{}}
	g.door = &doorbell{}
	if g.gateOn() {
		t.Fatal("gates on with NoCardGate")
	}
}
