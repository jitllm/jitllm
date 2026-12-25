package gpu

import "testing"

// A miss the page space has a free slot for uploads while the rates are the
// steps' own, however much cheaper the host measured: the host's run of a
// page leaves the slot free, so a space whose misses all ran there would
// never fill. A full space, or rates the caller stated, keep the cost's
// choice.
func TestAMissWithAFreeSlotUploads(t *testing.T) {
	cheapHost := Stats{MissUpBytes: [2]float64{1, 1}, MissUpSecs: [2]float64{1, 1}, MissHostBytes: [2]float64{1e9, 1e9}, MissHostSecs: [2]float64{1, 1}}
	tier := func(rates [2]float64) *devTier {
		st := cheapHost
		cfg := &Config{}
		cfg.kb.missRates = rates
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
	from := tier([2]float64{})
	from.kb.missFrom = 4
	for _, c := range []struct {
		union  int
		oneRow bool
		up     bool
	}{{3, true, true}, {4, true, false}, {8, true, false}, {8, false, false}} {
		if got := from.missUploads(newExpSpace(2, spaceAlign), c.union, c.union, c.oneRow); got != c.up {
			t.Fatalf("%d pages of a one-row step %v: uploaded %v, want %v", c.union, c.oneRow, got, c.up)
		}
	}
}

// A step's misses are priced at the rates its own phase measured: a
// prompt's host share running slower than an upload leaves a decode token,
// whose host ran faster, running its misses on the host, and the prompt
// uploading. Priced together the prompt's runs pulled the decode's host rate
// below the upload's, the decode uploaded from then on, and never ran on the
// host again to be measured there.
//
// VIOLATION SIGNATURE. One rate over both phases: the one-row step
// uploads.
func TestAStepIsPricedByItsOwnPhase(t *testing.T) {
	const gib = 1 << 30
	st := Stats{
		MissUpBytes: [2]float64{7 * gib, 7 * gib}, MissUpSecs: [2]float64{1, 1},
		MissHostBytes: [2]float64{14 * gib, 40 * gib}, MissHostSecs: [2]float64{1, 10},
	}
	g := &devTier{devShared: &devShared{Config: &Config{}}, Stats: &st}
	sp := newExpSpace(1, spaceAlign)
	var bank streamBank
	bank.slotOf, bank.pages = []int32{-1, -1}, slotList{-1, -1}
	sp.take(0, &bank, 0)
	if g.missUploads(sp, 1, 1, true) {
		up, host := st.MissRates(0)
		t.Fatalf("a one-row step uploaded its miss: its phase measured upload %.2f GiB/s and host %.2f GiB/s", up/gib, host/gib)
	}
	if !g.missUploads(sp, 4, 4, false) {
		up, host := st.MissRates(1)
		t.Fatalf("a prompt step ran its misses on the host: its phase measured upload %.2f GiB/s and host %.2f GiB/s", up/gib, host/gib)
	}
}

// A side the measured rates refuse is sent a step now and then to be
// measured again: a decode whose first host run read 4.66 GiB/s, cold,
// against an upload at 7.34 runs its misses on the host once the host is
// measured warm at 20, and a host that stays slower is sent no more than
// the doubling's steps. Rates the caller states are never probed.
//
// VIOLATION SIGNATURE. No probe (missUploads returning the cost alone):
// "the host ran 0 of 2000 one-row steps".
func TestARefusedSideIsMeasuredAgain(t *testing.T) {
	const gib, page, steps = 1 << 30, 4 << 20, 2000
	run := func(warm float64, stated [2]float64) (hosted int) {
		st := Stats{
			MissUpBytes: [2]float64{7.34 * gib}, MissUpSecs: [2]float64{1},
			MissHostBytes: [2]float64{page}, MissHostSecs: [2]float64{page / (4.66 * gib)},
		}
		cfg := &Config{}
		cfg.kb.missRates = stated
		g := &devTier{devShared: &devShared{Config: cfg}, Stats: &st}
		sp := newExpSpace(1, spaceAlign)
		var bank streamBank
		bank.slotOf, bank.pages = []int32{-1, -1}, slotList{-1, -1}
		sp.take(0, &bank, 0)
		for range steps {
			if g.missUploads(sp, 6, 6, true) {
				st.MissUpBytes[0] += 6 * page
				st.MissUpSecs[0] += 6 * page / (7.34 * gib)
				continue
			}
			hosted++
			st.MissHostBytes[0] += 6 * page
			st.MissHostSecs[0] += 6 * page / (warm * gib)
		}
		return hosted
	}
	if n := run(20, [2]float64{}); n < steps/2 {
		t.Fatalf("the host ran %d of %d one-row steps after one cold run, warm at 20 GiB/s against an upload at 7.34", n, steps)
	}
	if n := run(4, [2]float64{}); n == 0 || n > 7 {
		t.Fatalf("a host slower than the upload ran %d of %d one-row steps: want the doubling's 1 to 7", n, steps)
	}
	if n := run(20, [2]float64{7.34 * gib, 4.66 * gib}); n != 0 {
		t.Fatalf("rates the caller stated sent %d of %d steps to the host they price higher", n, steps)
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
