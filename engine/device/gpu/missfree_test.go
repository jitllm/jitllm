package gpu

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/nn"
)

// A miss the page space has a free slot for uploads while the rates are the
// steps' own, however much cheaper the host measured: the host's run of a
// page leaves the slot free, so a space whose misses all ran there would
// never fill. A full space, or rates the caller stated, keep the cost's
// choice.
func TestAMissWithAFreeSlotUploads(t *testing.T) {
	tier := func(rates [2]float64) *devTier {
		cfg := &Config{}
		cfg.kb.missRates = rates
		g := &devTier{devShared: &devShared{Config: cfg}, Stats: &Stats{}}
		g.noteUpload(1, 1)
		g.noteHost(1e9, 1)
		return g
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

// A side the measured rates refuse is sent a step now and then to be
// measured again: a decode whose first host run read 4.66 GiB/s, cold,
// against an upload at 7.34 runs its misses on the host once the host is
// measured warm at 20, and a host that stays slower is sent no more than
// the doubling's steps and one each missProbeEvery. Rates the caller
// states are never probed.
//
// VIOLATION SIGNATURE. No probe (missUploads returning the cost alone):
// "the host ran 0 of 2000 one-row steps".
func TestARefusedSideIsMeasuredAgain(t *testing.T) {
	const steps = 2000
	probes := 0
	for n := missProbeFrom; n <= steps; n++ {
		if n&(n-1) == 0 || n%missProbeEvery == 0 {
			probes++
		}
	}
	if n := missRun(t, steps, func(int) float64 { return 20 }, [2]float64{}); n < steps/2 {
		t.Fatalf("the host ran %d of %d one-row steps after one cold run, warm at 20 GiB/s against an upload at 7.34", n, steps)
	}
	if n := missRun(t, steps, func(int) float64 { return 4 }, [2]float64{}); n == 0 || n > probes {
		t.Fatalf("a host slower than the upload ran %d of %d one-row steps: want 1 to the probes' %d", n, steps, probes)
	}
	if n := missRun(t, steps, func(int) float64 { return 20 }, [2]float64{7.34 * (1 << 30), 4.66 * (1 << 30)}); n != 0 {
		t.Fatalf("rates the caller stated sent %d of %d steps to the host they price higher", n, steps)
	}
}

// A host whose rate rises mid-decode is taken back: a decode whose host
// ran at 4 GiB/s against an upload at 7.34 (its cores held by a tenant)
// uploads every miss, and once the host runs at 20 it runs them on the
// host again within missProbeEvery's few probes, not at the doubling's
// next step count, and keeps them there.
//
// VIOLATION SIGNATURE. The doubling's probes alone over the rates of every
// step since the first (main's policy): "the host ran 0 of the 600 steps
// after it recovered".
func TestAHostThatRecoversIsTakenBack(t *testing.T) {
	const from, within, steps = 3000, 600, 5000
	hosted := make([]bool, 0, steps)
	missRunEach(t, steps, func(i int) float64 {
		if i < from {
			return 4
		}
		return 20
	}, [2]float64{}, func(host bool) { hosted = append(hosted, host) })
	slow, soon, late := 0, 0, 0
	for i, h := range hosted {
		switch {
		case !h:
		case i < from:
			slow++
		case i < from+within:
			soon++
		case i >= steps-1000:
			late++
		}
	}
	switch {
	case slow > from/missProbeEvery+12:
		t.Fatalf("the host ran %d of %d steps while it was the slower", slow, from)
	case soon == 0:
		t.Fatalf("the host ran 0 of the %d steps after it recovered", within)
	case late < 900:
		t.Fatalf("the host ran %d of the last 1000 steps, recovered", late)
	}
}

// missRun runs steps one-row steps of six missed pages over a full space,
// each priced by missUploads and measured at its side's rate (the upload's
// 7.34 GiB/s, the host's hostAt the step in GiB/s), after one cold host run
// at 4.66, and returns how many ran on the host.
func missRun(t *testing.T, steps int, hostAt func(int) float64, stated [2]float64) (hosted int) {
	t.Helper()
	missRunEach(t, steps, hostAt, stated, func(host bool) {
		if host {
			hosted++
		}
	})
	return hosted
}

func missRunEach(t *testing.T, steps int, hostAt func(int) float64, stated [2]float64, each func(host bool)) {
	t.Helper()
	const gib, page = 1 << 30, 4 << 20
	cfg := &Config{}
	cfg.kb.missRates = stated
	g := &devTier{devShared: &devShared{Config: cfg}, Stats: &Stats{}}
	g.noteUpload(7.34*gib, 1)
	g.noteHost(page, page/(4.66*gib))
	sp := newExpSpace([]spaceClass{{stride: spaceAlign, n: 1}})
	bank := streamBank{sp: sp}
	bank.slotOf, bank.pages = []int32{-1, -1}, slotList{-1, -1}
	sp.take(0, &bank, 0)
	for i := range steps {
		if g.missUploads(&bank, 6, 6, true) {
			g.noteUpload(6*page, 6*page/(7.34*gib))
			each(false)
			continue
		}
		g.noteHost(6*page, 6*page/(hostAt(i)*gib))
		each(true)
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

// gateOn asks where a step's misses would go without counting a step: a gate
// asked between steps leaves the probes of the refused side where they were.
func TestAskingAGateLeavesTheProbeSchedule(t *testing.T) {
	run := func(ask int) (up []bool) {
		g := &devTier{devShared: &devShared{Config: &Config{}}, devSess: &devSess{}, Stats: &Stats{}}
		g.door, g.split = &doorbell{}, &nn.SplitOut{}
		g.noteUpload(1, 1)
		g.noteHost(1e9, 1)
		for range 3 * missProbeEvery {
			for range ask {
				if g.gateOn() {
					t.Fatal("gates on though the host measured cheaper")
				}
			}
			up = append(up, g.missUploads(nil, 1, 1, true))
		}
		return up
	}
	want := run(0)
	if !slices.Contains(want, true) {
		t.Fatal("no step was sent to the refused side: there is no schedule to move")
	}
	if got := run(3); !slices.Equal(got, want) {
		t.Fatal("asking the gate moved the steps the refused side is measured at")
	}
}
