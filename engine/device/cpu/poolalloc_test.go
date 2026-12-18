package cpu

import "testing"

// TestAServedPrefillPhaseDoesNotAllocate holds a prefill phase's start and end
// to zero heap allocations on the pool a served instance opens (the E-core
// split asked for): the phase is entered per prompt chunk, and a warm step
// makes no engine allocation (AGENTS.md RULE 2f). The first entry makes the
// E-cores' pool, which is a one-off; the window is warm.
//
// On the M4 this read fifteen allocations over a phase, every one a
// perflevel sysctl and its slice behind QoS.CanSplitE and sched.ECores. The
// host's efficiency cores and whether they may be asked for are the
// machine's, so the pool asks once and carries them (Pool.eCores,
// Pool.splitsE). Off macOS no core class can be asked for, so the phase
// takes the decode pool's path and the gate holds that path to the same
// zero.
func TestAServedPrefillPhaseDoesNotAllocate(t *testing.T) {
	p := NewPool(WithServingSplit(true))
	onE := p.BeginPrefillE()
	if onE {
		p.EndPrefillE()
	}
	cycle := func() {
		if p.BeginPrefillE() {
			p.EndPrefillE()
		}
		p.Max()
	}
	cycle()
	if n := testing.AllocsPerRun(50, cycle); n != 0 {
		t.Errorf("a warm prefill phase allocates %.1f time(s) a chunk (E-cores asked for: %v)", n, onE)
	}
	t.Logf("the phase ran on the E-cores: %v; %d workers at most", onE, p.Max())
}
