package cpu

import (
	"runtime"
	"testing"

	"github.com/jitllm/jitllm/internal/allocprof"
)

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
//
// The phase raises GOMAXPROCS to the E-cores' pool's width and puts it back
// (sched.ProcsHold), and a P woken where no idle thread is parked makes the
// runtime start one: runtime.allocm's seven objects, at a random chunk and
// more often on a loaded host, which read "1.0 time(s) a chunk" on the M4
// once. Those are the runtime's (allocprof), and the window counts the
// phase's own allocations alone, every one of them. GOMAXPROCS is 1 between
// phases, below any E-cores' pool, so every phase on them raises it.
func TestAServedPrefillPhaseDoesNotAllocate(t *testing.T) {
	p := NewPool(WithServingSplit(true))
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	onE := p.BeginPrefillE()
	if onE {
		p.EndPrefillE()
	}
	raised := 0
	cycle := func() {
		if p.BeginPrefillE() {
			if runtime.GOMAXPROCS(0) > 1 {
				raised++
			}
			p.EndPrefillE()
		}
		p.Max()
	}
	cycle()
	raised = 0
	const n = 50
	w := allocprof.Count(func() {
		for range n {
			cycle()
		}
	})
	t.Logf("the phase ran on the E-cores: %v; %d workers at most; GOMAXPROCS raised in %d of %d phases; %d allocation(s) in the runtime's caches and threads",
		onE, p.Max(), raised, n, w.Caches)
	if onE && raised != n {
		t.Errorf("GOMAXPROCS was raised in %d of %d phases on the E-cores: the window did not measure the raise", raised, n)
	}
	if w.Engine != 0 || w.Unattributed > 0 {
		t.Errorf("a warm prefill phase allocates: %d object(s) over %d phases (E-cores asked for: %v), %d of them tiny and unattributed, the rest at\n%s",
			w.Engine+max(w.Unattributed, 0), n, onE, max(w.Unattributed, 0), w.Where)
	}
}
