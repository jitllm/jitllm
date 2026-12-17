//go:build darwin

package sched

import (
	"runtime"
	"testing"
)

// TestTheHostsClustersAreReadOnce holds the perflevel sysctls to one read.
// A served prefill asks whether it may take the E-cores on every chunk
// (engine/device/cpu's BeginPrefillE and Pool.Max, through QoS.CanSplitE),
// and a sysctl read is two system calls and a slice: five heap allocations a
// call, which put a warm step above zero on the M4 (AGENTS.md RULE 2f). The
// counts are hardware and macOS narrows them by no affinity mask, so one
// read is every read.
//
// The violation is a read a call, which the allocations name; a cache that
// held nothing would pass that half, so the counts are read again here and
// the cores held to them.
func TestTheHostsClustersAreReadOnce(t *testing.T) {
	q := LoadQoS(0)
	for _, c := range []struct {
		name string
		f    func()
	}{
		{"PCores", func() { PCores() }},
		{"ECores", func() { ECores() }},
		{"SMTSiblings", func() { SMTSiblings() }},
		{"CoreSet", func() { CoreSet("") }},
		{"QoS.CanSplitE", func() { q.CanSplitE() }},
	} {
		c.f()
		if n := testing.AllocsPerRun(50, c.f); n != 0 {
			t.Errorf("%s allocates %.1f time(s) a call: the host's clusters are read again", c.name, n)
		}
	}
	p, e := perfLevel(0, runtime.NumCPU()), perfLevel(1, 0)
	if p < 1 {
		t.Fatalf("hw.perflevel0.physicalcpu is %d: the gate read no cluster", p)
	}
	if len(PCores()) != p || len(ECores()) != e {
		t.Fatalf("%d performance and %d efficiency cores held for the %d and %d the sysctls state",
			len(PCores()), len(ECores()), p, e)
	}
	if e > 0 && ECores()[0] != p {
		t.Fatalf("the first efficiency core is index %d for %d performance cores", ECores()[0], p)
	}
	t.Logf("%d performance and %d efficiency cores, read once", p, e)
}
