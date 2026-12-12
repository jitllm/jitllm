package sched

import (
	"runtime"
	"testing"
)

// TestMemWatchReadsWithoutAllocating: the watches read free memory every
// period while tokens run, and a warm token allocates nothing (AGENTS.md
// RULE 2f), so a read allocates nothing either; and it reads something.
func TestMemWatchReadsWithoutAllocating(t *testing.T) {
	w := NewMemWatch()
	defer w.Close()
	free, total := w.Read()
	if runtime.GOOS == "linux" && (free == 0 || total == 0 || free > total) {
		t.Fatalf("free %d of %d", free, total)
	}
	if n := testing.AllocsPerRun(100, func() { w.Read() }); n != 0 {
		t.Fatalf("a read allocates %v times", n)
	}
	if _, tot := HostFree(); tot != total {
		t.Fatalf("HostFree's total %d, the watch's %d", tot, total)
	}
}

func TestBudgetLeavingTakesTheFloorOff(t *testing.T) {
	var g GCPlan
	free, _ := HostFree()
	if free == 0 {
		t.Skip("this host reports no free memory")
	}
	if g.BudgetLeaving(0) != g.Budget() {
		t.Fatal("no floor moved the budget")
	}
	if b := g.BudgetLeaving(free / 2); b == 0 || b > (free-free/2)/10*8+(64<<20) || b > g.Budget() && g.Budget() > 0 {
		t.Fatalf("half the free memory kept: %d of %d free, budget %d without", b, free, g.Budget())
	}
	if b := g.BudgetLeaving(free * 2); b != 1 {
		t.Fatalf("a floor past the free memory: %d, want the smallest budget", b)
	}
}
