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
	const free, total = 8 << 30, 16 << 30
	b := g.BudgetOf(free)
	if got := g.budgetLeaving(b, free, total, Mem{}); got != b {
		t.Fatalf("no floor moved the budget: %d, %d without", got, b)
	}
	if got := g.budgetLeaving(b, free, total, Bytes(free/2)); got == 0 || got > (free-free/2)/10*8 || got > b {
		t.Fatalf("half the free memory kept: %d of %d free, budget %d without", got, free, b)
	}
	if got := g.budgetLeaving(b, free, total, Bytes(free*2)); got != 1 {
		t.Fatalf("a floor past the free memory: %d, want the smallest budget", got)
	}
	// A share is of the total, not of what is free: 99% of the total is past
	// the free memory, and 99% of the free memory is not.
	if got := g.budgetLeaving(b, free, total, Percent(99)); got != 1 {
		t.Fatalf("99%% of %d kept: %d, want the smallest budget", uint64(total), got)
	}
	// The host's own reading takes the same path.
	hostFree, _ := HostFree()
	if hostFree == 0 {
		t.Skip("this host reports no free memory")
	}
	if got := g.BudgetLeaving(Bytes(hostFree * 2)); got != 1 {
		t.Fatalf("a floor past the host's free memory: %d, want the smallest budget", got)
	}
	if got := g.BudgetLeaving(Percent(99)); got != 1 {
		t.Fatalf("99%% of the host's total kept: %d, want the smallest budget", got)
	}
}

func TestAShareResolvesAgainstTheTotal(t *testing.T) {
	for _, c := range []struct {
		m     Mem
		total uint64
		want  uint64
	}{
		{Bytes(3 << 30), 16 << 30, 3 << 30},
		{Bytes(3 << 30), 0, 3 << 30},
		{Percent(10), 16 << 30, 16 << 30 / 10},
		{Percent(12.5), 16 << 30, 2 << 30},
		{Percent(0.000001), 1 << 20, 1},
		{Percent(10), 0, 0},
		{Mem{}, 16 << 30, 0},
	} {
		if got := c.m.Of(c.total); got != c.want {
			t.Errorf("%v of %d: %d, want %d", c.m, c.total, got, c.want)
		}
	}
	if s := Percent(12.5).String(); s != "12.5%" {
		t.Errorf("12.5%% prints %q", s)
	}
}
