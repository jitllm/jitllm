package main

import "testing"

// TestGCMeterCountsEveryAllocation holds -gcstats' allocation count to the
// allocations made between two reads, and the reads to none of their own.
// Counted from runtime/metrics, a few small allocations in a span still in
// its P's cache read as none, and the span's slots were counted in whichever
// later phase retired it: warm decode rounds read 0.1-0.8 allocations a
// token now and then, on rounds whose allocation profile held none.
func TestGCMeterCountsEveryAllocation(t *testing.T) {
	m := newGCMeter()
	if n := testing.AllocsPerRun(20, func() { m.read() }); n != 0 {
		t.Fatalf("a read allocates %.1f object(s): the meter counts itself", n)
	}
	const k = 37
	keep := make([]*[2]uint64, k)
	a := m.read()
	for i := range keep {
		keep[i] = new([2]uint64)
	}
	b := m.read()
	if got := b.allocObjects - a.allocObjects; got < k {
		t.Fatalf("%d allocations of 16 bytes between two reads read as %d", k, got)
	}
	if got := b.allocBytes - a.allocBytes; got < 16*k {
		t.Fatalf("%d bytes allocated between two reads read as %d", 16*k, got)
	}
}
