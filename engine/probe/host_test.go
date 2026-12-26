package probe

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
)

// TestHostMeasures probes the host and holds what it measures to what other
// work on the box cannot turn: every level's bandwidth and the mix's issue
// rate positive and finite, each level larger than the one before it, each
// level no other core shares answering a read in under half memory's time,
// and an empty call under a microsecond. How the levels and speeds order is a floor
// in dev/bench (TestHostProbeOrders): measured beside other work a mix issued
// at 2.85 G/s against its float chains' 4.98 alone, memory read faster than
// the farthest cache, and a shared host's L3 answered later than memory.
func TestHostMeasures(t *testing.T) { hostMeasures(t, cpu.New()) }

// hostMeasures holds the probe of h to what TestHostMeasures states.
func hostMeasures(t *testing.T, h *cpu.Target) {
	if err := hostCheck(h); err != nil {
		t.Skip(err)
	}
	d, err := HostOn(h)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("workers %d, call %.1f ns", d.Slots, d.Launch*1e9)
	for l, c := range d.Caches {
		t.Logf("L%d %8d KiB: %6.1f GB/s one thread, %6.1f all, %5.1f ns a read, %6.1f ns a stream's start, keeps %.2f, %.2f cycling", l+1, c.Bytes>>10, c.Rate.Thread/1e9, c.Rate.Total/1e9, c.Latency*1e9, c.Start*1e9, c.Retain, c.Cycle)
	}
	t.Logf("memory: %6.1f GB/s one thread, %6.1f all, %5.1f ns a read, %6.1f ns a stream's start", d.Thread/1e9, d.Bandwidth/1e9, d.Latency*1e9, d.Start*1e9)
	names := [cost.NumClasses]string{"float", "special", "int", "index", "lanes", "group", "mem"}
	for cl, r := range d.Rates {
		t.Logf("%-8s %7.2f G/s one thread, %7.2f all, %5.2f ns before its result is used", names[cl], r.Thread/1e9, r.Total/1e9, d.Delay[cl]*1e9)
	}
	t.Logf("mixed    %7.2f G/s one thread, %7.2f all", d.Issue.Thread/1e9, d.Issue.Total/1e9)
	measured := func(v float64) bool { return v > 0 && !math.IsInf(v, 0) }
	if !measured(d.Issue.Thread) || !measured(d.Issue.Total) {
		t.Errorf("a mix issues %v one thread, %v all", d.Issue.Thread, d.Issue.Total)
	}
	for l, c := range d.Caches {
		if c.Bytes > 0 && (!measured(c.Rate.Thread) || !measured(c.Rate.Total)) {
			t.Errorf("L%d: %v one thread, %v all", l+1, c.Rate.Thread, c.Rate.Total)
		}
	}
	if !measured(d.Thread) || !measured(d.Bandwidth) {
		t.Errorf("memory %v one thread, %v all", d.Thread, d.Bandwidth)
	}
	if !measured(d.Latency) {
		t.Errorf("a read from memory waits %v", d.Latency)
	}
	sizes, err := cacheSizes()
	if err != nil {
		t.Fatal(err)
	}
	for l, c := range d.Caches {
		if c.Bytes == 0 {
			continue
		}
		if l > 0 && c.Bytes <= d.Caches[l-1].Bytes {
			t.Errorf("L%d holds %d bytes, the level before it %d", l+1, c.Bytes, d.Caches[l-1].Bytes)
		}
		switch {
		case c.Latency == 0:
			t.Logf("L%d: the clock could not tell its walks apart", l+1)
		case !measured(c.Latency):
			t.Errorf("L%d waits %v", l+1, c.Latency)
		case !sizes[l].shared && 2*c.Latency >= d.Latency:
			t.Errorf("L%d waits %.1f ns, memory %.1f", l+1, c.Latency*1e9, d.Latency*1e9)
		}
	}
	if d.Launch <= 0 || d.Launch > 1e-6 {
		t.Errorf("an empty call costs %v", d.Launch)
	}
}
