package main

import (
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"runtime/metrics"
	"runtime/pprof"
)

// gcSummary is JITLLM_GCSTATS=1's whole-process line: what the collector cost
// against the process's CPU, its pauses, and where memory peaked.
func gcSummary() {
	g := newGCMeter().read()
	s := []metrics.Sample{
		{Name: "/cpu/classes/total:cpu-seconds"},
		{Name: "/gc/heap/live:bytes"},
	}
	metrics.Read(s)
	// Process CPU from the kernel: the runtime/metrics CPU classes are only
	// brought up to date at the end of a cycle.
	total, maxRSS := processUsage()
	share := 0.0
	if total > 0 {
		share = 100 * g.gcCPU / total
	}
	fmt.Fprintf(os.Stderr, "gcstats: %d cycle(s), gc cpu %.2f s of %.2f s process cpu (%.1f%%, assist %.2f s), %d pause(s) %.2f ms, "+
		"heap live %.2f GiB goal %.2f GiB limit %.2f GiB, maxrss %.2f GiB\n",
		g.cycles, g.gcCPU, total, share, g.assistCPU, g.pauses, g.pause*1e3,
		float64(s[1].Value.Uint64())/(1<<30), float64(g.heapGoal)/(1<<30),
		float64(debug.SetMemoryLimit(-1))/(1<<30),
		float64(maxRSS)/(1<<30))
}

// gcSample is the collector's counters at one instant. Every field is
// cumulative, so a phase is the difference of two samples.
type gcSample struct {
	allocBytes, allocObjects uint64
	cycles                   uint64
	gcCPU, assistCPU         float64
	pause                    float64
	pauses                   uint64
	heapGoal                 uint64
}

// gcMeter samples the collector and allocates nothing to do it once it has
// read once: its samples and its MemStats are held between reads. The
// allocation counts are runtime.ReadMemStats', which flushes every P's cache
// first. runtime/metrics counts a small allocation only when its span
// leaves its P's cache, so a phase read there takes whatever spans were
// retired in it: allocations made phases earlier, or none of its own.
type gcMeter struct {
	s  []metrics.Sample
	ms runtime.MemStats
}

func newGCMeter() *gcMeter {
	m := &gcMeter{s: []metrics.Sample{
		{Name: "/gc/cycles/total:gc-cycles"},
		{Name: "/cpu/classes/gc/total:cpu-seconds"},
		{Name: "/cpu/classes/gc/mark/assist:cpu-seconds"},
		{Name: "/sched/pauses/total/gc:seconds"},
		{Name: "/gc/heap/goal:bytes"},
	}}
	m.read()
	return m
}

// read samples the collector. The pause histogram is reduced to a count and
// a sum of bucket midpoints, which is as close as the histogram allows.
func (m *gcMeter) read() gcSample {
	metrics.Read(m.s)
	runtime.ReadMemStats(&m.ms)
	var g gcSample
	g.allocBytes = m.ms.TotalAlloc
	g.allocObjects = m.ms.Mallocs
	g.cycles = m.s[0].Value.Uint64()
	g.gcCPU = m.s[1].Value.Float64()
	g.assistCPU = m.s[2].Value.Float64()
	h := m.s[3].Value.Float64Histogram()
	for i, c := range h.Counts {
		if c == 0 {
			continue
		}
		lo, hi := h.Buckets[i], h.Buckets[i+1]
		if lo < 0 {
			lo = 0
		}
		if hi > 1 {
			hi = lo
		}
		g.pauses += c
		g.pause += float64(c) * (lo + hi) / 2
	}
	g.heapGoal = m.s[4].Value.Uint64()
	return g
}

// gcDelta prints what the collector did between two samples, per unit of work.
func gcDelta(phase string, a, b gcSample, units int) {
	u := float64(units)
	fmt.Printf("gc %s: %.1f allocs/tok %.0f B/tok (%d object(s), %d B), %d cycle(s), %d pause(s) %.3f ms, gc cpu %.3f s (assist %.3f s), goal %.2f GiB\n",
		phase, float64(b.allocObjects-a.allocObjects)/u, float64(b.allocBytes-a.allocBytes)/u, b.allocObjects-a.allocObjects, b.allocBytes-a.allocBytes,
		b.cycles-a.cycles, b.pauses-a.pauses, (b.pause-a.pause)*1e3,
		b.gcCPU-a.gcCPU, b.assistCPU-a.assistCPU, float64(b.heapGoal)/(1<<30))
}

// writeAllocProfile publishes every allocation so far (the profile only
// reflects completed cycles) and writes it to path.
func writeAllocProfile(path string) error {
	runtime.GC()
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return pprof.Lookup("allocs").WriteTo(f, 0)
}
