package hip

import (
	"runtime/debug"
	"testing"
)

// TestInitRunsWithTheCollectorOffUnlessKept reads the collector's setting from
// inside hipInit itself: what the call sees is what a thread mapping memory
// beside libhsakmt's double unmap would see.
func TestInitRunsWithTheCollectorOffUnlessKept(t *testing.T) {
	prev := debug.SetGCPercent(100)
	defer debug.SetGCPercent(prev)
	for _, c := range []struct {
		name string
		keep bool
		in   int
	}{
		{"default", false, -1},
		{"kept", true, 100},
	} {
		t.Run(c.name, func(t *testing.T) {
			seen := 0
			l := &lib{keepCollector: c.keep, hip: &hipAPI{init: func(uint32) hipError {
				seen = debug.SetGCPercent(-1)
				debug.SetGCPercent(seen)
				return 0
			}}}
			l.initHIP()
			if seen != c.in {
				t.Fatalf("hipInit saw GC percent %d, want %d", seen, c.in)
			}
			if got := debug.SetGCPercent(100); got != 100 {
				t.Fatalf("GC percent after hipInit is %d, want the caller's 100 back", got)
			}
		})
	}
}
