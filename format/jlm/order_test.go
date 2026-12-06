package jlm

import (
	"testing"

	"github.com/jitllm/jitllm/sched"
)

// TestExpertPagesLeaveByTheScan: expert pages leave least recently used
// first; pages as recent as each other leave by the scan, the block it
// reaches furthest ahead first and the next block's last; every expert page
// goes before every block page.
//
// VIOLATION SIGNATURE. Ordering by the scan before recency takes page 1
// first, as recent as page 0, where page 2 is older.
func TestExpertPagesLeaveByTheScan(t *testing.T) {
	const n = 4
	// Block 1 is running; 2 runs next and 1 again last.
	far := func(b int) int { return sched.NextUse(b, 2, 0, n) }
	pages := []Evictable{
		{Expert: true, Used: 9, Far: far(2), ID: 0},
		{Expert: true, Used: 9, Far: far(1), ID: 1},
		{Expert: true, Used: 5, Far: far(2), ID: 2},
		{Expert: true, Used: 9, Far: far(0), ID: 3},
		{Expert: false, Far: 9, ID: 4},
	}
	want := []int{2, 1, 3, 0, 4}
	left := append([]Evictable(nil), pages...)
	for i, w := range want {
		best := 0
		for j := range left {
			if EvictsBefore(left[j], left[best]) {
				best = j
			}
		}
		if left[best].ID != w {
			t.Fatalf("eviction %d took page %d, want %d", i, left[best].ID, w)
		}
		left = append(left[:best], left[best+1:]...)
	}
}
