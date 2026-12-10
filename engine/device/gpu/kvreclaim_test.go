package gpu

import (
	"fmt"
	"slices"
	"testing"
)

// TestNamedPagesGoLeastRecentFirst: the prefix cache's unheld pages a layer
// gives back are the least recently named or mapped, and every layer named
// alike gives back the same names. Against a reclaim in the map's order, the
// layers part: one gives back a prefix another keeps, so neither restores it
// whole, and their free pages -- and the pool's growths after them -- differ
// run to run (server.TestBatchCancelOneRowLeavesTheOthers read the card
// holding 3-6 MB more after a second identical round).
func TestNamedPagesGoLeastRecentFirst(t *testing.T) {
	const pages, layers = 8, 64
	s := seqID{sid: 1}
	g := &devTier{}
	reclaimed := func(l *kvLayerPool) []string {
		var gone []string
		for _, k := range keysOf(pages) {
			if _, ok := l.sh.byKey[k]; !ok {
				gone = append(gone, k)
			}
		}
		return gone
	}
	var first []string
	for range layers {
		l := &kvLayerPool{owned: map[seqID][]uint32{}}
		for j := range pages {
			l.owned[s] = append(l.owned[s], uint32(j+1))
		}
		for j, k := range keysOf(pages) {
			if !g.publishKV(nil, l, s, j, k) {
				t.Fatalf("page %d was not named", j)
			}
		}
		// Named again, page 0 is the most recent: the next three go first.
		if !g.publishKV(nil, l, s, 0, "again") {
			t.Fatal("page 0 was not named a second time")
		}
		for _, id := range l.owned[s] {
			l.releaseID(id)
		}
		if n := l.reclaimNamed(3); n != 3 {
			t.Fatalf("reclaimed %d page(s), want 3", n)
		}
		if len(l.free) != 3 {
			t.Fatalf("%d page(s) free after reclaiming 3", len(l.free))
		}
		gone := reclaimed(l)
		if want := []string{"k1", "k2", "k3"}; !slices.Equal(gone, want) {
			t.Fatalf("reclaimed %v, want the least recently named %v", gone, want)
		}
		if first == nil {
			first = gone
		} else if !slices.Equal(gone, first) {
			t.Fatalf("one layer gave back %v, another %v", first, gone)
		}
		if l.reclaimNamed(1) != 1 || !slices.Equal(reclaimed(l), []string{"k1", "k2", "k3", "k4"}) {
			t.Fatalf("one page more reclaimed %v, want k4 after the first three", reclaimed(l))
		}
		if n := l.reclaimNamed(pages); n != pages-4 || len(l.sh.holds) != 0 || len(l.sh.used) != 0 {
			t.Fatalf("reclaiming everything took %d, left %d named and %d dated", n, len(l.sh.holds), len(l.sh.used))
		}
	}
}

func keysOf(n int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = fmt.Sprint("k", i)
	}
	return out
}
