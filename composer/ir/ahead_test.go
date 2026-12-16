package ir

import "testing"

func countOps(k *Kernel, kind Kind) int {
	n := 0
	for _, o := range k.Ops {
		if o.Kind == kind {
			n++
		}
	}
	return n
}

// TestAheadPrefetchesOnlyWhatNoTaskWrites: a buffer some task writes is never
// prefetched, one every task only reads is, once per task, and the switch off
// emits none.
func TestAheadPrefetchesOnlyWhatNoTaskWrites(t *testing.T) {
	k := scaleKernel(t, 128)
	for _, c := range []struct {
		name          string
		binds         [][]int
		barrier, deps int
	}{
		{"one phase of read-only inputs", [][]int{{0, 1}, {2, 3}}, 1, 2},
		{"chain: the second reads a written buffer", [][]int{{0, 1}, {1, 2}}, 1, 1},
		{"two writers, each reading an input", [][]int{{0, 1}, {2, 1}}, 2, 2},
	} {
		var parts []Part
		for _, bd := range c.binds {
			parts = append(parts, Part{K: k, Groups: 3, Bind: bd})
		}
		for _, ahead := range []bool{false, true} {
			b, err := persist("t", parts, 128, 2, ahead)
			if err != nil {
				t.Fatal(err)
			}
			d, err := persistDeps("t", parts, 128, 2, 0, ahead)
			if err != nil {
				t.Fatal(err)
			}
			wb, wd := 0, 0
			if ahead {
				wb, wd = c.barrier, c.deps
			}
			if got := countOps(b.K, OpPrefetch); got != wb {
				t.Fatalf("%s: barrier ahead=%v: %d prefetches, want %d", c.name, ahead, got, wb)
			}
			if got := countOps(d.K, OpPrefetch); got != wd {
				t.Fatalf("%s: deps ahead=%v: %d prefetches, want %d", c.name, ahead, got, wd)
			}
		}
	}
}
