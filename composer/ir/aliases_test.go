package ir

import "testing"

// TestSharedInPlaceFollowsThePhases builds a kernel that reads in and writes
// out, once with a workgroup barrier between and once with a grid barrier,
// and binds the two parameters to one buffer and to two: one buffer read and
// written in one phase is refused, and a barrier that orders the write
// before every later read ends the phase.
func TestSharedInPlaceFollowsThePhases(t *testing.T) {
	kernel := func(grid bool) *Kernel {
		b := New("k", [3]int{64, 1, 1})
		in := b.Param("in", F32)
		out := b.Param("out", F32)
		sync := b.Param("sync", U32)
		i := b.Add(U32, b.Mul(U32, b.CTAID(), b.NTID()), b.TID())
		v := b.Load(F32, in, i, 0)
		if grid {
			b.GridBarrier(sync)
		} else {
			b.Barrier()
		}
		b.Store(out, i, b.Fma(v, b.ConstF32(2), b.ConstF32(0)), 0)
		return built(t, b)
	}
	for _, c := range []struct {
		name     string
		grid     bool
		buf      []int
		oneGroup bool
		refused  bool
	}{
		{"two buffers", false, []int{0, 1, 2}, false, false},
		{"one buffer, a workgroup barrier, many workgroups", false, []int{0, 0, 2}, false, true},
		{"one buffer, a workgroup barrier, one workgroup", false, []int{0, 0, 2}, true, false},
		{"one buffer, a grid barrier", true, []int{0, 0, 2}, false, false},
	} {
		r, w, found := kernel(c.grid).SharedInPlace(c.buf, c.oneGroup)
		if found != c.refused {
			t.Errorf("%s: refused %v, want %v", c.name, found, c.refused)
			continue
		}
		if found && (r != 0 || w != 1) {
			t.Errorf("%s: read through %d and written through %d, want 0 and 1", c.name, r, w)
		}
	}
}
