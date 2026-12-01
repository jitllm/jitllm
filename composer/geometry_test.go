package composer

import "testing"

// TestGroupFollowsTheLaneRegisters groups the query heads sharing a key head
// as far as a lane's registers hold their values, on a V100's statement, on
// one stating a quarter of its registers and on one whose kernels are capped
// at 128 a thread: a group that leaves a lane more values than its registers
// hold spills, and a smaller one reads the history once a group.
func TestGroupFollowsTheLaneRegisters(t *testing.T) {
	w := mainWorkgroups()
	v100 := Device{Kind: DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Shared: 98304, ExactDiv: true, Regs: 32}
	small := v100
	small.Regs = 8
	capped := v100
	capped.RegCap = 128
	cases := []struct {
		d     Device
		h     Heads
		group int
	}{
		{v100, Heads{Rows: 1, Query: 32, Key: 8, Dim: 128, Seqs: 1}, 4},
		{v100, Heads{Rows: 1, Query: 32, Key: 8, Dim: 64, Seqs: 1}, 4},
		{v100, Heads{Rows: 1, Query: 12, Key: 2, Dim: 128, Seqs: 1}, 6},
		{v100, Heads{Rows: 1, Query: 64, Key: 8, Dim: 64, Seqs: 1}, 4},
		{v100, Heads{Rows: 1, Query: 28, Key: 4, Dim: 128, Seqs: 1}, 1},
		{small, Heads{Rows: 1, Query: 32, Key: 8, Dim: 128, Seqs: 1}, 2},
		{small, Heads{Rows: 1, Query: 12, Key: 2, Dim: 128, Seqs: 1}, 2},
		{capped, Heads{Rows: 1, Query: 12, Key: 2, Dim: 128, Seqs: 1}, 2},
		{capped, Heads{Rows: 1, Query: 32, Key: 8, Dim: 128, Seqs: 1}, 2},
	}
	for _, c := range cases {
		g := w.geometry(c.h, c.d)
		lane := laneValues(c.d, g.warps*c.d.Lanes)
		if g.group != c.group {
			t.Errorf("%dq%dkv%dd at %d registers a thread: a group of %d heads (%d values a lane of %d), want %d",
				c.h.Query, c.h.Key, c.h.Dim, c.d.Regs, g.group, g.group*g.ds, lane, c.group)
		}
		if g.group > 1 && g.group*g.ds > lane {
			t.Errorf("%dq%dkv%dd: %d values a lane past the %d its registers hold", c.h.Query, c.h.Key, c.h.Dim, g.group*g.ds, lane)
		}
	}
}
