package composer

import "testing"

// TestGroupFollowsTheLaneRegisters groups the query heads sharing a key head
// as far as a lane's registers hold their values, on a V100's statement, on
// one stating a quarter of its registers, on one whose kernels are capped
// at 192 a thread and on one stating no register file: a group that leaves
// a lane more values than its registers hold spills, and a smaller one
// reads the history once a group.
func TestGroupFollowsTheLaneRegisters(t *testing.T) {
	w := mainWorkgroups()
	v100 := Device{Kind: DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Shared: 98304, ExactDiv: true, Regs: 32, ThreadRegs: 255}
	small := v100
	small.Regs = 8
	capped := v100
	capped.ThreadRegs = 192
	unstated := v100
	unstated.Regs = 0
	cases := []struct {
		d     Device
		h     Heads
		group int
	}{
		{v100, Heads{Rows: 1, Query: 32, Key: 8, Dim: 128, Seqs: 1}, 4},
		{v100, Heads{Rows: 1, Query: 32, Key: 8, Dim: 64, Seqs: 1}, 4},
		{v100, Heads{Rows: 1, Query: 10, Key: 2, Dim: 128, Seqs: 1}, 5},
		{v100, Heads{Rows: 1, Query: 12, Key: 2, Dim: 128, Seqs: 1}, 3},
		{v100, Heads{Rows: 1, Query: 64, Key: 8, Dim: 64, Seqs: 1}, 4},
		{v100, Heads{Rows: 1, Query: 28, Key: 4, Dim: 128, Seqs: 1}, 1},
		{small, Heads{Rows: 1, Query: 32, Key: 8, Dim: 128, Seqs: 1}, 1},
		{capped, Heads{Rows: 1, Query: 12, Key: 2, Dim: 128, Seqs: 1}, 3},
		{capped, Heads{Rows: 1, Query: 32, Key: 8, Dim: 128, Seqs: 1}, 2},
		{unstated, Heads{Rows: 1, Query: 10, Key: 2, Dim: 128, Seqs: 1}, 1},
		{unstated, Heads{Rows: 1, Query: 32, Key: 8, Dim: 128, Seqs: 1}, 4},
		{unstated, Heads{Rows: 1, Query: 12, Key: 2, Dim: 128, Seqs: 1}, 3},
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

// TestGroupPicksByHeads states the group each head geometry takes on a
// V100's statement and on a device stating no register file: only a group
// whose values a lane falls between unstatedLaneValues and what the V100's
// registers hold moves (five heads of 32 values: 40 query heads over 8).
func TestGroupPicksByHeads(t *testing.T) {
	w := mainWorkgroups()
	v100 := Device{Kind: DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Shared: 98304, ExactDiv: true, Regs: 32, ThreadRegs: 255}
	unstated := v100
	unstated.Regs = 0
	for _, c := range []struct {
		q, kv, dim, stated, unstated int
	}{
		{32, 8, 128, 4, 4}, {32, 8, 64, 4, 4}, {24, 8, 128, 3, 3}, {16, 8, 128, 2, 2}, {12, 2, 128, 3, 3},
		{28, 4, 128, 1, 1}, {8, 4, 256, 2, 2}, {16, 8, 256, 2, 2}, {32, 32, 96, 1, 1}, {64, 8, 64, 4, 4},
		{64, 8, 128, 4, 4}, {40, 8, 128, 5, 1},
	} {
		h := Heads{Rows: 1, Query: c.q, Key: c.kv, Dim: c.dim, Seqs: 1}
		if g := w.geometry(h, v100).group; g != c.stated {
			t.Errorf("%dq%dkv%dd on a V100: a group of %d, want %d", c.q, c.kv, c.dim, g, c.stated)
		}
		if g := w.geometry(h, unstated).group; g != c.unstated {
			t.Errorf("%dq%dkv%dd stating no registers: a group of %d, want %d", c.q, c.kv, c.dim, g, c.unstated)
		}
	}
}
