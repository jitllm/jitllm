package composer

import "testing"

// TestSplitWaveLeavesEachPartitionItsKeys forms a decode's split on a V100's
// statement: at a long history the partitions fill the last wave of the
// workgroups the units hold, and at a short one each partition keeps
// PerSplit keys -- a prompt's rows each take a decode's partials, so a fill
// of twenty partitions over 64 keys cost a card a third of its room.
func TestSplitWaveLeavesEachPartitionItsKeys(t *testing.T) {
	w := mainWorkgroups()
	d := Device{Kind: DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Shared: 98304, GroupShared: 98304, ExactDiv: true, Regs: 32}
	h := Heads{Rows: 1, Query: 32, Key: 4, Dim: 64, Seqs: 1}
	g := w.geometry(h, d)
	groups := h.Query / g.group
	wave := w.wave(g, h, d)
	if wave <= 0 {
		t.Fatal("the device states its units and memory, and no wave was read")
	}
	for _, keys := range []int{64, 128, 512, 4096, 16384} {
		S := w.splits(g, h, keys, d)
		if S > 1 && S > keys/w.PerSplit {
			t.Errorf("%d keys: %d partitions of %d keys each, under PerSplit %d", keys, S, keys/S, w.PerSplit)
		}
		if keys >= 4096 && groups*S%wave != 0 {
			t.Errorf("%d keys: %d partitions of %d groups leave the last of the %d-workgroup waves part empty", keys, S, groups, wave)
		}
		t.Logf("%d keys: %d partitions, %d workgroups, waves of %d", keys, S, groups*S, wave)
	}
}
