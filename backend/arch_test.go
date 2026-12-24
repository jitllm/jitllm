package backend

import "testing"

// TestFitMatchesTheDriver holds Arch.Fit to what a V100's driver reported
// for kernels of Llama 3.2 1B, Qwen3 0.6B and olmoe each compiled once
// (cuFuncGetAttribute and cuOccupancyMaxActiveBlocksPerMultiprocessor,
// through KernelResources): registers a thread, static and dynamic shared
// memory and workgroup, against the driver's widest workgroup (held to the
// .maxntid the kernel declares) and resident workgroups. The rows are
// limited by threads, by blocks, by registers and by shared memory.
func TestFitMatchesTheDriver(t *testing.T) {
	a, err := ArchOf("ptx", "sm_70")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		regs, shared, group int
		most, resident      int
	}{
		{15, 0, 128, 128, 16},
		{16, 0, 128, 128, 16},
		{21, 128, 32, 32, 32},
		{21, 768, 64, 64, 32},
		{21, 3072, 256, 256, 8},
		{22, 768, 64, 64, 32},
		{25, 1536, 128, 128, 16},
		{32, 4096, 1024, 1024, 2},
		{32, 8192, 1024, 1024, 2},
		{40, 0, 128, 128, 12},
		{255, 33548, 128, 128, 2},
	} {
		f := a.Fit(c.regs, c.shared, c.group)
		if most := min(f.MaxThreads, c.group); most != c.most || f.Resident != c.resident {
			t.Errorf("%d registers, %d shared bytes, %d threads: widest %d, resident %d; the driver's %d and %d",
				c.regs, c.shared, c.group, most, f.Resident, c.most, c.resident)
		}
	}
	// A kernel past the registers a workgroup may have: the driver refuses
	// its launch (cuda.go's GroupTooWide), and Fit holds none resident.
	if f := a.Fit(255, 0, 1024); f.MaxThreads != 256 || f.Resident != 0 {
		t.Errorf("255 registers, 1024 threads: widest %d, resident %d; want 256 and none", f.MaxThreads, f.Resident)
	}
}

// TestEveryArchIsWhole: every described architecture states the width, the
// workgroup and the threads a unit holds, which every reader of one needs,
// and an architecture of an API whose vendor documents the occupancy at all
// states every figure Fit and the offline device read -- so none of those is
// a zero standing for unknown.
func TestEveryArchIsWhole(t *testing.T) {
	for api, names := range Archs() {
		for _, n := range names {
			a, err := ArchOf(api, n)
			if err != nil {
				t.Fatal(err)
			}
			want := map[string]int{"lanes": a.Lanes, "groupThreads": a.GroupThreads, "unitThreads": a.UnitThreads}
			if a.UnitRegs > 0 {
				for what, v := range map[string]int{"threadRegs": a.ThreadRegs, "regGranule": a.RegGranule,
					"subPartitions": a.SubPartitions, "regsAllocated": a.RegsAllocated,
					"unitGroups": a.UnitGroups, "unitShared": a.UnitShared, "sharedGranule": a.SharedGranule} {
					want[what] = v
				}
			}
			for what, v := range want {
				if v <= 0 {
					t.Errorf("%s %s states no %s", api, n, what)
				}
			}
		}
	}
	if len(Archs()["ptx"]) == 0 {
		t.Fatal("no ptx architecture is described")
	}
}
