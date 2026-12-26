package composer

import (
	"strings"
	"testing"
)

// A device stating the most workgroup memory one workgroup declares
// (Device.GroupShared, Vulkan's maxComputeSharedMemorySize) has a kernel
// declaring more refused at lowering, where a unit's memory alone admits it.
func TestLoweringRefusesPastTheGroupsMemory(t *testing.T) {
	unit := Device{Kind: DeviceGPU, Slots: 5120, Lanes: 32, Units: 80}
	limit := 48 << 10
	for _, words := range []int{4 << 10, 12 << 10, 16 << 10} {
		over := 4*words > limit
		for _, d := range []Device{unit, {Kind: DeviceGPU, Slots: 5120, Lanes: 32, Units: 80, GroupShared: limit}} {
			_, err := ResidentWalk(d, 256, words, 4, 1024)
			switch {
			case d.GroupShared == 0 && err != nil:
				t.Errorf("%d words, no group limit: %v", words, err)
			case d.GroupShared > 0 && over && (err == nil || !strings.Contains(err.Error(), "workgroup memory")):
				t.Errorf("%d words past a %d-byte group limit: lowered (%v)", words, limit, err)
			case d.GroupShared > 0 && !over && err != nil:
				t.Errorf("%d words within a %d-byte group limit: %v", words, limit, err)
			}
		}
	}
	if g := (Device{Shared: 96 << 10, GroupShared: limit}).groupShared(); g != limit {
		t.Errorf("a unit's 96 KiB beside a group's 48 KiB bounds a workgroup at %d", g)
	}
	if g := (Device{Shared: 32 << 10, GroupShared: limit}).groupShared(); g != 32<<10 {
		t.Errorf("a unit's 32 KiB beside a group's 48 KiB bounds a workgroup at %d", g)
	}
}
