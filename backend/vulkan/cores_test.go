package vulkan

import "testing"

// TestAMDRegsNeedTheirLimit holds VK_AMD_shader_core_properties' registers to
// a lane's share and its maxVgprAllocation, and states neither when any of
// the three is missing.
func TestAMDRegsNeedTheirLimit(t *testing.T) {
	for _, c := range []struct {
		perSimd, waves, most uint32
		regs, mostRegs       int
	}{
		{512, 10, 256, 51, 256}, {1536, 16, 512, 96, 512},
		{512, 10, 0, 0, 0}, {512, 0, 256, 0, 0}, {0, 10, 256, 0, 0},
	} {
		regs, most := amdRegs(c.perSimd, c.waves, c.most)
		if regs != c.regs || most != c.mostRegs {
			t.Errorf("amdRegs(%d, %d, %d) = %d, %d, want %d, %d", c.perSimd, c.waves, c.most, regs, most, c.regs, c.mostRegs)
		}
	}
}
