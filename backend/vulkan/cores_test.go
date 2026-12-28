package vulkan

import (
	"slices"
	"strconv"
	"testing"
)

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

// TestAnAdvertisedCoreCountIsRead holds every device whose driver advertises
// VK_NV_shader_sm_builtins or VK_AMD_shader_core_properties to stating its
// compute units through it, and one advertising neither (lavapipe, a
// paravirtual card) to stating none: a gate that skips a device for stating
// no units skips only a driver that has none to state.
func TestAnAdvertisedCoreCountIsRead(t *testing.T) {
	d := openInstance(t)
	cands, err := d.enumerate()
	if err != nil {
		t.Fatalf("enumerate: %v", err)
	}
	ran := 0
	for _, want := range cands {
		if want.family == noFamily {
			continue
		}
		t.Run(strconv.Itoa(want.idx)+"/"+want.name, func(t *testing.T) {
			c, err := OpenDeviceWith("", Config{Device: strconv.Itoa(want.idx)})
			if err != nil {
				t.Fatalf("Open pinned to %d: %v", want.idx, err)
			}
			defer c.Close()
			ran++
			var advertised []string
			for _, ext := range []string{extSMBuiltins, extAMDCoreProps} {
				ok, err := c.l.hasExtension(c.phys, ext)
				if err != nil {
					t.Fatal(err)
				}
				if ok {
					advertised = append(advertised, ext)
				}
			}
			n, from := c.Cores()
			t.Logf("%s: %d units from %q; advertises %v", c.Name(), n, from, advertised)
			switch {
			case len(advertised) > 0 && c.apiVer >= apiVersionForProps && (n <= 0 || !slices.Contains(advertised, from)):
				t.Fatalf("the driver advertises %v and the device states %d units from %q", advertised, n, from)
			case len(advertised) == 0 && (n != 0 || from != ""):
				t.Fatalf("no core-count extension, and the device states %d units from %q", n, from)
			}
		})
	}
	if ran == 0 {
		t.Skip("no Vulkan device with a compute queue here")
	}
}
