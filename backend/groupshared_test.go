package backend

import (
	"strconv"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
)

// specMinWorkgroupShared is the Vulkan specification's floor on
// maxComputeSharedMemorySize: every conformant device lets one workgroup
// declare at least this much.
const specMinWorkgroupShared = 16384

// hidesItsLimits carries nothing but Device's own methods, so GroupShared
// must read 0 through it whatever the device underneath states: the gate's
// negative control, in the same process as its positive one.
type hidesItsLimits struct{ Device }

// TestVulkanStatesTheMemoryAWorkgroupMayDeclare holds every Vulkan device to
// stating the bytes one workgroup may declare (GroupMemoryDevice, from
// maxComputeSharedMemorySize, whose reading vulkan.TestWorkGroupCountIsReadFromTheDriver
// already holds to vulkaninfo's).
//
// The backend surfaced that limit nowhere, so composer.Device.Shared was 0 on
// every Vulkan device in production too and a form's workgroup memory was
// sized by the profile's own constant: on a device whose workgroups hold the
// specification's floor, the composer would form a stage the device cannot
// run. CUDA and Metal state the unit's pool instead and keep stating it; a
// device stating neither is what this gate names.
func TestVulkanStatesTheMemoryAWorkgroupMayDeclare(t *testing.T) {
	infos, err := VulkanDevicesWith(Opts{Admit: testdevices.Admit()})
	if err != nil || len(infos) == 0 {
		t.Skipf("no Vulkan device: %v -- this gate proved nothing", err)
	}
	checked := 0
	for _, in := range infos {
		if !testdevices.Has(t, "vulkan", in.Index) {
			continue
		}
		d, err := OpenVulkanWith(strconv.Itoa(in.Index), Opts{Admit: testdevices.Admit()})
		if err != nil {
			t.Logf("vulkan:%d would not open: %v", in.Index, err)
			continue
		}
		name, got, blind, lim := d.Name(), GroupShared(d), GroupShared(hidesItsLimits{d}), LimitsOf(d)
		pool := 0
		if s, ok := d.(SharedMemoryDevice); ok {
			pool = s.SharedPerMultiprocessor()
		}
		d.Close()
		switch {
		case got < specMinWorkgroupShared:
			t.Errorf("%s: states %d bytes a workgroup, below the specification's floor of %d: the limit reaches the device nowhere",
				name, got, specMinWorkgroupShared)
		case blind != 0:
			t.Errorf("%s: a Device hiding GroupMemoryDevice read %d bytes a workgroup: this gate does not discriminate", name, blind)
		case lim.GroupShared != got:
			t.Errorf("%s: LimitsOf states %d bytes a workgroup, the device itself %d", name, lim.GroupShared, got)
		default:
			t.Logf("%s: %d bytes a workgroup, %d a unit (0 where the API states no pool)", name, got, pool)
			checked++
		}
	}
	if checked == 0 && !t.Failed() {
		t.Skip("no Vulkan device opened -- this gate proved nothing")
	}
}
