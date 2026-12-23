package vulkan

import (
	"runtime"
	"strconv"
	"testing"
)

// readDotDirect is what the device answers when the features struct is chained
// onto vkGetPhysicalDeviceFeatures2 by hand: the independent arm readDotProduct
// is checked against.
func readDotDirect(t *testing.T, c *Ctx) uint32 {
	t.Helper()
	df := onHeap[dotFeat]()
	df.sType = stDotProdFeat
	f2 := physFeat2{sType: stPhysDevFeat2, pNext: uintptr(up(df))}
	c.l.vkGetPhysicalDeviceFeatures2(c.phys, up(&f2))
	on := df.on
	runtime.KeepAlive(df)
	return on
}

// TestTheDotProductIsReadFromTheDevice: Dot() is what the physical device
// states, not a constant. Every driver on the boxes here reports 1.3 or more
// and states the feature, so this arm shows the read AGREES with the hardcoded
// VK_TRUE it replaced -- which is exactly why the assertion was invisible; the
// arms below force the versions no device here reports.
func TestTheDotProductIsReadFromTheDevice(t *testing.T) {
	c, err := Open()
	if err != nil {
		t.Skipf("no Vulkan device: %v", err)
	}
	defer c.Close()

	has, err := c.l.hasExtension(c.phys, extShaderIntegerDotProduct)
	if err != nil {
		t.Fatalf("hasExtension: %v", err)
	}
	var props physProps
	c.l.vkGetPhysicalDeviceProperties(c.phys, up(&props))
	if c.APIVersion() != props.apiVer {
		t.Errorf("APIVersion() = %#x, the device reports %#x", c.APIVersion(), props.apiVer)
	}
	t.Logf("%s: device apiVersion %d.%d.%d, %s present=%v, shaderIntegerDotProduct=%d, Dot()=%v",
		c.Name(), props.apiVer>>22, (props.apiVer>>12)&0x3ff, props.apiVer&0xfff,
		extShaderIntegerDotProduct, has, readDotDirect(t, c), c.Dot())

	if props.apiVer < apiVersion13 && !has {
		if c.Dot() {
			t.Fatalf("%s is below 1.3 and offers no %s, and Dot() is true",
				c.Name(), extShaderIntegerDotProduct)
		}
		return
	}
	if want := readDotDirect(t, c) == 1; c.Dot() != want {
		t.Errorf("Dot() = %v, the device states shaderIntegerDotProduct = %v", c.Dot(), want)
	}
}

// TestOpenBelowThirteenReadsTheExtension runs the pre-1.3 path: the feature is
// no longer core, so it is read through VK_KHR_shader_integer_dot_product and
// the extension is enabled on the logical device. A 1.3-or-later driver cannot
// reach this line of the open without Config.APIVersion.
//
// That the extension is ENABLED and not merely read is the validation layer's
// to say -- a feature struct chained onto a device below 1.3 without it is
// invalid usage -- so run this under VK_LAYER_KHRONOS_validation:
//
//	VK_LAYER_PATH=<layer dir> VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
func TestOpenBelowThirteenReadsTheExtension(t *testing.T) {
	plain, err := Open()
	if err != nil {
		t.Skipf("no Vulkan device: %v", err)
	}
	var props physProps
	plain.l.vkGetPhysicalDeviceProperties(plain.phys, up(&props))
	idx, dot := plain.Index(), plain.Dot()
	plain.Close()

	if props.apiVer < apiVersion13 {
		t.Skipf("this device already reports %d.%d, so the plain open is this arm",
			props.apiVer>>22, (props.apiVer>>12)&0x3ff)
	}

	c, err := OpenDeviceWith(strconv.Itoa(idx), Config{APIVersion: apiVersion12})
	if err != nil {
		t.Fatalf("OpenDeviceWith(APIVersion 1.2): %v", err)
	}
	defer c.Close()
	if c.APIVersion() != apiVersion12 {
		t.Fatalf("APIVersion() = %#x, the cap was not taken", c.APIVersion())
	}
	has, err := c.l.hasExtension(c.phys, extShaderIntegerDotProduct)
	if err != nil {
		t.Fatalf("hasExtension: %v", err)
	}
	if !has {
		t.Skipf("%s offers no %s to read the feature from below 1.3", c.Name(), extShaderIntegerDotProduct)
	}
	if !c.Dot() {
		t.Errorf("Dot() is false at a forced 1.2 while %s is present and the device stated "+
			"shaderIntegerDotProduct = %d: the extension path does not read it",
			extShaderIntegerDotProduct, readDotDirect(t, c))
	}
	if c.Dot() != dot {
		t.Errorf("Dot() = %v at a forced 1.2 and %v at the device's own version", c.Dot(), dot)
	}
}

// TestOpenWithNoFeatureQueryStatesNoDotProduct runs the floor: at a forced 1.0
// there is no vkGetPhysicalDeviceFeatures2 to ask with, so nothing may be
// claimed. The device still OPENS -- it is a device that cannot run one kernel
// form, not a device that is gone -- and the kernel is refused by name in
// backend (TestVulkanRefusesAnInt8DotWithoutTheFeature).
func TestOpenWithNoFeatureQueryStatesNoDotProduct(t *testing.T) {
	plain, err := Open()
	if err != nil {
		t.Skipf("no Vulkan device: %v", err)
	}
	idx := plain.Index()
	plain.Close()

	c, err := OpenDeviceWith(strconv.Itoa(idx), Config{APIVersion: 1 << 22})
	if err != nil {
		t.Fatalf("OpenDeviceWith(APIVersion 1.0): %v; a device that states no feature is a "+
			"device that declines a kernel, not one that cannot be opened", err)
	}
	defer c.Close()
	if c.APIVersion() != 1<<22 {
		t.Fatalf("APIVersion() = %#x, the cap was not taken", c.APIVersion())
	}
	if c.Dot() {
		t.Errorf("Dot() is true at a forced 1.0, where there is no features query to read it with")
	}
	if c.l.readDotProduct(c.phys, 1<<22, true) {
		t.Errorf("readDotProduct claims the feature below Vulkan 1.1, where there is no " +
			"vkGetPhysicalDeviceFeatures2 to read it with")
	}
}
