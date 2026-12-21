package vulkan

// The int8 dot product, which the kernels' OpSDot with PackedVectorFormat4x8Bit
// stands on (SPV_KHR_integer_dot_product, declared by composer/spirv).
//
// VkPhysicalDeviceShaderIntegerDotProductFeatures.shaderIntegerDotProduct is
// READ from the physical device and then asked for at vkCreateDevice, the way
// every other feature here is (readTileFeats, readSubgroups). It is core in
// Vulkan 1.3 and VK_KHR_shader_integer_dot_product before it; an instance
// created at 1.3 says nothing about what a physical device answers, and the
// specification's device-creation rules fail vkCreateDevice with
// VK_ERROR_FEATURE_NOT_PRESENT when a feature structure asks VK_TRUE for a
// feature the device does not state -- so asking unconditionally loses such a
// device to a driver error instead of naming what it lacks.

import "runtime"

const extShaderIntegerDotProduct = "VK_KHR_shader_integer_dot_product"

// readDotProduct is shaderIntegerDotProduct as this physical device states it.
//
// It can be asked only where vkGetPhysicalDeviceFeatures2 exists (Vulkan 1.1)
// and the device either reaches 1.3, where the feature is core, or offers the
// extension: chaining the struct onto a device that states neither is the same
// unstated query this function exists to avoid. A device that states neither
// states no feature, and the false here is a 0 read, not a guess.
func (l *Loader) readDotProduct(p PhysDevice, apiVer uint32, hasExt bool) bool {
	if l.vkGetPhysicalDeviceFeatures2 == nil || apiVer < apiVersion11 {
		return false
	}
	if apiVer < apiVersion13 && !hasExt {
		return false
	}
	df := onHeap[dotFeat]()
	df.sType = stDotProdFeat
	f2 := physFeat2{sType: stPhysDevFeat2, pNext: uintptr(up(df))}
	l.vkGetPhysicalDeviceFeatures2(p, up(&f2))
	on := df.on == 1
	runtime.KeepAlive(df)
	return on
}

// Dot reports whether shaderIntegerDotProduct was read from this device and
// enabled on it at vkCreateDevice.
//
// A false is a decline and not a slow path: the lowering emits OpSDot with no
// scalar twin, so a kernel that reaches a device without the feature is refused
// by name rather than left to compute whatever the driver makes of it.
func (c *Ctx) Dot() bool { return c.dot }

// APIVersion is the picked physical device's VkPhysicalDeviceProperties
// apiVersion -- the DEVICE's, not the instance's -- under any Config.APIVersion
// cap. It is what every "is this query core yet" decision at open reads.
func (c *Ctx) APIVersion() uint32 { return c.apiVer }
