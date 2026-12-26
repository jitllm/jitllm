package backend

import (
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend/vulkan"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testlock"
)

// dot4Kernel is one int8 dot product, the smallest kernel whose SPIR-V declares
// DotProductKHR and SPV_KHR_integer_dot_product.
func dot4Kernel(t *testing.T) *ir.Kernel {
	t.Helper()
	b := ir.New("dot4_feature", [3]int{32, 1, 1})
	pQ := b.Param("q", ir.U32)
	pOut := b.Param("out", ir.I32)
	tid := b.TID()
	q := b.Load(ir.U32, pQ, tid, 0)
	b.Store(pOut, tid, b.Dot4(q, q, b.Const(ir.I32, 0)), 0)
	k, err := b.Done()
	if err != nil {
		t.Fatalf("building the dot4 kernel: %v", err)
	}
	return k
}

// TestVulkanRefusesAnInt8DotWithoutTheFeature is the pair to
// vulkan.TestOpenWithNoFeatureQueryStatesNoDotProduct: a device whose
// shaderIntegerDotProduct the open could not read still opens, and the kernel
// that stands on it is declined BY NAME rather than compiled and launched.
//
// Config.APIVersion is how the arm is reached. Every driver on the boxes here
// reports 1.3 or more, where the feature is core and present, so without the
// cap neither this test nor any other can see the path: that is the whole
// reason the unconditional VK_TRUE survived.
func TestVulkanRefusesAnInt8DotWithoutTheFeature(t *testing.T) {
	testlock.GPU(t)
	infos, err := VulkanDevicesWith(Opts{Admit: testdevices.Admit()})
	if err != nil || len(infos) == 0 {
		t.Skipf("no Vulkan device: %v", err)
	}
	idx := strconv.Itoa(infos[0].Index)
	k := dot4Kernel(t)

	// The control arm first: at the device's own version the kernel compiles,
	// so a refusal below is the feature and not the kernel.
	plain, err := openVulkan(Opts{Admit: testdevices.Admit(), Vulkan: vulkan.Config{Device: idx}})
	if err != nil {
		t.Skipf("no Vulkan device to open: %v", err)
	}
	kern, err := plain.Compile(k)
	if err != nil {
		plain.Close()
		t.Fatalf("%s declined the int8 dot at its own API version: %v", plain.Name(), err)
	}
	kern.Close()
	plain.Close()

	// Forced to 1.0 there is no vkGetPhysicalDeviceFeatures2 to read the
	// feature with, so the device states none.
	d, err := openVulkan(Opts{Admit: testdevices.Admit(),
		Vulkan: vulkan.Config{Device: idx, APIVersion: 1 << 22}})
	if err != nil {
		t.Fatalf("openVulkan at a forced 1.0: %v; a device that states no feature declines a "+
			"kernel, it does not vanish", err)
	}
	defer d.Close()

	kern, err = d.Compile(k)
	if err == nil {
		kern.Close()
		t.Fatalf("%s compiled an int8 dot while stating no shaderIntegerDotProduct", d.Name())
	}
	for _, want := range []string{"dot4_feature", "shaderIntegerDotProduct", extName} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("the refusal %q does not name %s", err, want)
		}
	}
	t.Logf("declined by name: %v", err)
}

// extName is the extension the refusal must name, spelled here so the gate
// fails if the production spelling drifts.
const extName = "VK_KHR_shader_integer_dot_product"
