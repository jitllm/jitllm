package server

import (
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// twoCards is testdevices.Take's two devices, for a gate that moves a model
// from one card to another: it skips unless the two are two physical cards by
// their identity, neither a software rasteriser. One card under two APIs, or
// one card beside a CPU Vulkan device, is two devices and one card.
func twoCards(t *testing.T) []string {
	t.Helper()
	specs := testdevices.Take(t, 2, "cuda:0,cuda:1")
	var ids [2]backend.Identity
	for i, spec := range specs {
		id, why := cardIdentity(spec)
		if why != "" {
			t.Skipf("SKIPPED, NOT PASSED: needs two physical cards, and of %v %s is none: %s", specs, spec, why)
		}
		ids[i] = id
	}
	if ids[0].Same(ids[1]) {
		t.Skipf("SKIPPED, NOT PASSED: needs two physical cards, and %v are one: %s", specs, ids[0])
	}
	t.Logf("two cards: %s is %s, %s is %s", specs[0], ids[0], specs[1], ids[1])
	return specs
}

// cardIdentity is the card spec ("cuda:1") names, or why it names none.
func cardIdentity(spec string) (backend.Identity, string) {
	api, sel, _ := strings.Cut(spec, ":")
	ord, err := strconv.Atoi(sel)
	if err != nil {
		return backend.Identity{}, "it names no ordinal"
	}
	opts := backend.Opts{Admit: testdevices.Admit()}
	var d backend.Device
	switch api {
	case "cuda":
		d, err = backend.OpenCUDAWith(ord, opts)
	case "hip":
		d, err = backend.OpenHIPWith(ord, opts)
	case "vulkan":
		infos, err := backend.VulkanDevicesWith(opts)
		if err != nil {
			return backend.Identity{}, err.Error()
		}
		for _, in := range infos {
			if in.Index != ord {
				continue
			}
			if in.Software {
				return backend.Identity{}, in.Name + " is a CPU device"
			}
			id := backend.UUIDIdentity(in.UUID[:], in.UUIDOK, "VkPhysicalDeviceIDProperties.deviceUUID")
			if !id.Known() {
				return id, "it states no identity"
			}
			return id, ""
		}
		return backend.Identity{}, "no such Vulkan device"
	default:
		return backend.Identity{}, "the backend has no second card"
	}
	if err != nil {
		return backend.Identity{}, err.Error()
	}
	defer d.Close()
	id := backend.IdentityOf(d)
	if !id.Known() {
		return id, "it states no identity"
	}
	return id, ""
}
