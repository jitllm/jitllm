package server

import (
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// otherProgram opens the card spec names a second time, outside every
// tier: what another program holding memory on it looks like to the server.
func otherProgram(t *testing.T, spec string) backend.Device {
	t.Helper()
	api, sel, _ := strings.Cut(spec, ":")
	var d backend.Device
	var err error
	switch api {
	case "cuda":
		n, aerr := strconv.Atoi(sel)
		if aerr != nil {
			t.Fatalf("%s: want cuda:N", spec)
		}
		d, err = backend.OpenCUDAWith(n, backend.Opts{Admit: testdevices.Admit()})
	case "vulkan":
		d, err = backend.OpenVulkanWith(sel, backend.Opts{Admit: testdevices.Admit()})
	default:
		t.Skipf("%s: the other program opens CUDA or Vulkan devices by ordinal", spec)
	}
	if err != nil || d == nil {
		t.Skipf("%s: no device to hold memory on: %v", spec, err)
	}
	return d
}

// holding is memory the other program holds, in 256 MiB buffers.
type holding struct {
	d     backend.Device
	bufs  []backend.Buf
	sizes []uint64
}

// take allocates one buffer of n bytes, false when the card refuses it.
func (h *holding) take(n uint64) bool {
	b, err := h.d.Alloc(int(n))
	if err != nil {
		return false
	}
	h.bufs, h.sizes = append(h.bufs, b), append(h.sizes, n)
	return true
}

// leave takes the card down to n bytes free: 256 MiB buffers, then one for
// the rest.
func (h *holding) leave(n uint64) {
	for h.free() > n+256<<20 && h.take(256<<20) {
	}
	if f := h.free(); f > n {
		h.take(f - n)
	}
}

// release frees the last n bytes' worth of buffers.
func (h *holding) release(n uint64) {
	for n > 0 && len(h.bufs) > 0 {
		i := len(h.bufs) - 1
		h.bufs[i].Free()
		n -= min(n, h.sizes[i])
		h.bufs, h.sizes = h.bufs[:i], h.sizes[:i]
	}
}

func (h *holding) free() uint64 {
	f, _, err := h.d.Mem()
	if err != nil {
		return 0
	}
	return f
}
