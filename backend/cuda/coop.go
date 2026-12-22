package cuda

import (
	"fmt"
	"structs"
	"unsafe"

	"github.com/samyfodil/jit/cfunc"
)

// attrCoopLaunch is CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH.
const attrCoopLaunch = 95

// launchAttrCooperative is CU_LAUNCH_ATTRIBUTE_COOPERATIVE.
const launchAttrCooperative = 2

// launchConfig is CUlaunchConfig, cuLaunchKernelEx's launch.
type launchConfig struct {
	_                      structs.HostLayout
	gridX, gridY, gridZ    uint32
	blockX, blockY, blockZ uint32
	shared                 uint32
	stream                 CUstream
	attrs                  *launchAttr
	nAttrs                 uint32
}

// launchAttr is CUlaunchAttribute: an id, padded to eight bytes, and its
// 64-byte value union; the cooperative attribute's value is an int.
type launchAttr struct {
	_     structs.HostLayout
	id    uint32
	_     uint32
	value [16]int32
}

func (drv *Driver) loadCoop(lib *cfunc.Lib) {
	if lib.Has("cuLaunchCooperativeKernel") {
		drv.cuLaunchCooperativeKernel = cfunc.Fn10[CUresult, CUfunc, uint32, uint32, uint32, uint32, uint32, uint32, uint32, CUstream, unsafe.Pointer](lib, "cuLaunchCooperativeKernel")
	}
	if lib.Has("cuLaunchKernelEx") {
		drv.cuLaunchKernelEx = cfunc.Fn4[CUresult, *launchConfig, CUfunc, unsafe.Pointer, unsafe.Pointer](lib, "cuLaunchKernelEx")
	}
	if lib.Has("cuOccupancyMaxActiveBlocksPerMultiprocessor") {
		drv.cuOccupancy = cfunc.Fn4[CUresult, *int32, CUfunc, int32, uint64](lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor")
	}
}

// Resident is how many blocks of block threads this module's kernel can have
// resident on the device at once: the occupancy calculator's blocks per
// multiprocessor (which counts the kernel's registers and shared memory) times
// the multiprocessor count. It is the most a cooperative launch may carry. An
// error says the device cannot launch cooperatively at all.
func (m *Module) Resident(block int) (int, error) {
	if !m.devCoop {
		return 0, fmt.Errorf("cuda: this device does not take a cooperative launch")
	}
	var n int32
	if err := m.drv.call(m.drv.cuOccupancy(&n, m.f, int32(block), uint64(m.dynShared)), "cuOccupancyMaxActiveBlocksPerMultiprocessor"); err != nil {
		return 0, err
	}
	return int(n) * m.sms, nil
}
