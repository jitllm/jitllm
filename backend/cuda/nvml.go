package cuda

import (
	"fmt"
	"unsafe"

	"github.com/samyfodil/jit/cfunc"
)

// nvml is the NVIDIA Management Library, bound for two figures the CUDA
// driver does not state: the clock a card's multiprocessors reach, and the
// memory a card has free before this process holds a context on it.
// CU_DEVICE_ATTRIBUTE_CLOCK_RATE is the card's rated boost clock, which GPU
// Boost runs past where power and temperature allow: an RTX 4070 states
// 2490 MHz there, runs its units at 2820 under a probe and reaches 3120,
// what nvmlDeviceGetMaxClockInfo states. A V100 states 1530 MHz both ways.
type nvml struct {
	init     func() int32
	shutdown func() int32
	byUUID   func(*byte, *unsafe.Pointer) int32
	maxClock func(unsafe.Pointer, uint32, *uint32) int32
	// memInfo is nvmlDeviceGetMemoryInfo, nil where NVML lacks it.
	memInfo func(unsafe.Pointer, *nvmlMemory) int32
}

// nvmlMemory is nvmlMemory_t: a card's memory in bytes, counted across every
// process on it.
type nvmlMemory struct{ total, free, used uint64 }

// nvmlClockSM is NVML_CLOCK_SM, the multiprocessors' clock.
const nvmlClockSM = 1

// nvmlNames is every name NVML ships under, in the order they are tried:
// beside the driver on Linux and WSL, nvml.dll in System32 on Windows.
func nvmlNames() []string {
	return []string{"libnvidia-ml.so.1", "libnvidia-ml.so", "/usr/lib/wsl/lib/libnvidia-ml.so.1", "nvml.dll"}
}

// loadNVML binds NVML, or is nil where no NVML loads or one lacks a call:
// a card is then priced at the driver's clock.
func loadNVML() *nvml {
	lib, err := cfunc.Open(nvmlNames()...)
	if err != nil {
		return nil
	}
	for _, name := range []string{"nvmlInit_v2", "nvmlShutdown", "nvmlDeviceGetHandleByUUID", "nvmlDeviceGetMaxClockInfo"} {
		if !lib.Has(name) {
			return nil
		}
	}
	n := &nvml{
		init:     cfunc.Fn0[int32](lib, "nvmlInit_v2"),
		shutdown: cfunc.Fn0[int32](lib, "nvmlShutdown"),
		byUUID:   cfunc.Fn2[int32, *byte, *unsafe.Pointer](lib, "nvmlDeviceGetHandleByUUID"),
		maxClock: cfunc.Fn3[int32, unsafe.Pointer, uint32, *uint32](lib, "nvmlDeviceGetMaxClockInfo"),
	}
	if lib.Has("nvmlDeviceGetMemoryInfo") {
		n.memInfo = cfunc.Fn2[int32, unsafe.Pointer, *nvmlMemory](lib, "nvmlDeviceGetMemoryInfo")
	}
	return n
}

// freeBytes is the memory free on the card uuid names, as NVML states it
// with no context of this process on it; false where there is no NVML, no
// UUID, or NVML does not know the card.
func (n *nvml) freeBytes(uuid [UUIDSize]byte, ok bool) (uint64, bool) {
	if n == nil || n.memInfo == nil || !ok || n.init() != 0 {
		return 0, false
	}
	defer n.shutdown()
	s := append([]byte(nvmlUUID(uuid)), 0)
	var h unsafe.Pointer
	var m nvmlMemory
	if n.byUUID(&s[0], &h) != 0 || n.memInfo(h, &m) != 0 {
		return 0, false
	}
	return m.free, true
}

// maxClockKHz is the most the multiprocessors of the card uuid names issue
// at, in kHz, as NVML states it; 0 where there is no NVML, no UUID, or NVML
// does not know the card or will not say (a MIG instance's UUID names no
// card NVML clocks).
func (n *nvml) maxClockKHz(uuid [UUIDSize]byte, ok bool) int {
	if n == nil || !ok || n.init() != 0 {
		return 0
	}
	defer n.shutdown()
	s := append([]byte(nvmlUUID(uuid)), 0)
	var h unsafe.Pointer
	var mhz uint32
	if n.byUUID(&s[0], &h) != 0 || n.maxClock(h, nvmlClockSM, &mhz) != 0 {
		return 0
	}
	return int(mhz) * 1000
}

// nvmlUUID is a card's UUID as NVML and nvidia-smi spell it.
func nvmlUUID(u [UUIDSize]byte) string {
	return fmt.Sprintf("GPU-%x-%x-%x-%x-%x", u[0:4], u[4:6], u[6:8], u[8:10], u[10:16])
}
