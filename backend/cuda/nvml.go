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

// nvmlCard is what NVML states of one card: the memory it has free, counted
// across every process on it (freeOK false where NVML would not say), and
// the most its multiprocessors issue at, in kHz (0 where NVML would not say:
// a MIG instance's UUID names no card NVML clocks).
type nvmlCard struct {
	free     uint64
	freeOK   bool
	clockKHz int
}

// card reads what NVML states of the card uuid names in one NVML session,
// the zero nvmlCard where there is no NVML, no UUID, or NVML does not know
// the card. A session costs tens of milliseconds (nvmlInit_v2), so an open
// takes one.
func (n *nvml) card(uuid [UUIDSize]byte, ok bool) nvmlCard {
	var c nvmlCard
	if n == nil || !ok || n.init() != 0 {
		return c
	}
	defer n.shutdown()
	s := append([]byte(nvmlUUID(uuid)), 0)
	var h unsafe.Pointer
	if n.byUUID(&s[0], &h) != 0 {
		return c
	}
	var m nvmlMemory
	if n.memInfo != nil && n.memInfo(h, &m) == 0 {
		c.free, c.freeOK = m.free, true
	}
	var mhz uint32
	if n.maxClock(h, nvmlClockSM, &mhz) == 0 {
		c.clockKHz = int(mhz) * 1000
	}
	return c
}

// nvmlUUID is a card's UUID as NVML and nvidia-smi spell it.
func nvmlUUID(u [UUIDSize]byte) string {
	return fmt.Sprintf("GPU-%x-%x-%x-%x-%x", u[0:4], u[4:6], u[6:8], u[8:10], u[10:16])
}
