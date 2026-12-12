package offheap

import (
	"syscall"
	"unsafe"
)

// MappingName is what /proc/<pid>/maps calls every mapping this package
// makes, "[anon:jitllm]": the engine's host memory told apart from the Go
// runtime's and a driver's, by name, for a leak gate and for a person
// reading the process.
const MappingName = "jitllm"

// name labels b's mapping MappingName. A kernel without anonymous-mapping
// names (before 5.17, or built without them) refuses, and the mapping stays
// unnamed.
func name(b []byte) {
	if len(b) == 0 {
		return
	}
	n := [len(MappingName) + 1]byte{}
	copy(n[:], MappingName)
	const prSetVMA, prSetVMAAnonName = 0x53564d41, 0
	syscall.Syscall6(syscall.SYS_PRCTL, prSetVMA, prSetVMAAnonName,
		uintptr(unsafe.Pointer(unsafe.SliceData(b))), uintptr(len(b)), uintptr(unsafe.Pointer(&n[0])), 0)
}
