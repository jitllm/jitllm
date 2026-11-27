//go:build linux

package backend

import (
	"syscall"
	"unsafe"
)

// preferNode makes the calling thread's new pages prefer NUMA node n, and
// returns what gives the thread its default policy back. The caller holds
// the thread (runtime.LockOSThread) across both. A thread under a policy
// someone chose (numactl, a parent) keeps it, and so does a node that is
// not one.
func preferNode(n int) (restore func()) {
	none := func() {}
	if n < 0 || n >= 64 {
		return none
	}
	var mode int32
	if _, _, e := syscall.RawSyscall6(syscall.SYS_GET_MEMPOLICY, uintptr(unsafe.Pointer(&mode)), 0, 0, 0, 0, 0); e != 0 || mode != 0 {
		return none
	}
	const mpolPreferred = 1
	mask := uint64(1) << n
	if _, _, e := syscall.RawSyscall(syscall.SYS_SET_MEMPOLICY, mpolPreferred, uintptr(unsafe.Pointer(&mask)), 64); e != 0 {
		return none
	}
	return func() { syscall.RawSyscall(syscall.SYS_SET_MEMPOLICY, 0, 0, 0) }
}
