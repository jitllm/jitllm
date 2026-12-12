//go:build windows

package sched

import (
	"syscall"
	"unsafe"
)

// MemWatch reads GlobalMemoryStatusEx, resolved once. The call goes through
// syscall.SyscallN, whose arguments stay on the frame: LazyProc.Call's
// variadic slice escapes and costs an allocation per read.
type MemWatch struct {
	addr uintptr
	ms   memoryStatusEx
}

func NewMemWatch() *MemWatch {
	p := syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")
	if p.Find() != nil {
		return &MemWatch{}
	}
	return &MemWatch{addr: p.Addr()}
}

// Read is the physical memory available and installed.
func (w *MemWatch) Read() (free, total uint64) {
	if w.addr == 0 {
		return 0, 0
	}
	w.ms = memoryStatusEx{length: uint32(unsafe.Sizeof(memoryStatusEx{}))}
	if r, _, _ := syscall.SyscallN(w.addr, uintptr(unsafe.Pointer(&w.ms))); r == 0 || w.ms.availPhys > w.ms.totalPhys {
		return 0, 0
	}
	return w.ms.availPhys, w.ms.totalPhys
}

func (w *MemWatch) Close() {}
