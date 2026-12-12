//go:build windows

package sched

import (
	"syscall"
	"unsafe"
)

// MemWatch reads GlobalMemoryStatusEx, resolved once.
type MemWatch struct {
	proc *syscall.LazyProc
	ms   memoryStatusEx
}

func NewMemWatch() *MemWatch {
	return &MemWatch{proc: syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")}
}

// Read is the physical memory available and installed.
func (w *MemWatch) Read() (free, total uint64) {
	w.ms = memoryStatusEx{length: uint32(unsafe.Sizeof(memoryStatusEx{}))}
	if r, _, _ := w.proc.Call(uintptr(unsafe.Pointer(&w.ms))); r == 0 || w.ms.availPhys > w.ms.totalPhys {
		return 0, 0
	}
	return w.ms.availPhys, w.ms.totalPhys
}

func (w *MemWatch) Close() {}
