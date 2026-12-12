//go:build darwin

package sched

import (
	"syscall"
	"unsafe"
)

// MemWatch reads kern.memorystatus_level through its MIB, resolved once, so
// a read allocates nothing; free is the physical memory times that level, as
// Budget reads it.
type MemWatch struct {
	mib   [12]int32
	n     uintptr
	total uint64
}

func NewMemWatch() *MemWatch {
	w := &MemWatch{total: darwinMemsize()}
	// sysctl {0, 3} turns a name into its MIB (sysctl(3)'s name2oid).
	name := []byte("kern.memorystatus_level")
	q := [2]int32{0, 3}
	size := uintptr(len(w.mib) * 4)
	if _, _, e := syscall.Syscall6(syscall.SYS___SYSCTL, uintptr(unsafe.Pointer(&q[0])), 2,
		uintptr(unsafe.Pointer(&w.mib[0])), uintptr(unsafe.Pointer(&size)),
		uintptr(unsafe.Pointer(&name[0])), uintptr(len(name))); e == 0 {
		w.n = size / 4
	}
	return w
}

// Read is the memory available and installed, 0 when the sysctl failed.
func (w *MemWatch) Read() (free, total uint64) {
	if w.n == 0 || w.total == 0 {
		return 0, 0
	}
	var level uint32
	size := uintptr(4)
	if _, _, e := syscall.Syscall6(syscall.SYS___SYSCTL, uintptr(unsafe.Pointer(&w.mib[0])), w.n,
		uintptr(unsafe.Pointer(&level)), uintptr(unsafe.Pointer(&size)), 0, 0); e != 0 || level == 0 || level > 100 {
		return 0, 0
	}
	return w.total / 100 * uint64(level), w.total
}

func (w *MemWatch) Close() {}
