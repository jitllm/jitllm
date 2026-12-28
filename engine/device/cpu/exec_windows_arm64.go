package cpu

import (
	"fmt"
	"runtime"
	"sync/atomic"
	"syscall"
	"unsafe"
)

// W^X on windows/arm64, which jit.Block does not support (exec.go is every
// other platform's): allocate read/write, copy, then flip to execute+read.
// The page is never simultaneously writable and executable. VirtualAlloc and
// VirtualProtect are reached through kernel32 with syscall.NewLazyDLL, to stay
// inside the standard library.
//
// FlushInstructionCache is required: arm64's instruction cache is not coherent
// with its data cache, and stale instruction bytes fault at a plausible
// address.

// kernel32 is the named kernel32.dll entry point, resolved when first called.
// A map and a close are the only callers, so nothing is kept between them.
func kernel32(name string) *syscall.LazyProc {
	return syscall.NewLazyDLL("kernel32.dll").NewProc(name)
}

const (
	memCommit       = 0x1000
	memReserve      = 0x2000
	memRelease      = 0x8000
	pageReadWrite   = 0x04
	pageExecuteRead = 0x20
)

// Code is mapped, executable machine code.
type Code struct {
	addr  uintptr
	entry *byte
	Size  int
	// Name is the code's name (Target.MapNamed). Windows samplers do not read a
	// perf-style JIT map, so it is recorded and otherwise unused.
	Name string
	// live is the Target's count of its live codes (Target.Live).
	live *atomic.Int64
}

func mapExec(code []byte) (*Code, error) {
	if len(code) == 0 {
		return nil, fmt.Errorf("jit: refusing to map empty code")
	}
	addr, _, err := kernel32("VirtualAlloc").Call(0, uintptr(len(code)),
		memCommit|memReserve, pageReadWrite)
	if addr == 0 {
		return nil, fmt.Errorf("jit: VirtualAlloc %d bytes: %w", len(code), err)
	}
	copy(unsafe.Slice((*byte)(unsafe.Add(nil, addr)), len(code)), code)

	var old uint32
	ok, _, err := kernel32("VirtualProtect").Call(addr, uintptr(len(code)),
		pageExecuteRead, uintptr(unsafe.Pointer(&old)))
	if ok == 0 {
		kernel32("VirtualFree").Call(addr, 0, memRelease)
		return nil, fmt.Errorf("jit: VirtualProtect: %w", err)
	}
	proc, _, _ := kernel32("GetCurrentProcess").Call()
	kernel32("FlushInstructionCache").Call(proc, addr, uintptr(len(code)))

	c := &Code{addr: addr, entry: (*byte)(unsafe.Add(nil, addr)), Size: len(code)}
	// A leaked RX mapping is not reclaimed by the GC on its own.
	runtime.SetFinalizer(c, func(c *Code) { c.Close() })
	return c, nil
}

// Close releases the code. Calling it while a kernel is running is a crash, so
// the caller owns that ordering.
func (c *Code) Close() error {
	if c.addr == 0 {
		return nil
	}
	addr := c.addr
	c.addr, c.entry = 0, nil
	runtime.SetFinalizer(c, nil)
	if c.live != nil {
		c.live.Add(-1)
	}
	if ok, _, err := kernel32("VirtualFree").Call(addr, 0, memRelease); ok == 0 {
		return fmt.Errorf("jit: VirtualFree: %w", err)
	}
	return nil
}
