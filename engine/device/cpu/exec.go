//go:build !(windows && arm64)

package cpu

import (
	"fmt"
	"runtime"
	"sync/atomic"
	"unsafe"

	"github.com/samyfodil/jit"
)

// Code is mapped, executable machine code.
type Code struct {
	blk   *jit.Block
	entry *byte
	Size  int
	// Name is the code's name (Target.MapNamed): the symbol the perf map
	// reports on Linux, recorded and otherwise unused elsewhere.
	Name string
	// live is the Target's count of its live codes (Target.Live).
	live *atomic.Int64
}

// mapExec makes code executable in a block of its own: written while the
// block is read-write, then sealed read-execute, so no page is ever writable
// and executable at once. Sealing makes the new instructions visible to
// instruction fetch, which arm64 does not do by itself: Linux's CTR_EL0
// sequence, macOS's sys_icache_invalidate. A kernel pushes nothing and calls
// nothing, so it needs no Windows unwind information.
//
// On macOS an anonymous executable page kills the process at its first
// instruction fetch when the binary carries the hardened runtime without
// com.apple.security.cs.allow-unsigned-executable-memory; the release
// signature carries it.
func mapExec(code []byte) (*Code, error) {
	if len(code) == 0 {
		return nil, fmt.Errorf("jit: refusing to map empty code")
	}
	blk, err := jit.NewBlock(len(code))
	if err != nil {
		return nil, fmt.Errorf("jit: mapping %d bytes: %w", len(code), err)
	}
	at, err := blk.Add(code, nil)
	if err == nil {
		err = blk.Seal()
	}
	if err != nil {
		blk.Free()
		return nil, fmt.Errorf("jit: sealing %d bytes: %w", len(code), err)
	}
	c := &Code{blk: blk, entry: (*byte)(unsafe.Add(nil, at)), Size: len(code)}
	// A leaked block is not reclaimed by the GC on its own.
	runtime.SetFinalizer(c, func(c *Code) { c.Close() })
	return c, nil
}

// Close unmaps the code. Calling it while a kernel is running is a crash, so
// the caller owns that ordering.
func (c *Code) Close() error {
	if c.blk == nil {
		return nil
	}
	blk := c.blk
	c.blk, c.entry = nil, nil
	runtime.SetFinalizer(c, nil)
	if c.live != nil {
		c.live.Add(-1)
	}
	return blk.Free()
}
