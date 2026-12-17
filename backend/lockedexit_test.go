//go:build linux || darwin

package backend_test

import (
	"runtime"
	"sync"
	"testing"

	"github.com/samyfodil/jit/cfunc"
)

type divT struct{ quot, rem int32 }

// TestALockedGoroutineExitsAfterACall calls C from goroutines that then exit
// holding runtime.LockOSThread, as a CUDA context's goroutine or a sandbox's
// process starter does. The runtime ends such a goroutine's thread by
// returning through the top frame of its system stack, the stack the call ran
// on.
//
// The process surviving is the detector. goffi's amd64 trampoline before
// v0.6.8 saved its argument pointer above its own frame, over that return
// address, and in a cgo build the thread's exit jumped to the pointer: SIGSEGV
// with no Go traceback. abs takes cfunc's bridge and div, whose div_t comes
// back by value, takes goffi's call, as Metal's MTLSize messages do. A round's
// threads exit while the next round calls, so the later rounds give the
// earlier exits time to happen.
func TestALockedGoroutineExitsAfterACall(t *testing.T) {
	lib, err := cfunc.Open("libc.so.6", "libc.so", "libSystem.B.dylib")
	if err != nil {
		t.Fatalf("no libc to bind against: %v", err)
	}
	defer lib.Close()
	abs := cfunc.Fn1[int32, int32](lib, "abs")
	div := cfunc.Fn2[divT, int32, int32](lib, "div")

	for range 10 {
		var wg sync.WaitGroup
		for range 16 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				runtime.LockOSThread()
				if got := abs(-7); got != 7 {
					t.Errorf("abs(-7) = %d", got)
				}
				if got := div(17, 5); got != (divT{3, 2}) {
					t.Errorf("div(17, 5) = %+v", got)
				}
			}()
		}
		wg.Wait()
	}
}
