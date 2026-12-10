//go:build linux || darwin

package ffi

import (
	"runtime"
	"strings"
	"sync"
	"testing"
	"unsafe"
)

// goffiLayout is the one allocation a call makes that is not this package's:
// goffi's arm64 Execute (v0.6.8) returns each call's argument placement from
// layoutArgs in a new []argLoc. argLoc holds registers, offsets and sizes and
// no pointer, so the slice is a noscan object and cannot hold an address of a
// goroutine stack. A zero-argument call makes none (an empty make), and amd64
// computes its placement in registers it owns.
const goffiLayout = "github.com/go-webgpu/goffi/internal/arch/arm64.layoutArgs"

// TestCallArgumentsStayOnTheStack is the gate on the one invariant this package
// can break silently: a heap object must never hold a pointer into a goroutine
// stack.
//
// A call copies its arguments into one of its binding's heap frames, so no
// address of a stack slot reaches goffi (see frames). The count is the gate
// that the frames are reused: building the arguments per call, in the
// wrapper's frame or a new object, reads one allocation or more of this
// package's. Each allocation a call makes is attributed to the function that
// made it, and the only one allowed is goffiLayout, exactly once per call on
// arm64.
//
// The count is only meaningful uninstrumented: -race reads 0, but
// -gcflags=all=-d=checkptr=2 instruments every unsafe.Pointer conversion and
// reads 6-8 with nothing escaping.
func TestCallArgumentsStayOnTheStack(t *testing.T) {
	lib, err := Open("libc.so.6", "libc.so", "libSystem.B.dylib")
	if err != nil {
		// A libc is not a missing artefact: if one cannot be opened the gate
		// must fail, not skip.
		t.Fatalf("no libc to bind against: %v", err)
	}
	defer lib.Close()

	// One argument and several: each width is a different size class, and
	// only the one-argument array is under the 16-byte scan-exemption floor.
	abs := Fn1[int32, int32](lib, "abs")
	if got := abs(-7); got != 7 {
		t.Fatalf("abs(-7) = %d, so this is measuring a call that does not work", got)
	}
	memcmp := Fn3[int32, unsafe.Pointer, unsafe.Pointer, uint64](lib, "memcmp")
	a, b := []byte("jitllm"), []byte("jitllm")
	if got := memcmp(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), uint64(len(a))); got != 0 {
		t.Fatalf("memcmp of equal bytes = %d", got)
	}

	goffis := 0.0
	if runtime.GOARCH == "arm64" {
		goffis = 1
	}
	for _, c := range []struct {
		name string
		f    func()
	}{
		{"Fn1", func() { abs(-1) }},
		{"Fn3", func() { memcmp(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), uint64(len(a))) }},
	} {
		if n := testing.AllocsPerRun(2000, c.f); n != goffis {
			t.Errorf("%s: %.3f allocations per call, where goffi makes %.0f on %s -- the "+
				"argument array left the frame, so a heap object now holds pointers into "+
				"a goroutine stack", c.name, n, goffis, runtime.GOARCH)
		}
		const calls = 500
		for site, n := range callAllocs(calls, c.f) {
			if site == goffiLayout && float64(n) == goffis*calls {
				continue
			}
			t.Errorf("%s: %d allocations in %d calls at %s", c.name, n, calls, site)
		}
	}
}

// callAllocs runs f n times with every allocation profiled and counts the
// allocations made under a binding's wrapper by the function that made them.
// A sync.Pool refilling after the profile's collections emptied it (goffi's
// argument block) is a cache, not a call's: AllocsPerRun, which collects
// nothing, reads none of it.
func callAllocs(n int, f func()) map[string]int64 {
	was := runtime.MemProfileRate
	runtime.MemProfileRate = 1
	defer func() { runtime.MemProfileRate = was }()
	resample()
	before := memRecords()
	for range n {
		f()
	}
	after := memRecords()

	sites := map[string]int64{}
	for k, c := range after {
		if c -= before[k]; c <= 0 {
			continue
		}
		frames := runtime.CallersFrames(k[:])
		site, wrapped, pool := "", false, false
		for {
			fr, more := frames.Next()
			if site == "" && !strings.HasPrefix(fr.Function, "runtime.") {
				site = fr.Function
			}
			wrapped = wrapped || strings.Contains(fr.Function, "/backend/ffi.bind")
			pool = pool || strings.HasPrefix(fr.Function, "sync.(*Pool).")
			if !more {
				break
			}
		}
		if wrapped && !pool {
			sites[site] += c
		}
	}
	return sites
}

// resample makes every P take up the new MemProfileRate: each samples its next
// allocation after a byte count drawn at the old rate, so until a P has
// allocated past it its allocations go unprofiled. More goroutines than Ps,
// each allocating megabytes, take every P past its count.
func resample() {
	var wg sync.WaitGroup
	for range 8 * runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			for range 8 {
				runtime.KeepAlive(make([]byte, 1<<20))
				runtime.Gosched()
			}
		})
	}
	wg.Wait()
}

// memRecords is the allocation profile by stack, complete up to the call: the
// profile can be two collections behind, so it collects three times first.
func memRecords() map[[32]uintptr]int64 {
	for range 3 {
		runtime.GC()
	}
	n, _ := runtime.MemProfile(nil, true)
	for {
		rs := make([]runtime.MemProfileRecord, n+64)
		var ok bool
		if n, ok = runtime.MemProfile(rs, true); ok {
			m := make(map[[32]uintptr]int64, n)
			for _, r := range rs[:n] {
				m[r.Stack0] += r.AllocObjects
			}
			return m
		}
	}
}
