//go:build linux || darwin

package ffi

import (
	"runtime"
	"strings"
	"sync"
	"testing"
	"unsafe"
)

// TestCallArgumentsStayOnTheStack is the gate on the one invariant this package
// can break silently: a heap object must never hold a pointer into a goroutine
// stack.
//
// A call copies its arguments into one of its binding's heap frames, so no
// address of a stack slot reaches goffi (see frames). The count is the gate
// that the frames are reused: building the arguments per call, in the
// wrapper's frame or a new object, reads one allocation or more of this
// package's. Each allocation a call makes is attributed to the function that
// made it, and none is allowed, goffi's included: a call that finds goffi's
// pool emptied by a collection refills it inside sync.Pool, and makes nothing
// outside it.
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

	// Seven integer arguments: the seventh, flags, goes on the stack on amd64.
	// 127.0.0.1 named with NI_NUMERICHOST is formatted without a lookup, so
	// the host reads back only if flags arrived.
	getnameinfo := Fn7[int32, unsafe.Pointer, uint32, unsafe.Pointer, uint32, unsafe.Pointer, uint32, int32](lib, "getnameinfo")
	sa := [16]byte{0: 2, 4: 127, 7: 1}
	numericHost := int32(1)
	if runtime.GOOS == "darwin" {
		sa[0], sa[1] = 16, 2
		numericHost = 2
	}
	var host [64]byte
	name := func() int32 {
		return getnameinfo(unsafe.Pointer(&sa[0]), 16, unsafe.Pointer(&host[0]), uint32(len(host)), nil, 0, numericHost)
	}
	if got := name(); got != 0 || string(host[:9]) != "127.0.0.1" || host[9] != 0 {
		t.Fatalf("getnameinfo(127.0.0.1, NI_NUMERICHOST) = %d, %q, so this is measuring a call that does not work", got, host[:10])
	}

	for _, c := range []struct {
		name string
		f    func()
	}{
		{"Fn1", func() { abs(-1) }},
		{"Fn3", func() { memcmp(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), uint64(len(a))) }},
		{"Fn7", func() { name() }},
	} {
		if n := testing.AllocsPerRun(2000, c.f); n != 0 {
			t.Errorf("%s: %.3f allocations per call on %s -- the argument array left the "+
				"frame, or goffi allocates per call", c.name, n, runtime.GOARCH)
		}
		const calls = 500
		for site, n := range callAllocs(calls, c.f) {
			t.Errorf("%s: %d allocations in %d calls at %s", c.name, n, calls, site)
		}
	}
}

// callAllocs runs f n times with every allocation profiled and counts the
// allocations made under a binding's wrapper by the function that made them.
// Each call follows two collections, which empty goffi's pool of argument
// blocks, so each refills it: the block itself, made inside sync.Pool, is a
// cache, not a call's, and AllocsPerRun, which collects nothing, reads none of
// it; what a refilling call makes outside the pool is counted.
func callAllocs(n int, f func()) map[string]int64 {
	was := runtime.MemProfileRate
	runtime.MemProfileRate = 1
	defer func() { runtime.MemProfileRate = was }()
	resample()
	before := memRecords()
	for range n {
		runtime.GC()
		runtime.GC()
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
