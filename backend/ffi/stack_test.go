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

// goffiWords is the allocation goffi v0.6.8's System V amd64 call makes for a
// call passing words on the stack, the first such call each pooled argument
// block takes: a block the pool makes anew, after a collection emptied it, has
// no room for stack words, and CallNFloatErrno makes it outside the pool. A
// warm block makes none. Every Vulkan kernel a warm decode records passes
// stack words (vkCmdPipelineBarrier's ten arguments, vkCmdBindDescriptorSets'
// eight), so after each collection a token pays it.
const goffiWords = "github.com/go-webgpu/goffi/internal/syscall.CallNFloatErrno"

// TestCallArgumentsStayOnTheStack is the gate on the one invariant this package
// can break silently: a heap object must never hold a pointer into a goroutine
// stack.
//
// A call copies its arguments into one of its binding's heap frames, so no
// address of a stack slot reaches goffi (see frames). The count is the gate
// that the frames are reused: building the arguments per call, in the
// wrapper's frame or a new object, reads one allocation or more of this
// package's. Each allocation a call makes is attributed to the function that
// made it, and the only ones allowed are goffiLayout, exactly once per call on
// arm64, and goffiWords, exactly once per call passing stack words on amd64
// when each call finds goffi's pool emptied by a collection.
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

	goffis := 0.0
	if runtime.GOARCH == "arm64" {
		goffis = 1
	}
	for _, c := range []struct {
		name  string
		stack bool
		f     func()
	}{
		{"Fn1", false, func() { abs(-1) }},
		{"Fn3", false, func() { memcmp(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), uint64(len(a))) }},
		{"Fn7", runtime.GOARCH == "amd64", func() { name() }},
	} {
		if n := testing.AllocsPerRun(2000, c.f); n != goffis {
			t.Errorf("%s: %.3f allocations per call, where goffi makes %.0f on %s -- the "+
				"argument array left the frame, so a heap object now holds pointers into "+
				"a goroutine stack", c.name, n, goffis, runtime.GOARCH)
		}
		const calls = 500
		sites := callAllocs(calls, c.f)
		if c.stack && sites[goffiWords] != calls {
			t.Errorf("%s: %d allocations in %d calls at %s, where goffi v0.6.8 makes one a call: "+
				"a goffi that keeps a refilled block's stack words in the block puts goffiWords "+
				"back out of this gate", c.name, sites[goffiWords], calls, goffiWords)
		}
		for site, n := range sites {
			if site == goffiLayout && float64(n) == goffis*calls || site == goffiWords && c.stack {
				continue
			}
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
