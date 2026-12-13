//go:build amd64 || arm64

package cpu

import (
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

// TestALongCallDoesNotHoldTheWorld times runtime.GC() while another
// goroutine is inside a generated call of about 300 ms: a call entered as a
// system call (CallLong) leaves the stop of the world to proceed, a direct
// one (Call, the violation, run beside it) holds it until the call returns.
func TestALongCallDoesNotHoldTheWorld(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("one P: the collector and the call cannot run side by side")
	}
	code := mustMap(t, spinCode(t))
	defer code.Close()
	const want = 300 * time.Millisecond
	n := int64(1 << 20)
	for {
		args := Args{Rows: n}
		t0 := time.Now()
		code.Call(&args)
		if d := time.Since(t0); d >= want/8 {
			n = int64(float64(n) * float64(want) / float64(d))
			break
		}
		n *= 4
	}
	held := func(call func(*Args)) time.Duration {
		var in atomic.Bool
		done := make(chan struct{})
		go func() {
			args := Args{Rows: n}
			in.Store(true)
			call(&args)
			close(done)
		}()
		for !in.Load() {
			runtime.Gosched()
		}
		time.Sleep(want / 10)
		t0 := time.Now()
		runtime.GC()
		d := time.Since(t0)
		<-done
		return d
	}
	direct := held(code.Call)
	long := held(code.CallLong)
	t.Logf("runtime.GC() during a %v call: %v entered directly, %v entered as a system call", want, direct, long)
	if direct < want/2 {
		t.Fatalf("a direct call held runtime.GC() %v, under half of its %v: the gate cannot see a held world", direct, want)
	}
	if long > want/10 {
		t.Fatalf("runtime.GC() took %v during a call entered as a system call: the call held the world", long)
	}
}

// BenchmarkCallEntry is an empty kernel's call through each entry.
func BenchmarkCallEntry(b *testing.B) {
	code := mustMap(b, spinCode(b))
	defer code.Close()
	args := Args{Rows: 1}
	b.Run("direct", func(b *testing.B) {
		for b.Loop() {
			code.Call(&args)
		}
	})
	b.Run("syscall", func(b *testing.B) {
		for b.Loop() {
			code.CallLong(&args)
		}
	})
}
