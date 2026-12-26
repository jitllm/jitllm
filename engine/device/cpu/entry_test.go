//go:build amd64 || arm64

package cpu

import (
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

// TestALongCallDoesNotHoldTheWorld times runtime.GC() while another
// goroutine is inside a generated call of about a second: a call entered as a
// system call (CallLong) leaves the stop of the world to proceed, a direct
// one (Call, the violation, run beside it) holds it until the call returns.
func TestALongCallDoesNotHoldTheWorld(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("one P: the collector and the call cannot run side by side")
	}
	code := mustMap(t, spinCode(t))
	defer code.Close()
	const want = time.Second
	n := int64(1 << 20)
	for {
		args := Args{Rows: n}
		t0 := time.Now()
		code.Call(&args)
		if d := time.Since(t0); d >= want/4 {
			n = int64(float64(n) * float64(want) / float64(d))
			break
		}
		n *= 4
	}
	// held times runtime.GC() started while call runs, and how long the
	// call still ran from that start: a held world makes the two equal.
	held := func(call func(*Args) error) (gc, left, whole time.Duration) {
		var in atomic.Bool
		done := make(chan time.Time, 1)
		var start time.Time
		go func() {
			args := Args{Rows: n}
			start = time.Now()
			in.Store(true)
			call(&args)
			done <- time.Now()
		}()
		for !in.Load() {
			runtime.Gosched()
		}
		time.Sleep(want / 10)
		t0 := time.Now()
		runtime.GC()
		gc = time.Since(t0)
		end := <-done
		return gc, end.Sub(t0), end.Sub(start)
	}
	// A call calibrated on a busy host can run short: one stall while it was
	// timed sizes it a tenth of a second. Lengthen it by what it fell short,
	// at least twice, until the collection starts well before it ends.
	measure := func(call func(*Args) error) (gc, left time.Duration) {
		for range 5 {
			var whole time.Duration
			if gc, left, whole = held(call); left >= want/4 {
				return gc, left
			}
			n = int64(float64(n) * max(2, float64(want+want/10)/float64(whole)))
		}
		return gc, left
	}
	direct, dleft := measure(code.Call)
	long, lleft := measure(code.CallLong)
	t.Logf("runtime.GC() during a call of about %v: %v of the call's last %v entered directly, %v of its last %v entered as a system call", want, direct, dleft, long, lleft)
	if dleft < want/4 || lleft < want/4 {
		t.Fatalf("the calls ran only %v and %v past the collection's start, five times lengthened: nothing was measured", dleft, lleft)
	}
	if direct < dleft/2 {
		t.Fatalf("a direct call held runtime.GC() %v of its last %v: the gate cannot see a held world", direct, dleft)
	}
	// Half the call: a held world cannot let the collection finish before
	// the call returns, so it reads the whole call or more, while a call
	// entered as a system call reads milliseconds on Linux and, on a loaded
	// Windows host, where the runtime retakes a P on the system timer's tick,
	// occasionally a hundred.
	if long > lleft/2 {
		t.Fatalf("runtime.GC() took %v of the %v a call entered as a system call still ran: the call held the world", long, lleft)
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
