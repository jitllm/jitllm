package cuda

import (
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/samyfodil/jit/cfunc"
)

// TestACardTooFullForAContextIsRefused: on a card another context fills to
// below what a context takes (contextFloor), OpenDevice is refused by name,
// the other context's calls still answer, and once the memory comes back the
// same card opens. The refusal is out of memory (ErrOutOfMemory), so a
// caller that opens again once the card frees some reads it as a full card
// rather than as no card. Before the refusal, cuCtxCreate on a V100 left 62 MiB free
// returned out of memory and faulted the copy engine (Xid 31), and the
// holder's next call returned CUDA_ERROR_LAUNCH_FAILED (719). The floor is
// checked against the card too: a fresh context's stack is ctxStackBytes
// (cuCtxGetLimit), and a context takes at least the floor.
//
// Against a check that lets the open through, the open is not refused by
// name, and where the driver faults, the holder's calls fail. A refusal that
// does not wrap ErrOutOfMemory fails as not out of memory.
func TestACardTooFullForAContextIsRefused(t *testing.T) {
	drv, err := Load()
	if err != nil {
		t.Skip("no CUDA driver here:", err)
	}
	if n, err := drv.Count(); err != nil || n == 0 {
		t.Skip("no CUDA device here:", err)
	}
	h, err := drv.OpenDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	floor := drv.contextFloor(h.dev)
	if floor == 0 {
		t.Fatal("the driver states no resident threads for the card: the floor checks nothing")
	}
	if !h.stated.freeOK {
		t.Fatal("NVML states no free memory for the card: the floor checks nothing")
	}
	var reads []time.Duration
	for range 21 {
		start := time.Now()
		c := drv.nvml.card(h.uuid, h.uuidOK)
		reads = append(reads, time.Since(start))
		if !c.freeOK || c.clockKHz != h.stated.clockKHz {
			t.Fatalf("NVML's figures read again: %+v, at open %+v", c, h.stated)
		}
	}
	slices.Sort(reads)
	t.Logf("NVML's figures for a card, read at open in one session: median %v, %v to %v over %d reads", reads[len(reads)/2], reads[0], reads[len(reads)-1], len(reads))
	free := func() uint64 {
		f, _, err := h.Mem()
		if err != nil {
			t.Fatalf("the holder's context: %v", err)
		}
		return f
	}
	lib, err := cfunc.Open(driverNames()...)
	if err != nil {
		t.Fatal(err)
	}
	getLimit := cfunc.Fn2[CUresult, *uint64, int32](lib, "cuCtxGetLimit")

	type opened struct {
		err   error
		stack uint64
	}
	// open makes a context on the card on a goroutine of its own, as a second
	// program would, and holds it while during runs.
	open := func(during func()) opened {
		ch, hold, closed := make(chan opened), make(chan struct{}), make(chan struct{})
		go func() {
			defer close(closed)
			d, err := drv.OpenDevice(0)
			if err != nil {
				ch <- opened{err: err}
				return
			}
			var o opened
			if r := getLimit(&o.stack, 0); r != 0 {
				o.err = drv.call(r, "cuCtxGetLimit")
			}
			ch <- o
			<-hold
			d.Close()
		}()
		o := <-ch
		if o.err == nil {
			during()
		}
		close(hold)
		<-closed
		return o
	}

	before := free()
	var during uint64
	o := open(func() { during = free() })
	if o.err != nil {
		t.Fatalf("a context on the card with %d MiB free: %v", before>>20, o.err)
	}
	took := before - min(before, during)
	t.Logf("a context took %d MiB (%d MiB free before); the floor is %d MiB; a fresh context's stack is %d bytes",
		took>>20, before>>20, floor>>20, o.stack)
	if o.stack != ctxStackBytes {
		t.Fatalf("cuCtxGetLimit reads a fresh context's stack as %d bytes, and the floor counts %d", o.stack, ctxStackBytes)
	}
	if took < floor {
		t.Fatalf("a context took %d MiB, less than the %d MiB floor: the floor is not what a context takes", took>>20, floor>>20)
	}

	var bufs []*Buffer
	defer func() {
		for _, b := range bufs {
			b.Free()
		}
	}()
	const target = 32 << 20
	for size := uint64(256 << 20); size >= 1<<20; size /= 2 {
		for free() > target+size {
			b, err := h.Alloc(int(size))
			if err != nil {
				break
			}
			bufs = append(bufs, b)
		}
	}
	left := free()
	if left >= floor {
		t.Fatalf("the holder left %d MiB free, not below the %d MiB floor: the refusal is untested", left>>20, floor>>20)
	}
	stated := drv.nvml.card(h.uuid, h.uuidOK).free
	o = open(func() {})
	t.Logf("with %d MiB free (NVML states %d MiB): %v", left>>20, stated>>20, o.err)
	if o.err == nil || !strings.Contains(o.err.Error(), "no context is created there") {
		t.Errorf("a context on the card with %d MiB free: %v, want the refusal by name", left>>20, o.err)
	} else if !errors.Is(o.err, ErrOutOfMemory) {
		t.Errorf("a context on the card with %d MiB free: %v is not out of memory: a caller reads a full card as no card, and opens nothing once it frees", left>>20, o.err)
	}
	if _, _, err := h.Mem(); err != nil {
		t.Fatalf("after the open, the holder's context: %v", err)
	}
	last := bufs[len(bufs)-1]
	size := last.Len()
	last.Free()
	bufs = bufs[:len(bufs)-1]
	if b, err := h.Alloc(size); err != nil {
		t.Fatalf("after the open, the holder's context takes back the %d bytes it gave up: %v", size, err)
	} else {
		b.Free()
	}
	for _, b := range bufs {
		b.Free()
	}
	bufs = nil
	if o = open(func() {}); o.err != nil {
		t.Fatalf("the card with its memory back (%d MiB free): %v", free()>>20, o.err)
	}
}
