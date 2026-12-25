package composer_test

import (
	"encoding/binary"
	"math/rand"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/internal/offheap"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testlock"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestPageGateWaitsForTheHost holds the page gate (composer.PageGate,
// ir.OpGate) on every GPU device at ragged selections and tables: a
// selection the table holds raises no flag and passes; one with a miss at
// any position writes its selection to the bell, raises the flag and passes
// only once the host moves the gate's word on a lane of its own, the fault
// left clear. The violation: a host that never moves the word, which must end
// the launch at the gate's bound with the fault raised, never hang. A device
// whose lowering has no such wait refuses the kernel by name.
func TestPageGateWaitsForTheHost(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testmodels.Missing(t, "no GPU backend on this host: the gate proved nothing")
	}
	for _, d := range devs {
		defer d.Close()
	}
	rng := rand.New(rand.NewSource(41))
	gated := 0
	for _, d := range devs {
		t.Run(d.API(), func(t *testing.T) {
			// The lane makes the device's context current on this thread, which
			// is never unlocked: a thread left holding a context the test then
			// destroys ends with this goroutine instead of serving the next test.
			runtime.LockOSThread()
			if _, err := d.Compile(mustGate(t, d, 3, 8, time.Second)); d.API() != "ptx" {
				if err == nil || !strings.Contains(err.Error(), "page gate is not lowered") {
					t.Fatalf("%s compiled a page gate with no wait to lower it to (%v)", d.API(), err)
				}
				return
			} else if err != nil {
				t.Fatal(err)
			}
			ln, ok := d.(backend.Laner)
			hi, iok := d.(backend.HostImport)
			if !ok || !iok || hi.ImportAlign() == 0 {
				t.Fatalf("%s lowers a page gate and has no lane or no mapped host memory", d.API())
			}
			page := os.Getpagesize()
			host, _, err := offheap.MapOffHeap(page)
			if err != nil {
				t.Fatal(err)
			}
			defer offheap.UnmapOffHeap(host)
			bell, err := hi.Import(unsafe.Pointer(&host[0]), page)
			if err != nil {
				t.Fatal(err)
			}
			defer bell.Free()
			lane, err := ln.NewLane()
			if err != nil {
				t.Fatal(err)
			}
			defer lane.Close()
			if err := lane.Bind(); err != nil {
				t.Fatal(err)
			}
			word := func(i int) *uint32 { return (*uint32)(unsafe.Pointer(&host[4*i])) }
			stage := page/4 - 1
			for _, k := range []int{1, 2, 3, 8, 10, 17} {
				for _, experts := range []int{1, 7, 64, 512} {
					kern := mustGate(t, d, k, experts, time.Second)
					ck, err := d.Compile(kern)
					if err != nil {
						t.Fatalf("k %d of %d: %v", k, experts, err)
					}
					sel, tab := make([]uint32, k), make([]uint32, experts)
					for j := range sel {
						sel[j] = uint32(rng.Intn(experts))
					}
					for e := range tab {
						tab[e] = rng.Uint32() >> 1
					}
					bufs := gateBufs(t, d, sel, tab, 7)
					// A selection the table holds passes with no flag.
					clear(host)
					if err := launchGate(d, ck, bufs, bell); err != nil {
						t.Fatal(err)
					}
					if f := atomic.LoadUint32(word(k)); f != 0 {
						t.Fatalf("k %d of %d: a selection the table holds raised the flag (%d)", k, experts, f)
					}
					if got := gateWords(host, k); !slices.Equal(got, sel) {
						t.Fatalf("k %d of %d: the bell holds %v, the selection is %v", k, experts, got, sel)
					}
					// A miss at the last selection and at one more.
					for _, j := range []int{k - 1, rng.Intn(k)} {
						miss := slices.Clone(tab)
						miss[sel[j]] = composer.PageMiss
						writeU32(t, d, bufs[1], miss)
						clear(host[:4*(k+2)])
						done := make(chan error, 1)
						go func() { done <- launchGate(d, ck, bufs, bell) }()
						t0 := time.Now()
						for atomic.LoadUint32(word(k)) == 0 {
							if time.Since(t0) > 5*time.Second {
								t.Fatalf("k %d of %d, miss at %d: no flag in 5s", k, experts, j)
							}
						}
						if got := gateWords(host, k); !slices.Equal(got, sel) {
							t.Fatalf("k %d of %d, miss at %d: the bell holds %v, the selection is %v", k, experts, j, got, sel)
						}
						select {
						case <-done:
							t.Fatalf("k %d of %d, miss at %d: the launch ended before the host moved the gate", k, experts, j)
						case <-time.After(20 * time.Millisecond):
						}
						*word(stage) = 8
						if err := lane.WriteAt(bufs[2], 0, host[4*stage:4*stage+4]); err != nil {
							t.Fatal(err)
						}
						if err := lane.Wait(time.Second); err != nil {
							t.Fatal(err)
						}
						if err := <-done; err != nil {
							t.Fatal(err)
						}
						if f := atomic.LoadUint32(word(k + 1)); f != 0 {
							t.Fatalf("k %d of %d, miss at %d: the gate faulted though the host answered", k, experts, j)
						}
						writeU32(t, d, bufs[2], []uint32{7})
						gated++
					}
					// The violation: nobody moves the word.
					if k == 3 {
						short, err := d.Compile(mustGate(t, d, k, experts, 50*time.Millisecond))
						if err != nil {
							t.Fatal(err)
						}
						clear(host[:4*(k+2)])
						t0 := time.Now()
						if err := launchGate(d, short, bufs, bell); err != nil {
							t.Fatal(err)
						}
						took := time.Since(t0)
						if f := atomic.LoadUint32(word(k + 1)); f != 1 || took < 50*time.Millisecond || took > 5*time.Second {
							t.Fatalf("k %d of %d: a gate nobody opened ended after %v with fault %d, want the fault at its 50ms bound", k, experts, took, f)
						}
						short.Close()
					}
					for _, b := range bufs {
						b.Free()
					}
					ck.Close()
				}
			}
		})
	}
	if gated == 0 {
		// Only ptx lowers the gate's wait; a selection without a CUDA device
		// held every other device to its refusal above and has nothing more.
		testdevices.Ordinal(t, "cuda", 0)
		testmodels.Missing(t, "no device lowers a page gate: the gate proved nothing")
	}
	t.Logf("%d gates opened by the host", gated)
}

func mustGate(t *testing.T, d backend.Device, k, experts int, bound time.Duration) *ir.Kernel {
	t.Helper()
	kern, err := composer.PageGate(gpuDevice(d), k, experts, bound)
	if err != nil {
		t.Fatal(err)
	}
	return kern
}

func gateBufs(t *testing.T, d backend.Device, sel, tab []uint32, g0 uint32) []backend.Buf {
	t.Helper()
	var out []backend.Buf
	for _, w := range [][]uint32{sel, tab, {g0}} {
		b, err := d.Alloc(4 * len(w))
		if err != nil {
			t.Fatal(err)
		}
		writeU32(t, d, b, w)
		out = append(out, b)
	}
	return out
}

func writeU32(t *testing.T, d backend.Device, b backend.Buf, w []uint32) {
	t.Helper()
	p := make([]byte, 4*len(w))
	for i, x := range w {
		binary.LittleEndian.PutUint32(p[4*i:], x)
	}
	if err := b.Write(p); err != nil {
		t.Fatal(err)
	}
}

func launchGate(d backend.Device, k backend.Kernel, bufs []backend.Buf, bell backend.Buf) error {
	var err error
	d.Session(func(s backend.Session) {
		if err = s.Launch(k, 1, 32, bufs[0], bufs[1], bufs[2], bell); err == nil {
			err = s.Sync()
		}
	})
	return err
}

func gateWords(host []byte, k int) []uint32 {
	w := make([]uint32, k)
	for j := range w {
		w[j] = atomic.LoadUint32((*uint32)(unsafe.Pointer(&host[4*j])))
	}
	return w
}
