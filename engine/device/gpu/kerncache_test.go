package gpu

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
)

type countedKern struct{ closed *int }

func (k *countedKern) Launch(int, int, ...backend.Buf) error { return nil }
func (k *countedKern) Close()                                { *k.closed++ }

// TestKernelsAreSharedUntilTheLastFormLetsGo holds the device's kernel
// cache to its contract: a kernel equal to one held is that one, taken once
// more, whatever its *ir.Kernel; a different one is not; a kernel compiled
// beside a held equal is closed and the held one taken; and a kernel closes
// at its last release, once.
//
// VIOLATION SIGNATURE: a release that closes at the first let-go fails
// "closed while held"; a find that takes any held kernel fails "a different
// kernel".
func TestKernelsAreSharedUntilTheLastFormLetsGo(t *testing.T) {
	mk := func(name string, width int) *ir.Kernel {
		b := ir.New(name, [3]int{width, 1, 1})
		out := b.Param("out", ir.F32)
		b.Store(out, b.TID(), b.ConstF32(1), 0)
		k, err := b.Done()
		if err != nil {
			t.Fatal(err)
		}
		return k
	}
	a, again, other := mk("k", 64), mk("k", 64), mk("k", 128)
	key := func(k *ir.Kernel) uint64 {
		x, err := composer.KernelKey(k)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	if a == again || key(a) != key(again) {
		t.Fatal("two builds of one kernel are one pointer or two keys: the test proves nothing")
	}
	var closed int
	var c kernCache
	c.mu.Lock()
	ka := c.hold(key(a), a, &countedKern{&closed})
	if got := c.find(key(again), again); got != ka {
		t.Fatalf("an equal kernel built again found %v, not the held one", got)
	}
	if got := c.find(key(other), other); got != nil {
		t.Fatalf("a different kernel found %v", got)
	}
	if got := c.hold(key(again), again, &countedKern{&closed}); got != ka || closed != 1 {
		t.Fatalf("a kernel compiled beside a held equal: took %v, closed %d; want the held one and the new one closed", got, closed)
	}
	c.mu.Unlock()
	// Held three times: the first hold, the find and the second hold.
	for i := range 2 {
		c.release(ka)
		if closed != 1 {
			t.Fatalf("closed while held, after release %d of 3", i+1)
		}
	}
	c.release(ka)
	if closed != 2 {
		t.Fatalf("the last release closed %d kernels, want the held one", closed-1)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if got := c.find(key(a), a); got != nil || len(c.of) != 0 || len(c.byIR) != 0 {
		t.Fatalf("a released kernel is still held: found %v, %d held", got, len(c.of))
	}
}

// TestACardCompilesAKernelOnce forms the same codes through every view of
// one card: the device's own, two instances' (each attaches a view of its
// own) and a session's. The card compiles each distinct kernel once, and
// every view takes the kernels the first compiled. A kernel goes when its
// last holder lets it go, whichever view took it.
//
// VIOLATION SIGNATURE: a cache per view (devTier.kerns) compiles the codes
// again in each view, and fails "compiled 4 kernels of 2 distinct".
func TestACardCompilesAKernelOnce(t *testing.T) {
	d := &fakeDev{}
	gt, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(gt.Close)
	dv := gt.devs[0]
	code := func(width int) composer.Code {
		b := ir.New("k", [3]int{width, 1, 1})
		out := b.Param("out", ir.F32)
		b.Store(out, b.TID(), b.ConstF32(1), 0)
		k, err := b.Done()
		if err != nil {
			t.Fatal(err)
		}
		return composer.Code{Name: "k", Lowered: composer.Lowered{GPU: k}}
	}
	codes := func() []composer.Code { return []composer.Code{code(64), code(128), code(64)} }
	const distinct = 2
	views := []struct {
		name string
		sid  uint64
	}{{"the device's own view", 0}, {"an instance's view", 1}, {"a second instance's view", 2}, {"a session's view", 3}}
	c0 := d.kerns
	var first, all []backend.Kernel
	for _, w := range views {
		v := dv
		if w.sid != 0 {
			if v = dv.as(w.sid); v == nil {
				t.Fatalf("%s: no lane", w.name)
			}
		}
		ks, err := v.compileCodes(codes())
		if w.sid != 0 {
			v.done()
		}
		if err != nil {
			t.Fatalf("%s: %v", w.name, err)
		}
		if n := d.kerns - c0; n != distinct {
			t.Fatalf("after %s the card compiled %d kernels of %d distinct", w.name, n, distinct)
		}
		if ks[0] != ks[2] {
			t.Fatalf("%s holds two kernels for one code", w.name)
		}
		if first == nil {
			first = ks
		} else if !slices.Equal(ks, first) {
			t.Fatalf("%s holds kernels of its own, not the card's", w.name)
		}
		all = append(all, ks...)
	}
	for _, k := range all {
		dv.kerns.release(k)
	}
	dv.kerns.mu.Lock()
	defer dv.kerns.mu.Unlock()
	if len(dv.kerns.of) != 0 || len(dv.kerns.byIR) != 0 {
		t.Fatalf("every holder let go and the card still holds %d kernels", len(dv.kerns.of))
	}
}
