package gpu

import (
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
