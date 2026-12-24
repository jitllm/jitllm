package gpu

import (
	"math/bits"
	"testing"
)

// TestAPromisedPoolStillGrowsGeometrically: a scheduler's promise
// (PromiseKV) caps a layer's doubling at the pages in use and the promise's,
// so the room past it stays the batched scratches'. A row generating past its
// promise -- its lookahead spent, another row's small promise standing --
// still grows the layer by a share of what it holds, not by the promise: each
// growth copies the layer's whole history and drops the captured graphs, so
// growing a page or two at a time is quadratic in the generation.
//
// VIOLATION SIGNATURE: the cap alone (inUse + promise + 1) grows the layer
// once every two pages, past the logarithmic bound.
func TestAPromisedPoolStillGrowsGeometrically(t *testing.T) {
	const p, pages = 64, 512
	g, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 34}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	g.PromiseKV(p)
	d := g.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()
	kp := newKVPool(p, 0)
	d.kvp, d.paged = kp, true
	if err := d.addKVLayer(kp, 0, kvGeom{kvRow: 16}, 2); err != nil {
		t.Fatal(err)
	}
	l := kp.layers[0]
	s := seqID{sid: 1}
	g0 := d.KVGrows
	for range pages {
		if err := d.allocPages(1, kp, l, s, 1); err != nil {
			t.Fatal(err)
		}
	}
	grows := d.KVGrows - g0
	bound := 4 * bits.Len(pages)
	t.Logf("%d pages taken one at a time under a one-page promise: %d growth(s), the layer at %d pages", pages, grows, l.n)
	if len(l.owned[s]) != pages {
		t.Fatalf("the row holds %d pages, %d taken", len(l.owned[s]), pages)
	}
	if grows > bound {
		t.Fatalf("%d growths for %d pages, past %d: the layer grows by the promise, not by what it holds", grows, pages, bound)
	}
	if over := l.n - pages; over > pages/2+p {
		t.Fatalf("the layer took %d pages past the %d in use: a growth past the promise took more than a share of what is held", over, pages)
	}
}
