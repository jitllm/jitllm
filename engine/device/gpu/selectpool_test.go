package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/graph"
)

// selectingGraph is a block graph selecting its history's blocks, by their
// pooled keys or by their positions'.
func selectingGraph(pooled bool) *graph.Graph {
	return &graph.Graph{Ops: []graph.Op{{Kind: graph.OpSelect, Attr: graph.Attrs{Pooled: pooled, Span: 4, NKVHead: 1}}}}
}

// TestSelectingHistoryPages: a block selecting its history's blocks -- by
// their pooled keys (QSA's and MiniMax-M3's block selections) or by their
// positions' keys (the lightning indexer) -- reads that history in passes
// as any attention does (its block scores or sums folded sweep by sweep), so
// its layer holds no context of its own: placed, it comes down to its
// working set on a compaction, as the plain block's does, and its pages are
// evictable. A pooled selection once held its whole context from placement,
// with no form over a streamed pass.
func TestSelectingHistoryPages(t *testing.T) {
	plain := &device.LayerPlan{MaxSeq: 4096}
	qsa := &device.LayerPlan{MaxSeq: 4096, Graph: selectingGraph(true)}
	idx := &device.LayerPlan{MaxSeq: 4096, Graph: selectingGraph(false)}
	for name, c := range map[string]struct {
		p    *device.LayerPlan
		want bool
	}{"plain": {plain, false}, "qsa": {qsa, true}, "indexer": {idx, true}} {
		if got := selectsBlocks(c.p.Graph); got != c.want {
			t.Fatalf("%s: selectsBlocks = %v, want %v", name, got, c.want)
		}
	}

	// Placed on a device, every layer comes down to its working set on a
	// compaction for another layer's room, selecting or not: before a
	// sequence writes it, the dummy and one session's first prompt chunk and
	// the token after it (firstPages).
	tg, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	d := tg.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()
	for li, c := range []struct {
		name string
		p    device.LayerPlan
	}{
		{"plain", device.LayerPlan{MaxSeq: 4096, NKVHead: 1, HeadDim: 16}},
		{"qsa", device.LayerPlan{MaxSeq: 4096, NKVHead: 1, HeadDim: 16, Graph: selectingGraph(true)}},
		{"indexer", device.LayerPlan{MaxSeq: 4096, NKVHead: 1, HeadDim: 16, Graph: selectingGraph(false)}},
	} {
		if err := d.pagedLayer(1, &layer{}, li, &c.p); err != nil {
			t.Fatal(err)
		}
		kp := d.kvPages()
		l := kp.layers[li]
		// Grown past the working set first, as a history the length of its
		// context leaves it: a compaction of a layer at its working set gives
		// back nothing and would pass whatever the layer kept.
		if err := d.growKVLayer(kp, l, 16); err != nil {
			t.Fatal(err)
		}
		held := l.n
		if held <= 2 {
			t.Fatalf("%s: grown to %d pages: the compaction would have nothing to give back", c.name, held)
		}
		if err := d.shrinkKVLayer(kp, l, 0); err != nil {
			t.Fatal(err)
		}
		want := 1 + (device.MaxPrefillChunk+1+kp.p-1)/kp.p
		if want >= held {
			t.Fatalf("%s: grown to %d pages, not past the %d an unwritten layer keeps", c.name, held, want)
		}
		if l.n != want || l.ctx != 0 {
			t.Fatalf("%s: grown to %d pages, %d after a compaction (context %d pages), want the working set of %d (the dummy and a first chunk of %d positions at %d a page)",
				c.name, held, l.n, l.ctx, want, device.MaxPrefillChunk+1, kp.p)
		}
		t.Logf("%s: %d pages placed, %d after a compaction", c.name, held, l.n)
	}

	// The pool's own side: every page wholly below what was written is
	// offered, less the ones already at home.
	kp := newKVPool(64, 0)
	s := seqID{1, 0}
	kp.written = map[seqID]int{s: 640}
	l := &kvLayerPool{owned: map[seqID][]uint32{s: make([]uint32, 10)}}
	if got := kp.evictable(l, s); got != 10 {
		t.Fatalf("%d page(s) evictable, want 10", got)
	}
	l.home = map[seqID][][]float32{s: make([][]float32, 3)}
	if got := kp.evictable(l, s); got != 7 {
		t.Fatalf("with 3 at home, %d page(s) evictable, want 7", got)
	}
}
