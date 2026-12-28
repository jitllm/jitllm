package gpu

import (
	"encoding/binary"
	"errors"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/internal/testdevices"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
)

// TestPoolKeysTellTheTypesApart holds a pool key to naming its block, its
// history and its type apart (device.HistoryTyped): every history type a card holds
// -- floats, q8 rows, each GGUF block type and bfloat16, at head rows up to
// a wide latent's -- has a code of its own that reads back as the type, and
// a key built of a block, a history and a code reads back as each.
func TestPoolKeysTellTheTypesApart(t *testing.T) {
	types := []composer.Pool{{}}
	for _, row := range []int{32, 64, 128, 576} {
		types = append(types, composer.Pool{Row: row}, composer.Pool{Row: row, Half: true, BF16: true})
		for f := graph.BlockQ4_0; f <= graph.BlockIQ4NL; f++ {
			types = append(types, composer.Pool{Row: row, Block: f})
		}
	}
	seen := map[int]composer.Pool{}
	for _, p := range types {
		c := poolCode(p)
		if q, ok := seen[c]; ok {
			t.Fatalf("%+v and %+v share the code %d", p, q, c)
		}
		seen[c] = p
		if codePool(c) != p {
			t.Fatalf("%+v's code %d reads back as %+v", p, c, codePool(c))
		}
		for _, li := range []int{0, 1, 47, 1<<device.HistoryShift - 1} {
			for _, h := range []int{0, 1, 3, 1<<(device.HistoryTypeShift-device.HistoryShift) - 1} {
				key := histKey(typedKey(li, c), h)
				if keyBlock(key) != li || keyHist(key) != h || keyType(key) != c {
					t.Fatalf("block %d's history %d as %+v keys %#x, which reads back as block %d, history %d, type %d", li, h, p, key, keyBlock(key), keyHist(key), keyType(key))
				}
				if typedKey(histKey(li, h), c) != key {
					t.Fatalf("the engine's key of block %d's history %d, typed as %+v, is %#x, not %#x", li, h, p, typedKey(histKey(li, h), c), key)
				}
			}
		}
	}
	if poolCode(composer.Pool{}) != 0 {
		t.Fatal("floats are not the type a pool key without one names")
	}
}

// TestKVPoolPages holds the device page pool to its contract
// (.notes/design/device-kv-paging.md): ids are each layer's own, never alias
// between sequences in a layer and never hand out the dummy; a sequence's run
// has one offset in every layer's table; a released page is not reused before
// the next completed submission; growth is all or nothing, refused with
// ErrKVCapacity by the budget or the backend's buffer limit with nothing
// changed; a shrink compacts live pages whatever ids they held, so a hole
// below live pages is room again; releasing a sequence in one layer leaves the
// others alone; the charge is always the layers' sizes, their read reserves
// with them; and every buffer comes back.
func TestKVPoolPages(t *testing.T) {
	dev := &fakeDev{}
	g, err := New([]Slot{{Dev: dev, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	d := g.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()

	const p = 64
	kp := newKVPool(p, 0)
	used0 := d.used
	for li, geom := range []kvGeom{{kvRow: 16}, {kvRow: 16, pool: composer.Pool{Half: true}}, {kvRow: 24, mla: true}} {
		if err := d.addKVLayer(kp, li, geom, 1); err != nil {
			t.Fatal(err)
		}
	}
	charged := func() {
		t.Helper()
		var want uint64
		for _, l := range kp.layers {
			want += kp.pageBytes(l)*uint64(l.n) + uint64(kp.tabWords)*4 + kvStageBytes(l.geom, p)
		}
		if kp.charged() != want || d.used-used0 != want {
			t.Fatalf("the layers say %d charged, the device %d, want %d", kp.charged(), d.used-used0, want)
		}
	}
	distinct := func(li int) {
		t.Helper()
		l := kp.layers[li]
		seen := map[uint32]seqID{}
		for s, ids := range l.owned {
			for _, id := range ids {
				if id == 0 || int(id) >= l.n {
					t.Fatalf("layer %d gave %v page %d of %d", li, s, id, l.n)
				}
				if o, ok := seen[id]; ok {
					t.Fatalf("layer %d page %d given to both %v and %v", li, id, o, s)
				}
				seen[id] = s
			}
		}
		for _, id := range l.free {
			if _, ok := seen[id]; ok || id == 0 || int(id) >= l.n {
				t.Fatalf("layer %d page %d is free and owned, the dummy, or out of range", li, id)
			}
		}
	}
	charged()
	a, b, c := seqID{1, 0}, seqID{2, 0}, seqID{2, 64}
	// Interleaved, so a's and b's ids alternate: a hole in the middle is what
	// a tail-only shrink cannot give back.
	for i := 0; i < 3; i++ {
		for _, s := range []seqID{a, b} {
			for _, li := range []int{0, 1} {
				if err := d.allocPages(0, kp, kp.layers[li], s, 1); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	for li := range kp.layers {
		distinct(li)
	}
	if len(kp.layers[2].owned) != 0 {
		t.Fatal("layer 2 was never asked and holds pages")
	}
	if kp.ranges[a].off == kp.ranges[b].off || kp.ranges[a].off == 0 {
		t.Fatalf("runs a %+v b %+v: the dummy entry or one run for two sequences", kp.ranges[a], kp.ranges[b])
	}
	charged()

	// A page released while a submission is in flight is fenced: no fence
	// before that submission completes frees it, so no allocation can reuse
	// it while the step may still read it.
	l0 := kp.layers[0]
	aPages := slices.Clone(l0.owned[a])
	if err := d.allocPages(0, kp, l0, c, len(aPages)); err != nil {
		t.Fatal(err)
	}
	flight := d.beginSub()
	l0.releasePages(a)
	l0.fence()
	for _, id := range aPages {
		if slices.Contains(l0.free, id) {
			t.Fatalf("page %d free before a completed submission: a step in flight may still read it", id)
		}
	}
	d.endSub(flight)
	l0.fence()
	for _, id := range aPages {
		if !slices.Contains(l0.free, id) {
			t.Fatalf("page %d released and fenced, not free", id)
		}
	}
	// Layer 1 was not asked: a's pages there are untouched.
	if len(kp.layers[1].owned[a]) != 3 {
		t.Fatalf("releasing a in layer 0 took its pages in layer 1: %v", kp.layers[1].owned[a])
	}
	charged()

	// The backend's limit: nothing changes when the layer cannot grow.
	n, free, owned := l0.n, slices.Clone(l0.free), len(l0.owned)
	kp.maxBytes = uint64(l0.n * p * 16 * 4)
	err = d.allocPages(0, kp, l0, a, len(l0.free)+1)
	if !errors.Is(err, ErrKVCapacity) || l0.n != n || !slices.Equal(l0.free, free) || len(l0.owned) != owned {
		t.Fatalf("a layer at the backend's limit: err %v, pages %d -> %d, free %d -> %d",
			err, n, l0.n, len(free), len(l0.free))
	}
	kp.maxBytes = 0
	// The budget: likewise.
	d.limit = d.used + 1
	err = d.allocPages(0, kp, l0, a, len(l0.free)+1)
	if !errors.Is(err, ErrKVCapacity) || l0.n != n || !slices.Equal(l0.free, free) {
		t.Fatalf("a layer over the budget: err %v, pages %d -> %d", err, n, l0.n)
	}
	d.limit = 1 << 30
	charged()

	// A shrink compacts: b goes, its pages sat between c's and the free ones,
	// and the layer comes down to exactly what c holds and the dummy.
	l0.releasePages(b)
	l0.fence()
	cPages := len(l0.owned[c])
	if err := d.shrinkKVLayer(kp, l0, 0); err != nil {
		t.Fatal(err)
	}
	if l0.n != 1+cPages {
		t.Fatalf("compacted to %d pages with %d live", l0.n, cPages)
	}
	distinct(0)
	charged()
	// And never below the working set.
	l0.floor = l0.n + 2
	if err := d.growKVLayer(kp, l0, l0.floor); err != nil {
		t.Fatal(err)
	}
	if err := d.shrinkKVLayer(kp, l0, 0); err != nil || l0.n != l0.floor {
		t.Fatalf("shrunk to %d pages under a floor of %d (%v)", l0.n, l0.floor, err)
	}
	charged()

	d.freeKVPool(kp)
	if d.used != used0 {
		t.Fatalf("the pool freed and %d bytes are still charged", d.used-used0)
	}
	d.mu.Unlock()
	g.Close()
	d.mu.Lock()
	if len(dev.liveBufs) != 0 || dev.doubleFree != 0 {
		t.Fatalf("after Close: %d buffer(s) live, %d freed twice", len(dev.liveBufs), dev.doubleFree)
	}
}

// TestEvictionForBytesSendsHomeOnlyWhatFreesBytes holds evictForBytes to the
// room eviction gives back: a page sent home frees its pool's bytes only above
// the fewest a shrink keeps -- the dummy, the ids still held, one to stream
// through, the floor. With the other layer at that, nothing goes home and the
// growth is refused (sending its page there freed an id and no byte, and left
// the history streaming for nothing); with pages above it, they go and the
// layer grows.
func TestEvictionForBytesSendsHomeOnlyWhatFreesBytes(t *testing.T) {
	dev := &fakeDev{}
	g, err := New([]Slot{{Dev: dev, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	d := g.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()

	const p = 64
	// The tier's own pool: compaction gives back the room of the pool it holds.
	kp := newKVPool(p, 0)
	d.kvp = kp
	for li := range 2 {
		if err := d.addKVLayer(kp, li, kvGeom{kvRow: 16}, 1); err != nil {
			t.Fatal(err)
		}
	}
	l0, l1 := kp.layers[0], kp.layers[1]
	cur, other := seqID{1, 0}, seqID{2, 0}
	for _, l := range []*kvLayerPool{l0, l1} {
		if err := d.allocPages(1, kp, l, cur, 1); err != nil {
			t.Fatal(err)
		}
		if err := d.shrinkKVLayer(kp, l, 0); err != nil {
			t.Fatal(err)
		}
	}
	kp.wrote([]pagedRow{{s: cur, pos: p - 1}})
	d.limit = d.used
	if d.evictForBytes(1, kp, l1, 1) || d.KVEvictions != 0 || len(l0.home[cur]) != 0 {
		t.Fatalf("the other layer at its floor: grew %v, %d page(s) sent home (layer 0's %d)",
			l1.n > 2, d.KVEvictions, len(l0.home[cur]))
	}

	d.limit = 1 << 30
	if err := d.allocPages(1, kp, l0, other, 3); err != nil {
		t.Fatal(err)
	}
	if err := d.shrinkKVLayer(kp, l0, 0); err != nil {
		t.Fatal(err)
	}
	kp.wrote([]pagedRow{{s: other, pos: 3*p - 1}})
	n1 := l1.n
	d.limit = d.used + kp.pageBytes(l1) - 1
	if !d.evictForBytes(1, kp, l1, 1) || l1.n <= n1 || d.KVEvictions == 0 {
		t.Fatalf("the other layer above its floor: layer 1 at %d pages from %d, %d page(s) sent home, layer 0 at %d (%q)",
			l1.n, n1, d.KVEvictions, l0.n, d.LastErr)
	}
}

// TestKVPoolKeepsPagesAcrossAResize writes distinct words into every owned page
// of three layer shapes -- f32, packed f16 and MLA -- on every real device,
// grows each layer past its size and compacts it back after a sequence whose
// pages sit between the others' is released, and demands both that each page
// reads back word for word through its sequence's run in the layer's table,
// and that the table holds exactly the ids the host has. A compaction that
// copied pages in some other order, copied short, or left a table naming the
// old ids has a page to lose.
func TestKVPoolKeepsPagesAcrossAResize(t *testing.T) {
	devs := realDevices(t)
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host -- this gate proved nothing")
	}
	const p = 64
	for _, dv := range devs {
		t.Run(dv.API(), func(t *testing.T) {
			g, err := New([]Slot{{Dev: dv, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			d := g.devs[0]
			d.mu.Lock()
			defer d.mu.Unlock()
			kp := newKVPool(p, 0)
			defer d.freeKVPool(kp)
			geoms := []kvGeom{{kvRow: 96}, {kvRow: 96, pool: composer.Pool{Half: true}}, {kvRow: 72, mla: true}}
			for li, gm := range geoms {
				if err := d.addKVLayer(kp, li, gm, 1); err != nil {
					t.Fatal(err)
				}
			}
			a, b, c := seqID{1, 0}, seqID{2, 0}, seqID{3, 0}
			// Interleaved one page at a time, so c's pages end up between a's
			// and b's in every layer.
			for i := 0; i < 4; i++ {
				for _, s := range []seqID{a, c, b} {
					for li := range geoms {
						if err := d.allocPages(0, kp, kp.layers[li], s, 1); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
			// A word is keyed by the sequence and its page's position in it, not
			// by the id, which a compaction changes.
			word := func(li int, s seqID, j, half, i int) uint32 {
				return uint32((li*7919+int(s.sid)*104729+j*31+half*17)*1_000_003+i) * 2654435761
			}
			type bufWords struct {
				li, half, words int
			}
			var halves []bufWords
			for li, gm := range geoms {
				halves = append(halves, bufWords{li, 0, gm.kWords(p)})
				if gm.vWords(p) > 0 {
					halves = append(halves, bufWords{li, 1, gm.vWords(p)})
				}
			}
			buf := func(h bufWords) backend.Buf {
				if h.half == 0 {
					return kp.layers[h.li].k
				}
				return kp.layers[h.li].v
			}
			for _, h := range halves {
				for _, s := range []seqID{a, b} {
					for j, id := range kp.layers[h.li].owned[s] {
						w := make([]byte, h.words*4)
						for i := 0; i < h.words; i++ {
							binary.LittleEndian.PutUint32(w[4*i:], word(h.li, s, j, h.half, i))
						}
						if err := buf(h).WriteAt(int(id)*h.words*4, w); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
			check := func(when string) {
				t.Helper()
				// allocPages queues its table writes (flushTabs); a reader of
				// the tables flushes first, as every one in the tier does.
				if err := d.flushTabs(); err != nil {
					t.Fatal(err)
				}
				for _, h := range halves {
					l := kp.layers[h.li]
					all := make([]byte, l.n*h.words*4)
					if err := buf(h).Read(all); err != nil {
						t.Fatal(err)
					}
					tab := make([]byte, kp.tabWords*4)
					if err := l.tab.Read(tab); err != nil {
						t.Fatal(err)
					}
					for _, s := range []seqID{a, b} {
						r := kp.ranges[s]
						for j, id := range l.owned[s] {
							if got := binary.LittleEndian.Uint32(tab[(r.off+j)*4:]); got != id {
								t.Fatalf("%s: layer %d's table says %v page %d is %d, the host says %d",
									when, h.li, s, j, got, id)
							}
							for i := 0; i < h.words; i++ {
								got := binary.LittleEndian.Uint32(all[(int(id)*h.words+i)*4:])
								if want := word(h.li, s, j, h.half, i); got != want {
									t.Fatalf("%s: layer %d %v page %d (id %d) half %d word %d reads %#x, want %#x",
										when, h.li, s, j, id, h.half, i, got, want)
								}
							}
						}
					}
				}
			}
			check("written")
			n := kp.layers[0].n
			for li := range geoms {
				if err := d.allocPages(0, kp, kp.layers[li], c, n+8); err != nil {
					t.Fatal(err)
				}
			}
			check("after growing")
			big := kp.layers[0].n
			for li := range geoms {
				l := kp.layers[li]
				l.releasePages(c)
				l.fence()
				if err := d.shrinkKVLayer(kp, l, 0); err != nil {
					t.Fatal(err)
				}
				if want := 1 + len(l.owned[a]) + len(l.owned[b]); l.n != want {
					t.Fatalf("layer %d compacted to %d pages, want %d", li, l.n, want)
				}
			}
			check("after compacting")
			t.Logf("%d -> %d -> %d pages a layer, every live page intact through its table", n, big, kp.layers[0].n)
		})
	}
}

// TestMigratedHistoryCanGoHome holds a history sent up from the host to the
// pages a submission's would be: a restored prefix waiting for its first step
// is cold history, and a call short of room sends its full pages home rather
// than refusing. Without the written mark the migration leaves, the call is
// refused with every page held by a sequence that could give them back.
func TestMigratedHistoryCanGoHome(t *testing.T) {
	dev := &fakeDev{}
	g, err := New([]Slot{{Dev: dev, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	d := g.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()

	const p, row = 64, 16
	kp := newKVPool(p, 0)
	d.kvp = kp
	if err := d.addKVLayer(kp, 0, kvGeom{kvRow: row}, 1); err != nil {
		t.Fatal(err)
	}
	l := kp.layers[0]
	up, cur := seqID{2, 0}, seqID{1, 0}
	k, v := make([]float32, 3*p*row), make([]float32, 3*p*row)
	if err := d.pagedMigrate(up.sid, 0, 0, k, v, 3*p, true); err != nil {
		t.Fatal(err)
	}
	if err := d.shrinkKVLayer(kp, l, 0); err != nil {
		t.Fatal(err)
	}
	d.limit = d.used
	if err := d.allocPages(cur.sid, kp, l, cur, 1); err != nil || len(l.home[up]) == 0 {
		t.Fatalf("a call short of room beside a migrated history: %v, %d of its page(s) sent home, %d free",
			err, len(l.home[up]), len(l.free))
	}
}

// TestExpectKVGrowsEveryLayerOnceNearTheLimit holds ExpectKV to the room a
// prompt's growth needs: the pools grown and the one old pair live while a
// layer's new one is filled, not a whole new layer more. At exactly that
// budget every layer takes the prompt's pages once, on the card, and a
// windowed layer takes its window rather than the prompt; at a budget a few
// pages short, every attention layer takes the same most it can, where it
// otherwise took nothing and grew chunk after chunk.
func TestExpectKVGrowsEveryLayerOnceNearTheLimit(t *testing.T) {
	const p, pos, layers, win = 64, 64 * 40, 4, 64 * 3
	setup := func(short int) (*devTier, *kvPool, func()) {
		g, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
		if err != nil {
			t.Fatal(err)
		}
		d := g.devs[0]
		d.mu.Lock()
		kp := newKVPool(p, 0)
		d.kvp, d.paged = kp, true
		for li := range layers {
			if err := d.addKVLayer(kp, li, kvGeom{kvRow: 16}, 2); err != nil {
				t.Fatal(err)
			}
		}
		kp.layers[layers-1].win = win
		pb := kp.pageBytes(kp.layers[0])
		pages := pos / p
		winPages := windowHeld(kp.layers[layers-1], p, device.MaxPrefillChunk)
		var grown uint64
		for li, l := range kp.layers {
			need := pages
			if li == layers-1 {
				need = winPages
			}
			grown += pb * uint64(need-len(l.free))
		}
		d.limit = d.used + grown + pb*2 + d.scratch + d.reserved() + d.slack() - pb*uint64(short)
		d.mu.Unlock()
		return d, kp, g.Close
	}

	d, kp, done := setup(0)
	d.expectKV(pos)
	d.mu.Lock()
	for li, l := range kp.layers {
		want := pos / p
		if li == layers-1 {
			if l.n >= want {
				t.Fatalf("the windowed layer took %d pages of a %d-page prompt: it holds its window", l.n, want)
			}
			continue
		}
		if len(l.free) < want {
			t.Fatalf("layer %d holds %d free page(s) at the budget its growth needs, %d wanted", li, len(l.free), want)
		}
	}
	if d.KVGrows != layers || d.KVHostCopies != 0 {
		t.Fatalf("%d growth(s), %d through the host, over %d layers", d.KVGrows, d.KVHostCopies, layers)
	}
	d.mu.Unlock()
	done()

	d, kp, done = setup(layers * 3)
	d.expectKV(pos)
	d.mu.Lock()
	defer done()
	defer d.mu.Unlock()
	free := -1
	for li := range layers - 1 {
		l := kp.layers[li]
		if free < 0 {
			free = len(l.free)
		}
		if len(l.free) != free || free <= 2 || free >= pos/p {
			t.Fatalf("a few pages short, layer %d holds %d free page(s), layer 0 %d, of %d wanted", li, len(l.free), free, pos/p)
		}
	}
	if d.KVHostCopies != 0 {
		t.Fatalf("%d growth(s) through the host", d.KVHostCopies)
	}
}

// TestWindowHeldIsWhatAWindowedLayerHolds writes a sequence chunk by chunk
// through a windowed layer the way pagedAppend does and holds the most pages
// it ever held to windowHeld: never above it, and reaching it at some window
// for every page size and chunk, so ExpectKV asks a windowed layer for what
// it holds and not a page more or less.
func TestWindowHeldIsWhatAWindowedLayerHolds(t *testing.T) {
	g, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	d := g.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, p := range []int{16, 64} {
		for _, chunk := range []int{1, 24, device.MaxPrefillChunk} {
			for _, chunked := range []bool{false, true} {
				reached := false
				for win := 1; win <= 2*p; win++ {
					kp := newKVPool(p, 0)
					d.kvp = kp
					if err := d.addKVLayer(kp, 0, kvGeom{kvRow: 4}, 1); err != nil {
						t.Fatal(err)
					}
					l := kp.layers[0]
					l.win, l.chunked = win, chunked
					s := seqID{1, 0}
					peak := 0
					for start := 0; start < win+device.KVWindowSlack+4*chunk+2*p; start += chunk {
						end := start + chunk
						if err := d.allocPages(1, kp, l, s, (end+p-1)/p-len(l.owned[s])); err != nil {
							t.Fatal(err)
						}
						held := len(l.fenced)
						for _, id := range l.owned[s] {
							if id != 0 {
								held++
							}
						}
						peak = max(peak, held)
						if err := d.windowPages(1, kp, 0, l, seqEnd{s: s, start: start, end: end}); err != nil {
							t.Fatal(err)
						}
						l.fence()
					}
					want := windowHeld(l, p, chunk)
					if peak > want {
						t.Fatalf("page %d, chunk %d, window %d (chunked %v): held %d pages, windowHeld says %d",
							p, chunk, win, chunked, peak, want)
					}
					reached = reached || peak == want
					d.freeKVPool(kp)
				}
				if !reached && !chunked {
					t.Fatalf("page %d, chunk %d: no window held windowHeld's pages -- it asks for more than a layer holds", p, chunk)
				}
			}
		}
	}
}

// A layer the pagedAppend call in progress has yet to take pages in keeps the
// pages it takes there when another layer grows (kvToTake), for every sequence
// the call carries: a layer already served for the first keeps the second's.
// The rest go, through the host when the card cannot hold both pairs.
func TestAGrowthLeavesALayerItHasNotReachedItsPages(t *testing.T) {
	g, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	d := g.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()
	const p, take, second = 64, 4, 2
	kp := newKVPool(p, 0)
	d.kvp = kp
	for li := range 3 {
		if err := d.addKVLayer(kp, li, kvGeom{kvRow: 16}, 1); err != nil {
			t.Fatal(err)
		}
	}
	grow, ahead, behind := kp.layers[0], kp.layers[1], kp.layers[2]
	s, s2, gone := seqID{1, 0}, seqID{3, 0}, seqID{2, 0}
	held := map[*kvLayerPool]int{ahead: 1, behind: 1 + take}
	for _, l := range []*kvLayerPool{ahead, behind} {
		if err := d.allocPages(1, kp, l, s, held[l]); err != nil {
			t.Fatal(err)
		}
		if err := d.allocPages(1, kp, l, gone, 2*take); err != nil {
			t.Fatal(err)
		}
		l.releasePages(gone)
		l.fence()
		held[l] = l.n - len(l.free)
	}
	d.kvSeqs = []seqEnd{{s: s, end: (1 + take) * p, start: p}, {s: s2, end: second * p, start: 0}}
	d.kvShare = -1
	defer func() { d.kvSeqs = nil }()
	d.limit = d.used
	if d.kvCompact(1<<40, grow) {
		t.Fatal("a terabyte of room reported")
	}
	for _, c := range []struct {
		name string
		l    *kvLayerPool
		want int
	}{{"the layer ahead", ahead, take + second}, {"the layer served for the first sequence", behind, second}} {
		if c.l.n != held[c.l]+c.want || len(c.l.free) != c.want {
			t.Errorf("%s holds %d pages, %d free (want %d, %d)", c.name, c.l.n, len(c.l.free), held[c.l]+c.want, c.want)
		}
	}
	if d.KVHostCopies < 1 {
		t.Fatalf("%d host copies: the card could hold both pairs and the gate proves nothing", d.KVHostCopies)
	}
}
