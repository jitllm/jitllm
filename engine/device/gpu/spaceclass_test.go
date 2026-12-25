package gpu

import (
	"fmt"
	"testing"
)

// spaceFault is what is wrong with space sp's layout, "" for nothing: its
// classes widest first, each a run of slots its stride apart from where
// the last ended, every stride a multiple of spaceAlign and no narrower
// than the page any block of the class lays out (spaceLayout), so no two
// slots' pages share a byte; every block's views starting at its class's
// base and reaching its class's last slot within the buffer, and every
// page it holds in a slot of its class.
func spaceFault(sp *expSpace) string {
	at, first := 0, 0
	for i, c := range sp.cls {
		switch {
		case i > 0 && c.stride > sp.cls[i-1].stride:
			return fmt.Sprintf("class %d of %d-byte slots after one of %d", i, c.stride, sp.cls[i-1].stride)
		case c.stride <= 0 || c.stride%spaceAlign != 0:
			return fmt.Sprintf("class %d's stride %d is not a multiple of %d", i, c.stride, spaceAlign)
		case c.at != at || c.first != first:
			return fmt.Sprintf("class %d starts at byte %d, slot %d; the last ended at %d, slot %d", i, c.at, c.first, at, first)
		case sp.spaceBase(i) < 0 || sp.spaceBase(i)%spaceAlign != 0:
			return fmt.Sprintf("class %d's views start at byte %d", i, sp.spaceBase(i))
		case c.n <= 0:
			return fmt.Sprintf("class %d holds %d slots", i, c.n)
		}
		at += c.n * c.stride
		first += c.n
	}
	if uint64(at) != sp.bytes() || first != sp.slots() {
		return fmt.Sprintf("the classes take %d bytes in %d slots, the space %d in %d", at, first, sp.bytes(), sp.slots())
	}
	if b, ok := sp.buf.(*fakeBuf); ok && b.n != at {
		return fmt.Sprintf("a buffer of %d bytes for a space of %d", b.n, at)
	}
	for _, st := range sp.members {
		c := sp.cls[st.cls]
		if _, page := spaceLayout(st.sh); page > c.stride {
			return fmt.Sprintf("block %d's %d-byte page in slots %d bytes apart: each overlaps the next", st.li, page, c.stride)
		}
		for e, s := range st.slotOf {
			if s >= 0 && sp.slotClass(s) != st.cls {
				return fmt.Sprintf("block %d's expert %d in slot %d of class %d, its class %d", st.li, e, s, sp.slotClass(s), st.cls)
			}
		}
	}
	return ""
}

// viewFault is what is wrong with the views blocks ls read space sp
// through: each plane where its layout puts it past its class's base, its
// last slot within the buffer.
func viewFault(sp *expSpace, ls []*layer) string {
	for _, l := range ls {
		st := l.stream
		c := sp.cls[st.cls]
		off, _ := spaceLayout(st.sh)
		for m, b := range l.banks() {
			if b == nil || *b == nil {
				continue
			}
			v, ok := (*b).qs.(*fakeView)
			if !ok {
				return fmt.Sprintf("block %d's bank %d is not a view of the space", st.li, m)
			}
			end := v.off + (c.first+c.n-1)*c.stride + st.sh[m][0]
			switch {
			case v.off != sp.spaceBase(st.cls)+off[m][0]:
				return fmt.Sprintf("block %d's bank %d starts at byte %d, its class's base %d and its plane %d", st.li, m, v.off, sp.spaceBase(st.cls), off[m][0])
			case v.off+v.n < end || end > int(sp.bytes()):
				return fmt.Sprintf("block %d's bank %d reaches byte %d of %d; its last slot ends at %d", st.li, m, v.off+v.n, sp.bytes(), end)
			}
		}
	}
	return ""
}

// TestSpaceClassesHoldEveryPage: a model whose expert pages come in several
// sizes takes a class of slots a size in the card's page space, each slot
// its own page apart (strideOf), so a room the pages fill packed by size
// holds every page of every block at once: each block misses each expert
// once, evicts nothing, and hits from then on. A room short of that gives
// each class the same share of its pages (splitSpace). Seeds made as the
// blocks are offered take a class for each size, and the space's bytes
// come back whole when its blocks leave.
//
// VIOLATION SIGNATURE. Slots of the widest page for every class hold fewer
// pages than the blocks have in the same room (the arithmetic below says
// how many). A class laid out at a stride one alignment short of its page
// puts each page over the next slot's first bytes: spaceFault names it.
func TestSpaceClassesHoldEveryPage(t *testing.T) {
	const k, experts = 2, 16
	// Three page sizes, interleaved the way a model's formats fall.
	planes := []int{1000, 1000, 1300, 1000, 2000, 1300, 1000}
	d := &fakeDev{}
	gt, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(gt.Close)
	g := gt.devs[0]
	strides := spaceStreamsOf(t, g, d, planes, k, experts)
	g.mu.Lock()
	defer g.mu.Unlock()
	banks := d.Allocated()
	var packed uint64
	widest, pages := 0, experts*len(planes)
	for _, s := range strides {
		packed += uint64(experts * s)
		widest = max(widest, s)
	}
	if uniform := int(packed / uint64(widest)); uniform >= pages {
		t.Fatalf("the fixture's %d pages fit %d slots of the widest page: its sizes are not ragged", pages, uniform)
	}

	// Seeds as the blocks are offered: a class a size, a slot past a
	// selection each.
	ls := make([]*layer, len(planes))
	for li := range planes {
		ls[li] = g.layers[li]
		g.spaceAtOffer(ls[li])
	}
	sp := g.space
	switch {
	case sp == nil || !sp.seed:
		t.Fatalf("the offers made no seed: %+v", sp)
	case len(sp.cls) != 3 || sp.slots() != 3*(k+1):
		t.Fatalf("a seed of %d classes, %d slots, want 3 of %d", len(sp.cls), sp.slots(), k+1)
	case len(g.spaceLayers()) != len(planes):
		t.Fatalf("%d of %d blocks in the seed", len(g.spaceLayers()), len(planes))
	case d.Allocated() != banks+sp.bytes():
		t.Fatalf("the card holds %d bytes, the banks %d and the seed %d: a seed made again did not come back", d.Allocated(), banks, sp.bytes())
	}
	if f := spaceFault(sp); f != "" {
		t.Fatal("the seed: " + f)
	}

	// A room that holds every page packed by size.
	owe := g.spaceRoom()
	g.limit = g.used - sp.bytes() + packed + owe
	g.makeSpace(owe)
	sp = g.space
	if sp == nil || sp.seed || sp.bytes() != packed || sp.slots() != pages {
		t.Fatalf("a room of %d bytes made a space of %+v, want every one of %d pages in %d bytes", packed, sp, pages, packed)
	}
	if f := spaceFault(sp) + viewFault(sp, ls); f != "" {
		t.Fatal(f)
	}
	if d.Allocated() != banks+packed {
		t.Fatalf("the card holds %d bytes, the banks %d and the space %d", d.Allocated(), banks, packed)
	}
	for _, c := range sp.cls {
		t.Logf("a class of %d %d-byte slots from byte %d", c.n, c.stride, c.at)
	}
	step := func() {
		for _, l := range ls {
			st := l.stream
			for e := 0; e < experts; e += k {
				for j := range st.sel {
					st.sel[j] = uint32(e + j)
				}
				st.items = st.items[:0]
				st.lookup(g)
			}
		}
	}
	step()
	if sp.held() != pages || g.StreamCacheMisses != pages || g.CrossBlockEvictions != 0 {
		t.Fatalf("every expert selected once: %d pages held of %d, %d misses, %d evictions", sp.held(), pages, g.StreamCacheMisses, g.CrossBlockEvictions)
	}
	step()
	if g.StreamCacheMisses != pages || g.StreamCacheHits != pages {
		t.Fatalf("every expert selected again: %d misses, %d hits; want none past the first %d", g.StreamCacheMisses, g.StreamCacheHits, pages)
	}
	if f := spaceFault(sp); f != "" {
		t.Fatal(f)
	}

	// A charge that leaves the space 60% of the room: each class the same
	// share of its pages, to a slot.
	need := packed * 2 / 5
	if !g.dropCaches(need) {
		t.Fatalf("a %d-byte charge did not fit once the space gave room back", need)
	}
	g.charge(need)
	sp = g.space
	if sp == nil || len(sp.cls) != 3 || sp.bytes() > packed-need {
		t.Fatalf("after a %d-byte charge: %+v, want 3 classes in %d bytes", need, sp, packed-need)
	}
	if f := spaceFault(sp) + viewFault(sp, ls); f != "" {
		t.Fatal(f)
	}
	members := map[int]int{}
	for _, s := range strides {
		members[s]++
	}
	lo, hi := 1.0, 0.0
	for _, c := range sp.cls {
		all := members[c.stride] * experts
		share := float64(c.n-k-1) / float64(all-k-1)
		lo, hi = min(lo, share), max(hi, share)
		t.Logf("a class of %d %d-byte slots of %d pages: %.3f", c.n, c.stride, all, share)
	}
	if hi-lo > 2.0/float64(experts-k-1) {
		t.Fatalf("the classes keep %.3f to %.3f of their pages: not one share", lo, hi)
	}
	if d.Allocated() != banks+sp.bytes() {
		t.Fatalf("the card holds %d bytes, the banks %d and the space %d: the old space did not come back", d.Allocated(), banks, sp.bytes())
	}
	step()
	if f := spaceFault(sp); f != "" {
		t.Fatal(f)
	}

	// The blocks leave: the space's bytes come back whole.
	for _, l := range ls {
		g.unjoin(l)
	}
	g.refund(need)
	if g.space != nil || d.Allocated() != banks {
		t.Fatalf("the blocks left the space: %+v held, the card %d bytes for banks of %d", g.space, d.Allocated(), banks)
	}

	// The violation: a class one alignment short of its page.
	s := strides[0]
	bad := newExpSpace([]spaceClass{{stride: widest, n: k + 1}, {stride: s - spaceAlign, n: k + 1}})
	st := &streamBank{sh: ls[0].stream.sh, li: 0}
	st.join(bad, experts)
	st.cls = bad.classOf(s - spaceAlign)
	if f := spaceFault(bad); f == "" {
		t.Fatalf("a %d-byte page in slots %d bytes apart passed", s, s-spaceAlign)
	} else {
		t.Logf("the violation: %s", f)
	}
}

// TestSplitSpaceSharesEveryClass: splitSpace gives every class a slot past
// a selection and the same share of the rest, by bytes and by stated
// pages, never past room or pages, and every page where both hold them.
func TestSplitSpaceSharesEveryClass(t *testing.T) {
	const k = 8
	want := []spaceClass{{stride: 4001792, n: 512}, {stride: 3592192, n: 4 * 512}, {stride: 3080192, n: 43 * 512}}
	all := classBytes(want)
	for _, c := range []struct {
		room  uint64
		pages int
	}{{all, 0}, {all + 1, 0}, {all - 1, 0}, {all * 9 / 10, 0}, {all / 2, 0}, {all / 50, 0}, {all, 1000}, {all / 2, 20000}, {all, 24576}} {
		got := splitSpace(want, c.room, c.pages, k)
		if got == nil {
			t.Fatalf("room %d, pages %d: no space", c.room, c.pages)
		}
		b, n := classBytes(got), classSlots(got)
		if b > c.room || c.pages > 0 && n > c.pages {
			t.Fatalf("room %d, pages %d: %d bytes in %d slots", c.room, c.pages, b, n)
		}
		if c.room >= all && (c.pages == 0 || c.pages >= classSlots(want)) && n != classSlots(want) {
			t.Fatalf("room %d, pages %d: %d of %d pages where every one fits", c.room, c.pages, n, classSlots(want))
		}
		lo, hi := 1.0, 0.0
		for i, g := range got {
			if g.n <= k || g.n > want[i].n {
				t.Fatalf("room %d, pages %d: a class of %d slots of %d pages", c.room, c.pages, g.n, want[i].n)
			}
			share := float64(g.n-k-1) / float64(want[i].n-k-1)
			lo, hi = min(lo, share), max(hi, share)
		}
		if hi-lo > 2.0/float64(want[0].n-k-1) {
			t.Fatalf("room %d, pages %d: shares %.4f to %.4f", c.room, c.pages, lo, hi)
		}
		// A room that holds one more slot of a class takes it.
		if b+uint64(want[len(want)-1].stride) <= c.room && (c.pages == 0 || n < c.pages) && n < classSlots(want) {
			t.Fatalf("room %d, pages %d: %d bytes in %d slots leave a slot of %d unspent", c.room, c.pages, b, n, want[len(want)-1].stride)
		}
	}
	if splitSpace(want, uint64(k*4001792*3), 0, k) != nil {
		t.Fatal("a room short of a slot past a selection a class made a space")
	}
}
