package gpu

import "testing"

// TestPagesOfTwoSizesTakeSlotsOfTheirOwn: a card whose streamed blocks'
// expert pages come in two sizes -- four blocks of narrow pages, one of
// wider ones, as a recipe that stores one block's down bank wider makes
// them -- holds them in a page space for each size (makeSpace), the room
// split so that each holds the same share of its blocks' experts. Every
// block joins the space of its own size, and the spaces hold more pages in
// the same bytes than slots of the widest page would. A charge past the
// room takes slots back from both (shrinkSpace), each space bounded at the
// sheets it was formed at.
//
// VIOLATION SIGNATURE. One space whose every slot is as wide as the widest
// block's page holds fewer pages in the same bytes: the narrow blocks'
// slots carry the wide block's padding.
func TestPagesOfTwoSizesTakeSlotsOfTheirOwn(t *testing.T) {
	const k, experts, narrow, wide = 2, 16, 4, 1
	d := &fakeDev{}
	gt, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(gt.Close)
	g := gt.devs[0]
	ns := streamsFrom(t, g, d, 0, narrow, k, experts, 1000)
	ws := streamsFrom(t, g, d, narrow, wide, k, experts, 1300)
	want := uint64(narrow*experts*ns + wide*experts*ws)
	room := want / 2
	g.mu.Lock()
	defer g.mu.Unlock()
	g.limit = g.used + room
	banks := d.Allocated()
	g.makeSpace(g.spaceRoom())
	held, bytes := 0, uint64(0)
	var nNarrow, nWide int
	for _, sp := range g.spaces {
		held += sp.slots()
		bytes += sp.bytes()
		switch sp.stride {
		case ns:
			nNarrow = sp.slots()
		case ws:
			nWide = sp.slots()
		}
	}
	single := int(room / uint64(ws))
	t.Logf("%d bytes of room for pages of %d and %d bytes: %d space(s), %d + %d slots (%d bytes); one space of the widest slots holds %d",
		room, ns, ws, len(g.spaces), nNarrow, nWide, bytes, single)
	switch {
	case len(g.spaceLayers()) != narrow+wide:
		t.Fatalf("%d of %d streamed blocks in a space", len(g.spaceLayers()), narrow+wide)
	case bytes > room || d.Allocated() != banks+bytes:
		t.Fatalf("the spaces hold %d bytes of a %d-byte room, the card %d beside the banks' %d", bytes, room, d.Allocated(), banks)
	case held <= single:
		t.Fatalf("%d pages held in %d bytes, against the %d slots of the widest page the same bytes hold", held, bytes, single)
	case nNarrow != narrow*experts/2 || nWide != wide*experts/2:
		t.Fatalf("%d narrow and %d wide slots, want %d and %d: each size's share of its experts", nNarrow, nWide, narrow*experts/2, wide*experts/2)
	}
	for _, l := range g.spaceLayers() {
		if _, stride := spaceLayout(l.stream.sh); l.stream.sp.stride != stride {
			t.Fatalf("block %d's %d-byte pages in a space of %d-byte slots", l.stream.li, stride, l.stream.sp.stride)
		}
	}
	// A charge of four narrow slots takes slots back from both spaces, each
	// read at the sheets it was formed at.
	need := uint64(4 * ns)
	if !g.dropCaches(need) {
		t.Fatalf("a %d-byte charge did not fit once the spaces gave room back", need)
	}
	g.charge(need)
	after := 0
	for _, sp := range g.spaces {
		after += sp.slots()
	}
	if len(g.spaces) != 2 || after >= held || g.SpaceShrinks != 1 || g.CachesDropped != 0 {
		t.Fatalf("after a %d-byte charge: %d space(s) of %d slots (was %d), %d shrink(s), %d block(s) dropped",
			need, len(g.spaces), after, held, g.SpaceShrinks, g.CachesDropped)
	}
	for _, l := range g.spaceLayers() {
		first := nNarrow
		if l.stream.sp.stride == ws {
			first = nWide
		}
		if got, formed := l.sheets(l.bank(0), 4), l.stream.sp.formed; got != formed || formed != first {
			t.Fatalf("block %d reads %d sheets, its space formed at %d, want the %d it was first made with", l.stream.li, got, formed, first)
		}
	}
}

// TestStatedPagesAreTheCardsTogether: pages stated for the card
// (Config.SpacePages) are what its page spaces hold together, split between
// the sizes as the room is -- each size the same share of its blocks'
// experts -- however much room the card has left.
//
// VIOLATION SIGNATURE. The stated pages capping each space alone give a card
// with two sizes of page twice the pages stated, and a gate that states a
// cache smaller than the experts (TestComposedExpertPagesServe's "cache"
// arms) a cache that holds every one of them.
func TestStatedPagesAreTheCardsTogether(t *testing.T) {
	const k, experts, narrow, wide, stated = 2, 16, 4, 1, 20
	d := &fakeDev{}
	gt, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(gt.Close)
	g := gt.devs[0]
	ns := streamsFrom(t, g, d, 0, narrow, k, experts, 1000)
	ws := streamsFrom(t, g, d, narrow, wide, k, experts, 1300)
	g.mu.Lock()
	defer g.mu.Unlock()
	g.SpacePages = stated
	g.makeSpace(g.spaceRoom())
	held := map[int]int{}
	total := 0
	for _, sp := range g.spaces {
		held[sp.stride] = sp.slots()
		total += sp.slots()
	}
	t.Logf("%d pages stated: %d space(s), %d narrow and %d wide slots", stated, len(g.spaces), held[ns], held[ws])
	wantN, wantW := stated*narrow/(narrow+wide), stated*wide/(narrow+wide)
	if total > stated || held[ns] != wantN || held[ws] != wantW {
		t.Fatalf("%d pages stated for the card, its spaces hold %d (%d narrow, %d wide), want %d and %d", stated, total, held[ns], held[ws], wantN, wantW)
	}
}
