package gpu

import (
	"strings"
	"testing"
)

// TestADeclinedBlockLeavesNoStreamMark: a block the card marks streamed
// because held for good it would take the slot the streamed blocks swap
// through, and then declines, leaves no mark. Left behind, the mark outlived
// the stream it was asked beside: once a prompt stopped streaming, the
// block's next offer skipped the question, was admitted streamed beside a
// resident block it may never page out, and its first page-in failed the
// prompt with nothing to page out. Block 0 is resident, block 1 streamed,
// on a budget of two; block 2 is offered unmarked, as a re-offer is. The
// violation is the mark left by the decline.
func TestADeclinedBlockLeavesNoStreamMark(t *testing.T) {
	p := pagePlan()
	g, err := New([]Slot{{Dev: &fakeDev{}, Bytes: cardFor(t, p, 2)}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(g.Close)
	ws := pageBlocks(p, 3)
	if !g.PrepLayer(0, p, ws[0]) {
		t.Fatalf("block 0 declined: %s", g.Err())
	}
	g.Stream(1, true)
	if !g.PrepLayer(1, p, ws[1]) {
		t.Fatalf("block 1 declined: %s", g.Err())
	}
	d := g.devs[0]
	marked := func(li int) bool {
		d.mu.Lock()
		defer d.mu.Unlock()
		return d.stream[li]
	}
	if g.PrepLayer(2, p, ws[2]) {
		t.Fatalf("block 2 was placed beside a resident and a streamed block on a budget of two (marked %v): the gate proves nothing", marked(2))
	}
	why := g.Err()
	if strings.Contains(why, "is placed resident") {
		t.Fatalf("block 2 was declined as a resident block (%s): the card never marked it streamed, so the gate proves nothing", why)
	}
	if marked(2) {
		t.Fatalf("block 2 was declined (%s) and keeps the stream mark its offer set", why)
	}

	// The stream ends, as a prompt's does: the streamed block goes home and
	// nothing on the card is streamed. The block offered again is decided as
	// what it now is.
	g.Stream(1, false)
	g.ReleaseLayers(1, 2)
	placed := g.PrepLayer(2, p, ws[2])
	if placed && marked(2) {
		t.Fatal("block 2 was placed streamed on a card that streams nothing beside a resident block 0: no victim for its page-ins but itself")
	}
	t.Logf("block 2 declined while block 1 streamed (%s); offered again after the stream: placed %v, streamed %v", why, placed, marked(2))
}
