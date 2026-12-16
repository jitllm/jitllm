package gpu

import "testing"

// TestCardsOfOneMakeShareAComposer: two cards of one make, their ordinals
// aside, form with one composer and the first card's launch cost; a card of
// another make, or of the same make under another API, forms with its own,
// so none of its forms is found under a key it did not compose.
func TestCardsOfOneMakeShareAComposer(t *testing.T) {
	devs := []*fakeDev{{name: "#0 card (x)"}, {name: "#1 card (x)"}, {name: "#2 other (x)"}, {name: "#3 card (x)", api: "other"}}
	var slots []Slot
	for _, d := range devs {
		slots = append(slots, Slot{Dev: d, Bytes: 1 << 40})
	}
	g, err := New(slots, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.Close)
	a, b := g.devs[0].class(), g.devs[1].class()
	if a == nil || a != b {
		t.Fatalf("two cards of one make form apart: %p %p", a, b)
	}
	for i, d := range g.devs[2:] {
		if c := d.class(); c == nil || c == a {
			t.Fatalf("card %d (%s, %s) shares the class of another make: %p", i+2, d.dev.Name(), d.dev.API(), c)
		}
	}
	if l := a.launchOf(5); l != 5 {
		t.Fatalf("the first measured launch is %d, want 5", l)
	}
	if l := b.launchOf(9); l != 5 {
		t.Fatalf("a second card's launch is %d, want the class's 5", l)
	}
	ra, rb := g.devs[0].newComposer(), g.devs[1].newComposer()
	rc := g.devs[2].newComposer()
	if ra == rb {
		t.Fatal("two cards hold one view: neither counts its own forms")
	}
	if ra.FormedHere() != 0 || rb.FormedHere() != 0 || rc.FormedHere() != 0 {
		t.Fatal("a fresh view counts forms it did not form")
	}
}
