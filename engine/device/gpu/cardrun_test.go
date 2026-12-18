package gpu

import "testing"

// A step on the card that misses runs its blocks from the miss again, so
// the device tries one only after a run of steps that missed nothing, the
// run it waits for doubling at each step on the card that missed. Where two
// steps in three miss nothing -- most of a paged model's steps, none of its
// runs long -- the card is tried a handful of times, not at every clean
// step; where every step hits, every step runs on the card.
func TestAStepOnTheCardWaitsForARun(t *testing.T) {
	g := &devTier{devShared: &devShared{Config: &Config{}}, devSess: &devSess{}}
	step := func(missed bool) (tried bool) {
		tried = g.cardMode()
		g.hits.ran(missed, tried)
		return tried
	}
	if g.cardMode() {
		t.Fatal("the card was tried before any step missed nothing")
	}
	failed := 0
	for i := range 300 {
		if step(i%3 == 2) && i%3 == 2 {
			failed++
		}
	}
	if failed > 3 {
		t.Fatalf("%d steps on the card missed in 300 where one in three misses", failed)
	}
	g.hits = cardHits{need: g.hits.need}
	tried := 0
	for range 300 {
		if step(false) {
			tried++
		}
	}
	if tried < 300-cardNeedMost {
		t.Fatalf("%d of 300 steps that all hit ran on the card", tried)
	}
}
