package engine

import (
	"testing"
	"time"
)

// A token whose card called the CPU device twice with the card's work between
// has the CPU device's workers spin across at least that wait; a token of one
// call or none leaves the pool's own budget.
func TestSpinAcrossCoversTheCardsWait(t *testing.T) {
	s := &Instance{}
	const wait = 3 * time.Millisecond
	s.crossCall()
	s.crossReturned()
	time.Sleep(wait)
	s.crossCall()
	s.crossReturned()
	if d := s.spinWait(); d < wait {
		t.Fatalf("spun %v across a %v wait between two host calls", d, wait)
	}

	s.crossGap, s.crossEnd = 0, time.Time{}
	s.crossCall()
	s.crossReturned()
	if d := s.spinWait(); d != 0 {
		t.Fatalf("spun %v for a token of one host call", d)
	}
}
