package engine

import (
	"github.com/jitllm/jitllm/engine/device"
	"testing"
	"time"
)

// spinPlace is a device that records what the instance asks its idle workers
// to spin for (Spinner).
type spinPlace struct {
	device.BlockPlacer
	d time.Duration
}

func (p *spinPlace) SetSpinning(bool)        {}
func (p *spinPlace) SpinFor(d time.Duration) { p.d = d }

// A token whose card called the CPU device twice with the card's work between
// has the CPU device's workers spin across at least that wait; a token of one
// call or none leaves the pool's own budget.
func TestSpinAcrossCoversTheCardsWait(t *testing.T) {
	sp := &spinPlace{}
	s := &Instance{}
	s.places[routeLanes] = sp
	const wait = 3 * time.Millisecond
	s.crossCall()
	s.crossReturned()
	time.Sleep(wait)
	s.crossCall()
	s.crossReturned()
	s.spinAcross()
	if sp.d < wait {
		t.Fatalf("spun %v across a %v wait between two host calls", sp.d, wait)
	}

	sp.d = 0
	s.crossGap, s.crossEnd = 0, time.Time{}
	s.crossCall()
	s.crossReturned()
	s.spinAcross()
	if sp.d != 0 {
		t.Fatalf("spun %v for a token of one host call", sp.d)
	}
}
