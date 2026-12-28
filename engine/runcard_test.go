package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/nn"
)

// partsOnCard is how many of run tr's head and taps are parts of a device.
func partsOnCard(tr *runState) int {
	n := 0
	for _, p := range tr.cardParts {
		if p != nil {
			n++
		}
	}
	return n
}

// requirePartsOn holds run tr's head and taps to where its last block is:
// every one a part of card g, each run there by the encode that moved
// g's served rows from served, where on; none where not.
func requirePartsOn(t *testing.T, s *Instance, tr *runState, g *gpu.GPU, on bool, served int) {
	t.Helper()
	want, ran := 1+len(tr.run.Graphs.Taps), g.Stats().Steps.Served[nn.PartRows]-served
	switch {
	case on && partsOnCard(tr) != want:
		t.Fatalf("%d of the run's head and %d taps are parts of the card its last block is on (declined %v)",
			partsOnCard(tr), want-1, s.declines)
	case on && ran < want:
		t.Fatalf("the card ran %d rows parts over a picture, not its head and %d taps", ran, want-1)
	case !on && partsOnCard(tr) != 0:
		t.Fatalf("%d of the run's head and taps are parts of a card its last block is not on", partsOnCard(tr))
	}
}
