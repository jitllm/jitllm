//go:build jitllmfault

package engine

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// TestTwoTiersOnACardShareItsFloorSeesALeak runs the two tiers' ledger
// check against a leak (gpu.Faults' "leak": every raise keeps a buffer on
// the card): the check must name it.
func TestTwoTiersOnACardShareItsFloorSeesALeak(t *testing.T) {
	f := &gpu.Faults{}
	f.SetFloorFault("leak")
	left := twoTiersShareTheFloor(t, true, gpu.WithFaults(f))
	for _, l := range left {
		t.Log(l)
	}
	if len(left) == 0 {
		t.Fatal("VIOLATION NOT SEEN: every raise kept a buffer on the card and the ledger check found nothing")
	}
}

// TestASiblingTierKeepsItsParentsFloorViolation runs the sibling's gate on
// a sibling that inherits no floor (gpu.Faults' "sibling"): the gate must
// see it keep its room, its walks and its blocks, on the card.
func TestASiblingTierKeepsItsParentsFloorViolation(t *testing.T) {
	f := &gpu.Faults{}
	f.SetFloorFault("sibling")
	fails := siblingKeepsTheFloor(t, gpu.WithFaults(f))
	for _, l := range fails {
		t.Log(l)
	}
	for _, l := range fails {
		if strings.Contains(l, "kept its room under the floor") {
			return
		}
	}
	t.Fatal("VIOLATION NOT SEEN: a sibling with no floor and the gate found it giving its room back")
}
