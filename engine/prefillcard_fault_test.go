//go:build jitllmfault

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// TestCardPrefillDiscriminates runs the recurrent arms of
// TestPrefillMatchesForward's device arm with every workgroup of a
// producer run in its consumer's making the first tile's rows
// ("slicefirst") and demands one of them miss the bar the honest arms hold
// (RULE 10): a prompt's call making another tile's rows leaves a state
// that reads wrong at every token after it.
func TestCardPrefillDiscriminates(t *testing.T) {
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			caught := 0
			for _, arm := range prefillCardArms() {
				if arm.attends {
					continue
				}
				t.Run(arm.name, func(t *testing.T) {
					var faults gpu.Faults
					faults.SetRowsFault("slicefirst")
					_, _, r := prefillOnCard(t, dev, arm, gpu.WithFaults(&faults))
					t.Logf("under slicefirst: last-token NMSE %.3e, %d decode steps alike %s", r.nmse, r.agreed, r.parted)
					if r.misses(false) {
						caught++
					}
				})
			}
			if caught == 0 {
				t.Fatalf("under slicefirst every recurrent arm held the bar: the gate cannot see a call making another tile's rows")
			}
		})
	}
}
