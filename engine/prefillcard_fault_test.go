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
// that reads wrong at every token after it. A device whose composer forms
// no call of a few rows in a capacity (no matrix unit, so no bands) slices
// nothing: each arm reads there what it reads honest, to the bit, and the
// device is named as one the fault does not reach. Some device must catch
// it.
func TestCardPrefillDiscriminates(t *testing.T) {
	reached := 0
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			caught, alike, arms := 0, 0, 0
			for _, arm := range prefillCardArms() {
				if arm.attends {
					continue
				}
				arms++
				t.Run(arm.name, func(t *testing.T) {
					_, _, honest := prefillOnCard(t, dev, arm)
					var faults gpu.Faults
					faults.SetRowsFault("slicefirst")
					_, _, r := prefillOnCard(t, dev, arm, gpu.WithFaults(&faults))
					t.Logf("under slicefirst: last-token NMSE %.3e, %d decode steps alike %s; honest %.3e, %d alike",
						r.nmse, r.agreed, r.parted, honest.nmse, honest.agreed)
					switch {
					case r.misses(false):
						caught++
					case r == honest:
						alike++
					}
				})
			}
			switch {
			case caught > 0:
				reached++
			case alike == arms:
				t.Logf("%s: every recurrent arm reads under slicefirst what it reads honest: its prompt forms no row slice", dev)
			default:
				t.Fatalf("under slicefirst every recurrent arm held the bar and %d of %d moved: the gate cannot see a call making another tile's rows", arms-alike, arms)
			}
		})
	}
	if reached == 0 {
		t.Fatalf("no device's prompt was caught under slicefirst: the gate reaches no row slice")
	}
}
