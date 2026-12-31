//go:build jitllmfault

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// TestAPictureFormedAtAStepIsSeen is TestAPictureComposesNothingAtAStepOnACard's
// violation: the card forms again, at the picture prompt's steps, parts its
// placement formed (gpu.Faults.SetStepForms), and the gate must see it on
// every card.
func TestAPictureFormedAtAStepIsSeen(t *testing.T) {
	seen := 0
	eachPictureOnACard(t, func(t *testing.T, at pictureAtStep) {
		f := &gpu.Faults{}
		err := at.run(func(*gpu.GPU) { f.SetStepForms(4) }, gpu.WithFaults(f))
		if f.StepFormed() == 0 {
			t.Fatal("the fault formed no part at a step: the violation never ran")
		}
		if err == nil {
			t.Fatalf("VIOLATION: %d parts formed again at a step and the gate saw nothing", f.StepFormed())
		}
		t.Logf("the violation (%d parts formed at a step): %v", f.StepFormed(), err)
		seen++
	})
	if seen == 0 {
		nothingRan(t, "no fixture's picture prompt ran on a card: the violation proved nothing")
	}
}
