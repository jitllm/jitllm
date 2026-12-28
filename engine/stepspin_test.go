package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestABatchedStepSpinsAcrossTheCardsWait: a step of the batch's joint arm
// (StepJoint, as the server steps a lone session) whose card called the CPU
// device twice or more, its own work between, leaves the CPU device's
// workers spinning across the longest of those waits, as a token of Forward
// does (spinAcross). synth-hf-ergo, every block on the card, its experts in
// a page space of one selection a block with the misses priced to the host
// (TestSplitSelectionRunsWhereItsPagesAre's placement): the steps whose card
// called the CPU device across a wait (Instance.crossGap, reset at each
// step's start) are counted, and each must leave the pool's budget at that
// wait and a quarter. Both counts are asserted, so a placement that never
// split fails rather than passes.
//
// VIOLATION SIGNATURE. The joint arm's spinFrom/spinAfter removed: the
// budget stays the pool's own and every crossing step is counted unspun.
func TestABatchedStepSpinsAcrossTheCardsWait(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61}
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), hostMisses()}, streamedSpace(splitSlots(m))...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			s := testInstance(t, m, len(ids)+16, WithKVF16(false), WithMissedPicks(true))
			defer s.Close()
			if err := s.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if !s.Steppable() {
				t.Fatalf("the instance takes no joint step: %v", s.StepRefusal())
			}
			pool := cpudev.PoolOf(s.Devices())
			if pool == nil {
				t.Fatal("no CPU device among the instance's devices")
			}
			crossed, spun := 0, 0
			for p := range ids {
				b := g.Stats()
				if _, err := StepJoint([]Run{{Instance: s, Tokens: ids[p : p+1], Logits: true, Argmax: true}}, nil); err != nil {
					t.Fatalf("pos %d: %v (%s)", p, err, g.Err())
				}
				a := g.Stats()
				gap, got := s.crossGap, pool.SpinBudget()
				t.Logf("pos %d: %d blocks split, longest wait between the card's calls %v, the pool spins %v",
					p, a.SplitSteps-b.SplitSteps, gap, got)
				if gap <= 0 {
					continue
				}
				crossed++
				if got == gap+gap/4 {
					spun++
				}
			}
			if crossed < len(ids)/2 {
				t.Fatalf("%d of %d steps called the CPU device across the card's wait: the configuration under test was not selected", crossed, len(ids))
			}
			if spun != crossed {
				t.Fatalf("%d of %d joint steps that called the CPU device across the card's wait left its workers spinning across it", spun, crossed)
			}
		})
	}
}
