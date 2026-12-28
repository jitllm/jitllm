package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// openGPU is gpu.OpenWith for a model gate. With JITLLM_TEST_PERSIST set the
// tier runs the persistent decode path (gpu.WithPersist), and with
// JITLLM_TEST_PERSIST=deps orders those kernels with dependency counters
// (gpu.WithPersistDeps), either before the gate's own options, which still
// decide; the tier then fails t when it ends if it ran a block's launches down
// the path and launched no persistent kernel (none ordered by dependency
// counters, for deps): the gate ran the per-op path -- or if a step met
// launches no placement had composed a plan for: composition happens when a
// block is placed, never at a step.
// noStepWidth states no ragged step, for a gate that runs none and sizes a
// budget or a ledger by what a placement charges: the step's forms and per-row
// logits are not part of either.
func noStepWidth() gpu.Option {
	return gpu.WithConfig(func(c *gpu.Config) { c.StepRows = 0 })
}

func openGPU(t testing.TB, opts ...gpu.Option) (*gpu.GPU, error) {
	mode := os.Getenv("JITLLM_TEST_PERSIST")
	switch mode {
	case "":
	case "deps":
		opts = append([]gpu.Option{gpu.WithPersistDeps(true, 0)}, opts...)
	default:
		opts = append([]gpu.Option{gpu.WithPersist(true, 0)}, opts...)
	}
	// The tier forms a ragged step's head only where its caller states a step
	// width (gpu.Config.StepRows): the gates here run ragged steps, so each
	// is given the server's width before its own options, which still decide
	// (TestStepRowsStatesTheRaggedHead states none).
	g, err := gpu.OpenWith(append([]gpu.Option{gpu.WithAdmit(testdevices.Admit()),
		gpu.WithConfig(func(c *gpu.Config) { c.StepRows = device.MaxPrefillChunk })}, opts...)...)
	if err != nil || g == nil || mode == "" {
		return g, err
	}
	t.Cleanup(func() {
		runs, launched, deps, unplanned := g.PersistLaunched()
		switch {
		case unplanned > 0:
			t.Errorf("JITLLM_TEST_PERSIST is set and %d of %d runs of a block's launches found no plan composed at the block's placement: they ran per-op", unplanned, runs)
		case runs > 0 && launched == 0:
			t.Errorf("JITLLM_TEST_PERSIST is set and %d runs of a block's launches launched no persistent kernel: the gate ran the per-op path", runs)
		case mode == "deps" && launched > 0 && deps == 0:
			t.Errorf("JITLLM_TEST_PERSIST=deps is set and none of %d persistent kernels was ordered by dependency counters", launched)
		}
	})
	return g, err
}

// persistPlanned fails t, a model's subtest on a tier openGPU opened, if
// under JITLLM_TEST_PERSIST any of its steps met launches no placement had
// planned: the tier's own check sums every model it ran.
func persistPlanned(t *testing.T, g *gpu.GPU) {
	if os.Getenv("JITLLM_TEST_PERSIST") == "" {
		return
	}
	_, _, _, before := g.PersistLaunched()
	t.Cleanup(func() {
		if _, _, _, n := g.PersistLaunched(); n != before {
			t.Errorf("%d runs of a block's launches found no plan composed at the block's placement (first: %s)", n-before, g.Stats().PersistUnplannedWhy)
		}
	})
}
