package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
)

// TestAJointStepReadsBackItsOwnRows steps synth-qwen4exp's sessions -- four
// residual streams -- together and alone on each card, its experts in a page
// space of one selection a block with the misses priced to the host
// (TestSplitSelectionRunsWhereItsPagesAre's placement), so a step is cut into
// submissions where its blocks' experts are sent or run on the host, and
// each brings its residual back to the host. A joint step runs in the
// reserved width, wider than its rows, and it read every stream back at that
// width's rows: on a V100 with a 134 GB mixture, a third of the step.
// Together the sessions match each alone, and their steps read back no more
// bytes than the same tokens alone.
func TestAJointStepReadsBackItsOwnRows(t *testing.T) {
	m, _, opts := openQ4E(t, "synth-qwen4exp")
	defer m.Close()
	ran := 0
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			r := jointReads(t, m, dev, opts)
			ran++
			if !(r.worst < mixtureStepNMSE) {
				t.Fatalf("a joint step disagrees with each session alone: NMSE %.3e at row %d", r.worst, r.at)
			}
			if r.readJoint > r.readAlone {
				t.Fatalf("the joint steps read back %d bytes where the same tokens alone read %d: a step reads more than its rows",
					r.readJoint, r.readAlone)
			}
		})
	}
	if ran == 0 {
		t.Fatal("no device ran")
	}
}

// jointReads runs stepGate on dev for synth-qwen4exp, placed as
// TestAJointStepReadsBackItsOwnRows states, and demands the configuration it
// exists for: several residual streams, the joint steps in a scratch at
// least twice their rows, and cut into several submissions.
func jointReads(t *testing.T, m *model.Model, dev string, opts []Option, extra ...gpu.Option) stepResult {
	t.Helper()
	if m.Cfg.Streams() < 2 {
		t.Fatalf("the fixture carries %d residual stream(s) -- this gate would prove nothing", m.Cfg.Streams())
	}
	g := stepTier(t, m, dev, false, append(append(streamedSpace(splitSlots(m)), hostMisses()), extra...)...)
	defer g.Close()
	r := stepGate(t, m, g, false, append(slices.Clip(opts), WithMissedPicks(true))...)
	rows := r.steps * len(stepPrompts())
	t.Logf("%d joint steps of %d rows: %d submission(s), %d rows of padding; read back %d bytes together, %d alone",
		r.steps, len(stepPrompts()), r.subs, r.padded, r.readJoint, r.readAlone)
	switch {
	case !r.refFinite:
		t.Fatal("a session alone has a non-finite logit -- every comparison against it is degenerate")
	case r.padded < rows:
		t.Fatalf("the joint steps ran %d rows of padding beside %d of their own: no step ran in a scratch twice its rows, "+
			"the case this gate exists for", r.padded, rows)
	case r.subs <= r.steps:
		t.Fatalf("%d submission(s) over %d joint steps: no residual came back before the head, the case this gate exists for",
			r.subs, r.steps)
	}
	return r
}
