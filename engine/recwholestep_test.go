package engine

import (
	"context"
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAPromptRunsWholeAfterAStep: a hybrid's prompt on the CPU runs every
// linear block's rows whole whatever step ran before it. Two sessions on
// one instance step together with the later row at the earlier position, so
// the step's rows run a row at a time out of their order; a third session's
// prompt then runs, and every linear block's rows of it must run whole, none
// a row at a time. A prompt that read the step's order took the row-at-a-time
// form for its first linear block, which folds the scan in another order:
// a session's first logits then depended on which session's step came
// before its prompt (server.TestHostBatchSampledRowsEqualAlone).
func TestAPromptRunsWholeAfterAStep(t *testing.T) {
	p := testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")
	if _, err := os.Stat(fixtureSource(p)); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	linear := 0
	for li := range m.Cfg.NLayer {
		if m.Cfg.LayerKind(li).Recurrent() {
			linear++
		}
	}
	if linear == 0 {
		t.Fatalf("%s has no linear block", p)
	}
	ctx := context.Background()
	in := testInstance(t, m, 64)
	defer in.Close()
	pool := NewPool()
	if err := pool.Serve(in, 0); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := pool.Unserve(in); err != nil {
			t.Error(err)
		}
	}()
	prefill := func(p []int32) *Session {
		t.Helper()
		s, err := pool.NewSession(64)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
			_, err := in.Prefill(p)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		return s
	}
	long := prefill([]int32{1, 65, 108, 250, 205, 63})
	defer long.Close()
	short := prefill([]int32{1, 45, 79, 33})
	defer short.Close()
	runs := []Run{{Session: long, Tokens: []int32{17}, Logits: true}, {Session: short, Tokens: []int32{19}, Logits: true}}
	for _, r := range runs {
		if err := r.Session.Acquire(ctx, PhaseGenerate); err != nil {
			t.Fatal(err)
		}
	}
	before := in.Account(device.CPU).Steps
	if _, err := StepRuns(runs); err != nil {
		t.Fatal(err)
	}
	after := in.Account(device.CPU).Steps
	if after.Stepped-before.Stepped < linear {
		t.Fatalf("the step ran %d linear block steps a row at a time, want %d: its rows did not run out of their order",
			after.Stepped-before.Stepped, linear)
	}
	late := prefill([]int32{1, 72, 301, 44, 90})
	defer late.Close()
	end := in.Account(device.CPU).Steps
	whole, stepped := end.Whole-after.Whole, end.Stepped-after.Stepped
	t.Logf("the prompt after the step: %d linear block steps whole, %d a row at a time, of %d linear blocks", whole, stepped, linear)
	if whole < linear || stepped != 0 {
		t.Fatalf("a prompt after a step out of order ran %d linear block steps whole and %d a row at a time, want %d whole and none a row at a time",
			whole, stepped, linear)
	}
}
