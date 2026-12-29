//go:build amd64 || arm64

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAnIdleModelLeavesADecoderItsFusion: a session decoding on the CPU opens
// as many fused runs, and its pool runs as many phases, per token with a
// second model's instance made beside it on the same crews and left idle as
// it did alone. A server holding a model nobody is using must cost the one
// that is decoding nothing.
func TestAnIdleModelLeavesADecoderItsFusion(t *testing.T) {
	if testing.Short() {
		t.Skip("decodes real models")
	}
	for _, beside := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "stories15M-q8_0.gguf"} {
		t.Run(beside, func(t *testing.T) {
			crews := sched.NewCrews()
			opts := []Option{WithDevices("cpu"), WithPool(cpu.WithSched(sched.WithCrews(crews)))}
			m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			s := testInstance(t, m, 256, opts...)
			tok := int32(1)
			// count decodes n tokens and returns the fused runs and phases they ran.
			count := func(n int) (runs, phases int64) {
				pool := cpudev.PoolOf(s.Devices())
				r0, p0 := s.FusedRuns(), pool.Phases()
				for range n {
					lg, err := s.Forward(tok)
					if err != nil {
						t.Fatal(err)
					}
					tok = Greedy(lg)
				}
				return s.FusedRuns() - r0, pool.Phases() - p0
			}
			const n = 16
			count(8)
			aloneRuns, alonePhases := count(n)
			if aloneRuns == 0 || alonePhases == 0 {
				t.Fatalf("alone, %d tokens opened %d fused runs and ran %d phases: the decoder does not fuse, so this gate proves nothing", n, aloneRuns, alonePhases)
			}

			mb, err := model.Open(jlmOf(t, testmodels.Path(beside)))
			if err != nil {
				t.Fatal(err)
			}
			defer mb.Close()
			idle := testInstance(t, mb, 256, opts...)
			if _, err := idle.Forward(1); err != nil {
				t.Fatal(err)
			}
			count(8)
			runs, phases := count(n)
			t.Logf("%d tokens: alone %d fused runs, %d phases; beside an idle %s %d, %d", n, aloneRuns, alonePhases, beside, runs, phases)
			if runs != aloneRuns || phases != alonePhases {
				t.Fatalf("beside an idle %s the decoder opened %d fused runs and ran %d phases over %d tokens, against %d and %d alone", beside, runs, phases, n, aloneRuns, alonePhases)
			}
		})
	}
}
