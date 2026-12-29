//go:build amd64 || arm64

package engine

import (
	"math"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAPromptJoinsItsPhases runs a prompt's rows through forms of several
// rows whose consecutive kernels sharing no buffer one of them writes run
// in one pool phase, each kernel's calls those the call's rows reach
// (cpudev's joinPhases, at every width): the prompt must run phases of
// several kernels on the CPU, and its logits be a forward loop's over its
// tokens, the float forms' folding order apart (floatFormsNMSE).
//
// VIOLATION SIGNATURE. Kernels joined although one reads what another
// writes: "the prompt's logits are 7.572e-02 from the forward loop's" on
// Qwen3-0.6B; a prompt that runs its kernels one at a time: "0 phases of
// several kernels ran in a prompt of 40 tokens".
func TestAPromptJoinsItsPhases(t *testing.T) {
	for _, file := range []string{"Qwen3-0.6B-Q8_0.gguf", cpuMixtureRowsModels()[0]} {
		t.Run(file, func(t *testing.T) {
			m, err := model.Open(jlmOf(t, testmodels.Resolve(file)))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			prompt := m.Vocab.Encode(strings.Repeat("The river rose every spring until the bridges were islands. ", 6), true)
			if len(prompt) < 40 {
				t.Fatalf("%d prompt tokens, 40 wanted", len(prompt))
			}
			prompt = prompt[:40]
			s := testInstance(t, m, 128, withCPUFloat())
			before := execOf(s).Joined()
			got, err := s.Prefill(prompt)
			if err != nil {
				t.Fatal(err)
			}
			if n := execOf(s).Joined() - before; n == 0 {
				t.Fatalf("0 phases of several kernels ran in a prompt of %d tokens", len(prompt))
			} else {
				t.Logf("%d phases of several kernels in a prompt of %d tokens", n, len(prompt))
			}
			ref := testInstance(t, m, 128, withCPUFloat())
			var want []float32
			for _, id := range prompt {
				if want, err = ref.Forward(id); err != nil {
					t.Fatal(err)
				}
			}
			e := logitNMSE(want, got)
			if math.IsNaN(e) || e > floatFormsNMSE {
				t.Fatalf("the prompt's logits are %.3e from the forward loop's (bound %.0e)", e, floatFormsNMSE)
			}
			t.Logf("the prompt's logits are %.3e from the forward loop's", e)
		})
	}
}
