package engine

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// liveSplitBound is the NMSE a card's decode stands within from the CPU's
// float reference at any history of the gate's models: the card's f32
// reduction order (main stood at 3.4e-7 at most, composed at 262144).
const liveSplitBound = 1e-6

// TestDecodeSplitsFollowTheHistory holds a decode step on a card, every
// block on it and composed at the model's context, to the CPU's float
// reference (withCPUFloat) at histories from one position: each of the
// first 160 steps after a one-token prompt, where the step's partitions
// change every few positions, and one step after prompts past a
// workgroup's chunk, two, four and eight, and the context's last where it
// is short enough to prefill on the CPU. Qwen3.5-0.8B at binary16, a hybrid
// composed at 262144 positions, and a synthetic model whose windowed layers
// read their window alone. Each step stands within three times the NMSE the
// card stands at composed for the history alone, as a run composes, and
// that within liveSplitBound: the step takes its partitions by its history
// (composer.Partitions), and one that read fewer than its history's keys,
// or past them, would leave the band.
func TestDecodeSplitsFollowTheHistory(t *testing.T) {
	for _, name := range []string{"Qwen3.5-0.8B-f16.gguf", "synth-cohere2.gguf"} {
		t.Run(name, func(t *testing.T) {
			m, err := model.Open(jlmOf(t, testmodels.Path(name)))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			bound := m.Cfg.NCtx
			lens := []int{897, 1793, bound - 1}
			if bound > 8192 {
				lens = []int{897, 1793, 4097, 8193}
			}
			io := []Option{WithKVF16(false)}
			for _, dev := range testdevices.Specs("cuda:0", "vulkan:0") {
				t.Run(dev, func(t *testing.T) {
					check := func(what string, prompt []int32, ntok int) {
						want, ids := crossWant(t, m, append(io, withCPUFloat()), prompt, ntok, bound)
						got := crossBand(t, m, io, dev, prompt, ids, want, bound)
						ref := crossBand(t, m, io, dev, prompt, ids, want, len(prompt)+ntok+1)
						worst, at := 0.0, 0
						for i, e := range got {
							if band := max(3*ref[i], 1e-8); !(e <= band) || !(ref[i] <= liveSplitBound) {
								t.Errorf("%s: at a history of %d positions the card stands NMSE %.3e from the CPU composed at %d positions, %.3e composed for the history (bounds %.3e and %.0e)",
									what, len(prompt)+i, e, bound, ref[i], band, liveSplitBound)
							}
							if e > worst {
								worst, at = e, len(prompt)+i
							}
						}
						t.Logf("%s: %d steps, the worst NMSE %.3e at %d positions", what, len(got), worst, at)
					}
					check("one token and 160 more", crossPrompt(m, 1, 0), 160)
					for _, n := range lens {
						check(fmt.Sprintf("a prompt of %d", n), crossPrompt(m, n, 1), 1)
					}
				})
			}
		})
	}
}
