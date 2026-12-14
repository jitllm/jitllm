package engine

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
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
// or past them, would leave the band. Both launch the same workgroups of
// those splits (gpu.Stats.SplitGroups), and some: a tier that launched the
// form's partitions launches more at the larger bound.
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
						got, launched := liveBand(t, m, io, dev, prompt, ids, want, bound)
						ref, refLaunched := liveBand(t, m, io, dev, prompt, ids, want, len(prompt)+ntok+1)
						if launched == 0 || launched != refLaunched {
							t.Errorf("%s: composed at %d positions the card launched %d workgroups of history-sized splits, %d composed for the history",
								what, bound, launched, refLaunched)
						}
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
						t.Logf("%s: %d steps, the worst NMSE %.3e at %d positions, %d split workgroups launched", what, len(got), worst, at, launched)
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

// liveBand is crossBand with the workgroups the card launched of splits whose
// partitions follow the call's history (gpu.Stats.SplitGroups).
func liveBand(t *testing.T, m *model.Model, io []Option, dev string, prompt, ids []int32, want [][]float32, maxSeq int) ([]float64, int) {
	t.Helper()
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	one := testInstance(t, m, maxSeq, io...)
	defer one.Close()
	if err := one.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if one.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%s took %d of %d blocks: %s", dev, one.GPULayers(), m.Cfg.NLayer, g.Err())
	}
	before := g.Stats().SplitGroups
	return crossRunSteps(t, one, prompt, ids, want, false, nil), g.Stats().SplitGroups - before
}
