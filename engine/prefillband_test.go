package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// bandCallsNMSE is the bar: the prompt reads 2.5e-5 from its forward on a
// V100's CUDA and 5.5e-6 on its Vulkan with every slice proved, and 2.3e-3
// to 2.2e-2 with a slice reading another tile's rows, which hold whatever
// the workgroup's memory last held.
const bandCallsNMSE = 1e-3

// TestARecurrentPromptInBandCallsMatchesItsForward: mamba-130m's prompt of
// 256 tokens goes to a card in calls of 64 rows, which its narrow
// projections run in the vector band, where a projection's workgroups make
// the rows of their producers they read (composer.Prologue, rowSlice).
// The prompt's last logits and the 16 decodes after it are held to the
// same card's token-at-a-time forward.
//
// VIOLATION SIGNATURE. Let the slice check sample 64 points (slicedRows, as
// it was): it passes a producer whose consumer reads a row of another tile,
// and the prompt's last logits read 2.3e-3 to 2.2e-2 from the forward on a
// V100's CUDA, past bandCallsNMSE.
func TestARecurrentPromptInBandCallsMatchesItsForward(t *testing.T) {
	path := testmodels.Path("mamba/mamba-130m-hf.Q8_0.gguf")
	if _, ok := existingModel(path); !ok {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
	}
	m, err := model.Open(jlmOf(t, path))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff),
				gpu.WithConfig(func(c *gpu.Config) { c.PromptRows = 64 })}, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, dev, err)
			}
			defer g.Close()
			nmse := prefillVsForwardModel(t, m, false, 256, func(s *Instance) {
				s.SetDeviceFallback(false)
				if err := s.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if s.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("%s took %d of %d blocks: %s", dev, s.GPULayers(), m.Cfg.NLayer, g.Err())
				}
			})
			if !(nmse <= bandCallsNMSE) {
				t.Errorf("the prompt in 64-row calls reads %.3e from its forward, past %.0e", nmse, bandCallsNMSE)
			}
			np, dp := g.Stats().ServedPart(nn.ComposedPrompt)
			if per := m.Cfg.NLayer; np != 4*per || dp != 0 {
				t.Fatalf("the composer served %d block steps of the prompt and declined %d, where four calls of %d blocks ran", np, dp, per)
			}
		})
	}
}
