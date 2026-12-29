package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// bandCallsNMSE is the bar: the prompt reads 2.5e-5 from its forward on a
// V100's CUDA, bit-identical run after run, and 5e-3 to 2.7e-2 where a
// kernel's workgroups race over one buffer.
const bandCallsNMSE = 1e-3

// TestARecurrentPromptInBandCallsMatchesItsForward: mamba-130m's prompt of
// 256 tokens goes to a card in calls of 64 rows, which its narrow
// projections run in the vector band, where a projection's workgroups make
// the rows of their producers they read (composer.Prologue, rowSlice).
// The prompt's last logits and the 16 decodes after it are held to the
// same card's token-at-a-time forward. The head's sum over its 768 inputs
// is cut into planes, and their combine cut again (Split).
//
// VIOLATION SIGNATURE. Name Split's planes for the output alone and drop
// the form's binding check (partForm.bindsApart): the combine's own split
// reads and writes the planes through two parameters, its workgroups race,
// and the prompt's last logits read 5e-3 to 2.7e-2 from the forward on a
// V100's CUDA in about one run in five. Run it 40 times: one run proves
// nothing. With the check kept, the form is refused and the card declines
// the head.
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
			st := g.Stats()
			np, dp := st.ServedPart(nn.ComposedPrompt)
			if per := m.Cfg.NLayer; np != 4*per || dp != 0 {
				t.Fatalf("the composer served %d block steps of the prompt and declined %d, where four calls of %d blocks ran", np, dp, per)
			}
			if hs, hd := st.ServedPart(nn.ComposedHead); hs == 0 || hd != 0 {
				t.Fatalf("the composer served the head %d times and declined it %d (%s)", hs, hd, declinesOf(st))
			}
		})
	}
}
