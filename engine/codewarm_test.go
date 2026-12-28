package engine

import (
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestWarmedCodeComposesWhatThePlacementWould places one model on a card with
// every block's forms composed side by side once the first block is placed
// (nn.CodeWarmer) and once with each block composing at its own offer
// (gpu.WithoutCodeWarm). The two make the same forms and compile the same
// kernels, so what the warm placement composes ahead is what the offers ask
// for and nothing they do not; it moves forms out of the walks, and the
// prompt it runs answers alike.
//
// VIOLATION SIGNATURE: a placement that does not warm composes each form at its
// offer and fails "warmed nothing"; one that composes forms no offer asks
// for fails "composed N forms, the offers' own M"; one that compiles a
// kernel more fails "compiled".
func TestWarmedCodeComposesWhatThePlacementWould(t *testing.T) {
	type arm struct {
		stats  gpu.Stats
		logits []float32
	}
	warmed, ran := 0, 0
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "Qwen3-MOE-4x0.6B-Q4_K_M.gguf", "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"} {
		src := testmodels.Path(name)
		t.Run(filepath.Base(src), func(t *testing.T) {
			path, ok := existingModel(src)
			if !ok {
				testmodels.Missing(t, "model not present: %s (nor its container)", src)
			}
			m, err := model.Open(jlmOf(t, path))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			place := func(opts ...gpu.Option) arm {
				g := swaTierWith(t, opts...)
				defer g.Close()
				in := testInstance(t, m, 128)
				defer in.Close()
				in.SetDevice(g)
				if in.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("placed %d of %d blocks: %q", in.GPULayers(), m.Cfg.NLayer, g.Err())
				}
				lg, err := in.Prefill([]int32{1, 45, 79, 33, 21, 9})
				if err != nil {
					t.Fatal(err)
				}
				return arm{g.Stats(), append([]float32(nil), lg...)}
			}
			warm, cold := place(), place(gpu.WithoutCodeWarm())
			ran++
			if cold.stats.FormedWarm != 0 {
				t.Fatalf("the placement told not to warm composed %d forms ahead of its offers", cold.stats.FormedWarm)
			}
			if warm.stats.FormedWarm > 0 {
				warmed++
			}
			if warm.stats.ComposerRuns != cold.stats.ComposerRuns {
				t.Fatalf("composed %d forms, the offers' own %d", warm.stats.ComposerRuns, cold.stats.ComposerRuns)
			}
			if w, c := warm.stats.PartKernels-warm.stats.KernelsShared, cold.stats.PartKernels-cold.stats.KernelsShared; w != c {
				t.Fatalf("compiled %d kernels, the offers' own %d", w, c)
			}
			if len(warm.logits) == 0 || len(warm.logits) != len(cold.logits) {
				t.Fatalf("prompt logits: %d against %d", len(warm.logits), len(cold.logits))
			}
			for i := range warm.logits {
				if warm.logits[i] != cold.logits[i] {
					t.Fatalf("logit %d: %v warmed, %v not", i, warm.logits[i], cold.logits[i])
				}
			}
		})
	}
	switch {
	case ran == 0:
		nothingRan(t, "no model was placed on a card, so neither arm composed anything")
	case warmed == 0:
		t.Fatal("warmed nothing: no model's placement composed a form ahead of its offers, so the count sees no warming")
	}
}
