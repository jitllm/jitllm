package model

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// everyPictureFamily is every family whose picture blocks a fixture pair runs.
// A family added to the library is added here, or its statement is one nothing
// has ever run (RULE 11d).
//
// gemma3nv is not here: its tower states no block of this shape at all, and its
// blocks are built from its chain (Tower.Chain), which this comparison has
// nothing to compare against. Stating a chain's blocks is its own work.
var everyPictureFamily = []string{
	"synth-gemma4v", "synth-glm4v", "synth-glm4vmoe",
	"synth-hunyuanvl", "synth-janus", "synth-kimivl", "synth-lfm2vl",
	"synth-llama4v", "synth-minicpmv", "synth-paddleocrvl", "synth-phi4v",
	"synth-pixtral", "synth-qwen25vl", "synth-qwen2vl", "synth-qwen35vl",
	"synth-qwen3vl", "synth-qwen3vlmoe", "synth-smolvlm2",
}

// TestEveryFamilysPictureBlockIsTheBuiltOne holds that EVERY family's stated
// picture blocks are the blocks the engine built in Go -- the same ops in the
// same order, over values of the same widths, binding the same weights,
// reading the same histories and with the same attributes.
//
// One family proving it says nothing about the other eighteen: each states its
// own norm, its own rotary, whether its mixture is gated, whether v takes a
// norm, and whether its blocks attend within a window. This is what has to
// hold before the Go builder can go.
func TestEveryFamilysPictureBlockIsTheBuiltOne(t *testing.T) {
	ran := 0
	for _, name := range everyPictureFamily {
		t.Run(name, func(t *testing.T) {
			text := testmodels.Path(name + ".gguf")
			tower := testmodels.Path("mmproj-" + name + ".gguf")
			for _, p := range []string{text, tower} {
				if _, err := os.Stat(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
			}
			var opts []convert.Option
			// A GGUF that does not state what the converter reads converts
			// with its publisher's config, exactly as the suite's own
			// conversions do; without it the conversion is refused and the
			// family is never compared.
			if c, ok := pictureConfigs()[name]; ok {
				cfg := testmodels.Path(c)
				if _, err := os.Stat(cfg); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
				opts = append(opts, convert.WithModelConfig(cfg))
			}
			dst := filepath.Join(t.TempDir(), name+".jlm")
			if _, err := convert.FromGGUFs(text, tower, dst, jlm.Fingerprint{Host: "test"}, opts...); err != nil {
				t.Fatalf("converting %s: %v", name, err)
			}
			m, err := Open(dst)
			if err != nil {
				t.Fatalf("opening what it wrote: %v", err)
			}
			defer m.Close()

			gs := m.runGraphs(jlm.ReadsPixels)
			if gs == nil {
				t.Fatal("VIOLATION: the container states no graphs for its picture blocks")
			}
			v := m.Container.Vision()
			if v == nil || v.Tower == nil {
				t.Fatal("VIOLATION: the container states no picture side")
			}
			if v.NLayer == 0 {
				t.Fatal("VIOLATION: the picture side holds no blocks, so this gate proved nothing")
			}
			for i := range int(v.NLayer) {
				at := m.segBase + i
				stated, err := m.statedRunBlock(gs, i, at)
				if err != nil {
					t.Fatalf("the stated picture block %d: %v", i, err)
				}
				built, err := towerBlock(at, i, v.Tower, v, m.TowerFacts(int32(i)))
				if err != nil {
					t.Fatalf("the built picture block %d: %v", i, err)
				}
				samePictureBlock(t, i, stated, built)
			}
			ran++
			t.Logf("%s: %d picture blocks, each the block the engine built", name, v.NLayer)
		})
	}
	if ran == 0 {
		t.Skip("no family's fixtures are on this box")
	}
	t.Logf("%d of %d families ran", ran, len(everyPictureFamily))
}

// pictureConfigs are the publisher's config.json files, by fixture name, that
// a GGUF naming what it does not carry converts with.
func pictureConfigs() map[string]string {
	return map[string]string{
		"synth-minicpmv": "vlmb/fixtures/synth-minicpmv/config.json",
	}
}
