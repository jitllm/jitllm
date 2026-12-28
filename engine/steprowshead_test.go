package engine

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestStepRowsStatesTheRaggedHead holds the tier to the width of ragged step
// its caller states (gpu.Config.StepRows): at 0 no per-row logits are held,
// at the server's width they are, and the decode a card serves answers the
// same either way. The composed sample over rows is formed at either width: a
// prompt's chunk that wants every row's logits takes it, and nothing is formed
// at a step. At 0 it is formed at one row count only, that chunk's. Each arm
// is held to the counter that says what it selected -- the bytes of per-row
// logits the card holds and the sample forms it names -- not to a call having
// succeeded, and the 0 arm is the violation of the other's: a tier that
// formed the step's head at 0 fails the first check, a tier that did not at
// the server's width fails the second.
func TestStepRowsStatesTheRaggedHead(t *testing.T) {
	for _, file := range []string{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "synth-deepseek-lite"} {
		t.Run(file, func(t *testing.T) {
			path := testmodels.Path(file)
			if _, err := os.Stat(fixtureSource(path)); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
			}
			m, err := model.Open(jlmOf(t, path))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			text, err := os.ReadFile("testdata/prompt-28k.txt")
			if err != nil {
				t.Fatal(err)
			}
			ids := m.Vocab.Encode(string(text), true)
			ids = ids[:min(len(ids), 128)]
			toks, _ := trainedToks(t, m, ids, 8)
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					run := func(t *testing.T, stepRows int) ([][]float32, gpu.Stats, gpu.VRAM) {
						g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), uploadMisses(),
							gpu.WithConfig(func(c *gpu.Config) { c.StepRows = stepRows }))
						if err != nil || g == nil {
							noDevice(t, dev, err)
						}
						defer g.Close()
						s := testInstance(t, m, len(ids)+len(toks)+4)
						defer s.Close()
						s.SetDeviceFallback(false)
						if err := s.SetDevice(g); err != nil {
							t.Fatal(err)
						}
						if s.GPULayers() != m.Cfg.NLayer {
							t.Fatalf("%d of %d blocks on the card at %d step rows: %s", s.GPULayers(), m.Cfg.NLayer, stepRows, g.Err())
						}
						l, err := s.Prefill(ids)
						if err != nil {
							t.Fatal(err)
						}
						out := [][]float32{slices.Clone(l)}
						for _, tok := range toks {
							if l, err = s.Forward(tok); err != nil {
								t.Fatal(err)
							}
							out = append(out, slices.Clone(l))
						}
						return out, g.Stats(), g.VRAM()[0]
					}
					// ragged is the sample forms over more rows than one.
					ragged := func(v gpu.VRAM) (names []string) {
						for _, f := range v.Forms {
							if strings.Contains(f.Name, "sample") && !strings.Contains(f.Name, "rows 1 ") {
								names = append(names, f.Name)
							}
						}
						return names
					}
					none, sNone, vNone := run(t, 0)
					some, sSome, vSome := run(t, device.MaxPrefillChunk)
					if sNone.RowLogitsBytes != 0 || len(ragged(vNone)) > 1 {
						t.Errorf("0 step rows: %d bytes of per-row logits and the sample forms %v: the ragged head was formed for a step nobody stated",
							sNone.RowLogitsBytes, ragged(vNone))
					}
					if sSome.RowLogitsBytes == 0 || len(ragged(vSome)) == 0 {
						t.Errorf("%d step rows: %d bytes of per-row logits and the sample forms %v: the ragged head was not formed for the step stated",
							device.MaxPrefillChunk, sSome.RowLogitsBytes, vSome.Forms)
					}
					for _, st := range []gpu.Stats{sNone, sSome} {
						if st.GraphsOff != 0 {
							t.Errorf("a tier gave up its graphs: %d device(s), %q", st.GraphsOff, st.GraphsOffWhy)
						}
					}
					for i := range none {
						if !slices.Equal(none[i], some[i]) {
							t.Fatalf("step %d: the logits differ between 0 and %d step rows", i, device.MaxPrefillChunk)
						}
					}
					t.Logf("per-row logits %d bytes at 0 rows, %d at %d; formed parts %d against %d bytes",
						sNone.RowLogitsBytes, sSome.RowLogitsBytes, device.MaxPrefillChunk, sNone.ComposedBytes, sSome.ComposedBytes)
					if sNone.ComposedBytes >= sSome.ComposedBytes {
						t.Errorf("the formed parts hold %d bytes at 0 step rows and %d at %d: stating none freed nothing",
							sNone.ComposedBytes, sSome.ComposedBytes, device.MaxPrefillChunk)
					}
				})
			}
		})
	}
}
