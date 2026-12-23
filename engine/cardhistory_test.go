package engine

import (
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestCardHistoryIsBinary16 holds an instance a card serves to the width the
// user decided for a card's history -- binary16 K and V -- whatever width the
// host CPU beside it narrows to by default. Each arm is held to the counter
// that says what it selected: the instance's own format and the card's pool
// (VRAM.KVTyped), and the pool's bytes against the forced-f32 arm's, which
// is the violation of the first -- a card whose history stayed f32 fails the
// pool check, and a history forced to f32 must still read as one. The answers
// differ by the binary16 band and no more.
func TestCardHistoryIsBinary16(t *testing.T) {
	for _, file := range []string{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "synth-deepseek-lite", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"} {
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
			ids = ids[:min(len(ids), 256)]
			toks, _ := trainedToks(t, m, ids, 16)
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					run := func(t *testing.T, force ...Option) ([][]float32, gpu.VRAM, nn.KVFmt) {
						g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), uploadMisses())
						if err != nil || g == nil {
							noDevice(t, dev, err)
						}
						defer g.Close()
						open := func() (nn.LayerDevice, error) { return g, nil }
						s := testInstance(t, m, len(ids)+len(toks)+4, append([]Option{WithAttach(open, -1)}, force...)...)
						defer s.Close()
						s.SetDeviceFallback(false)
						if s.GPULayers() != m.Cfg.NLayer {
							t.Fatalf("%d of %d blocks on the card: %s", s.GPULayers(), m.Cfg.NLayer, g.Err())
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
						return out, g.VRAM()[0], s.kvFmt
					}
					got, v, fmtGot := run(t)
					want, vf, fmtF32 := run(t, WithKVType(model.KVF32))
					if fmtF32 != nn.KVF32 || vf.KVTyped {
						t.Fatalf("a history forced to f32 reads %v and a narrowed pool %v: the forcing did not reach the card", fmtF32, vf.KVTyped)
					}
					if v.KVLayers == 0 {
						t.Fatalf("the card holds no history pool: the gate proved nothing")
					}
					if fmtGot != nn.KVF16 || !v.KVTyped {
						t.Errorf("a card's history is %v and its pool narrowed %v by default, want binary16 whatever the host CPU narrows to", fmtGot, v.KVTyped)
					}
					if v.KVPageBytes*2 > vf.KVPageBytes+vf.KVPageBytes/16 {
						t.Errorf("a binary16 page is %d bytes against f32's %d: the history is not half", v.KVPageBytes, vf.KVPageBytes)
					}
					worst, agree := 0.0, 0
					for i := range want {
						n, _ := nmseOf(got[i], want[i])
						worst = max(worst, n)
						if Greedy(got[i]) == Greedy(want[i]) {
							agree++
						}
					}
					t.Logf("binary16 history against f32 on the card: worst NMSE %.2e, the same greedy token at %d of %d steps, a page %d against %d bytes",
						worst, agree, len(want), v.KVPageBytes, vf.KVPageBytes)
					if !(worst < 1e-2) {
						t.Errorf("the binary16 history moves the logits by an NMSE of %.2e, past the band", worst)
					}
				})
			}
		})
	}
}
