package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestADecodeStepReplaysNoPromptRecording: a prompt one row past the
// card's reserved width ends in a composed call of that one row (the rows
// the call's), which asks its blocks' prompt parts (rowsKind) and, the head
// at home, is recorded like a decode step of one row. The decode steps after
// the prompt run their blocks' block parts, from recordings of their own: no
// prompt part runs at a step, and every block step of every token is a
// composed block's.
//
// VIOLATION SIGNATURE. A recording keyed without the part its blocks are
// asked as serves the decode steps from a prompt's call: each token's block
// steps are replayed prompt parts (ReplayedPart of ComposedPrompt at a
// step), and the block steps counted fall short of the tokens' (synth-dots1
// under the streamed-budget gate: 60 of 144).
func TestADecodeStepReplaysNoPromptRecording(t *testing.T) {
	const width = 32
	ran := 0
	for _, file := range []string{"stories15M-q8_0.gguf", "synth-dots1.gguf"} {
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
			ids := make([]int32, width+1)
			for i := range ids {
				ids[i] = int32((i*37 + 11) % m.Vocab.Size())
			}
			toks := make([]int32, 24)
			for i := range toks {
				toks[i] = ids[i%len(ids)]
			}
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff),
						gpu.WithConfig(func(c *gpu.Config) { c.PromptRows, c.StepRows = width, 0 })}
					g, err := openGPU(t, append(opts, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, dev, err)
					}
					defer g.Close()
					s := testInstance(t, m, len(ids)+len(toks)+4, WithHeadPlacement(false))
					defer s.Close()
					s.SetDeviceFallback(false)
					if err := s.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if s.GPULayers() != m.Cfg.NLayer {
						t.Fatalf("%s took %d of %d blocks: %s", dev, s.GPULayers(), m.Cfg.NLayer, g.Err())
					}
					if _, err := s.Prefill(ids); err != nil {
						t.Fatal(err)
					}
					a := g.Stats()
					for _, tok := range toks {
						if _, err := s.Forward(tok); err != nil {
							t.Fatal(err)
						}
					}
					b := g.Stats()
					blocks := servedSince(a, b, device.ComposedBlock) - (b.CardRedone - a.CardRedone)
					prompts := servedSince(a, b, device.ComposedPrompt)
					t.Logf("%d prompt rows at a reserved width of %d, %d recording(s) made by the prompt; decoding %d replayed: %d block steps, %d prompt parts at a step, of %d",
						len(ids), a.ReservedPrompt, a.Captures, b.Replays-a.Replays, blocks, prompts, len(toks)*m.Cfg.NLayer)
					if a.ReservedPrompt != width || a.Captures == 0 || b.Replays == a.Replays {
						t.Fatalf("a reserved width of %d, %d recording(s) by the prompt and %d replayed decoding: the configuration under test was not selected",
							a.ReservedPrompt, a.Captures, b.Replays-a.Replays)
					}
					if prompts != 0 || blocks != len(toks)*m.Cfg.NLayer {
						t.Fatalf("%d prompt parts at a step and %d block steps, of %d block steps decoded", prompts, blocks, len(toks)*m.Cfg.NLayer)
					}
					ran++
				})
			}
		})
	}
	if ran == 0 {
		nothingRan(t, "no model ran on any device: the gate held nothing")
	}
}
