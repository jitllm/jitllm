package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAnUnseededBlockKeepsItsForms: a block placed after a seeded page
// space that needs the seed's room takes it (unseed), and the blocks that
// were in the space go back to their plain banks, formed over them before
// the new block takes the room. Under every budget of a descending scan
// that places every block, the run keeps every block on the card and no
// step asks a part placement did not form; the scan is held to having met
// a budget that placed every block and gave a seed back.
//
// VIOLATION SIGNATURE. A re-form that runs where the blocks' history is not
// yet on the card forms nothing (a step's own condition: no paged history),
// the new block takes the room, and the close cannot form the plain banks:
// the prompt asks parts placement did not form and the card is demoted
// (synth-minimaxm2 under the streamed-budget gate).
func TestAnUnseededBlockKeepsItsForms(t *testing.T) {
	const (
		width = 32
		steps = 40
	)
	ran := 0
	for _, file := range []string{"synth-minimaxm2.gguf", "synth-bailingmoe2.gguf"} {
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
			ids := make([]int32, 2*width+25)
			for i := range ids {
				ids[i] = int32((i*37 + 11) % m.Vocab.Size())
			}
			toks := ids[:8]
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					run := func(b uint64) (st gpu.Stats, placed, kept int, why string) {
						opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), uploadMisses(),
							gpu.WithConfig(func(c *gpu.Config) { c.PromptRows, c.StepRows = width, 0 })}
						if b > 0 {
							opts = append(opts, gpu.WithBudget(sched.Bytes(b)))
						}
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
						placed = s.GPULayers()
						if placed == m.Cfg.NLayer {
							if _, err := s.Prefill(ids); err != nil {
								t.Fatal(err)
							}
							for _, tok := range toks {
								if _, err := s.Forward(tok); err != nil {
									t.Fatal(err)
								}
							}
						}
						return g.Stats(), placed, s.GPULayers(), g.Err()
					}
					whole, placed, _, _ := run(0)
					if placed != m.Cfg.NLayer {
						t.Fatalf("%s holds %d of %d blocks under no budget", dev, placed, m.Cfg.NLayer)
					}
					met := 0
					for i := 1; i <= steps; i++ {
						b := whole.BudgetUsed * uint64(100-i) / 100
						st, placed, kept, why := run(b)
						if placed != m.Cfg.NLayer {
							continue
						}
						if st.Unseeds > 0 {
							met++
						}
						if kept != m.Cfg.NLayer || st.UnformedAtStep > 0 {
							t.Fatalf("under %d bytes (%d seed(s) given back): %d of %d blocks on the card at the end, %d part(s) asked unformed at a step: %s",
								b, st.Unseeds, kept, m.Cfg.NLayer, st.UnformedAtStep, why)
						}
					}
					t.Logf("%d of %d budgets placed every block and gave a seed back, from %d bytes", met, steps, whole.BudgetUsed)
					if met == 0 {
						t.Fatalf("no budget under %d bytes placed every block and gave a seed back: the configuration under test was not selected", whole.BudgetUsed)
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
