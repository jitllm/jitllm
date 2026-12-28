package engine

import (
	"fmt"
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAStepThatDoesNotFitLeavesThePromptItsRows: a card stating the
// server's ragged step (Config.StepRows) under a budget that holds a
// 32-row prompt and every block but not a 32-row step's per-row logits
// keeps the prompt width a card stating no step keeps there, rather than a
// row a call. The head stays on the CPU, so the room at the first block is
// the budget, which is what the stepless 32-row card takes. At a prompt of
// 32 rows and at the default, the card stating the step reserves the
// stepless card's width, places the same blocks, answers the prompt and
// its decodes as the stepless card does, and runs a step of two sessions;
// untight, it reserves the widest prompt and step.
//
// VIOLATION SIGNATURE. Reserve a prompt only beside the step's logits
// (Config.PromptBesideStepLogits, main's single pass) and the card reserves
// no prompt width at all.
func TestAStepThatDoesNotFitLeavesThePromptItsRows(t *testing.T) {
	const grain = 32
	for _, file := range []string{"synth-kimilinear@q8", "synth-nemotronhmoe-q8.gguf"} {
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
			ids = ids[:min(len(ids), 3*grain+5)]
			toks, _ := trainedToks(t, m, ids, 4)
			lead := ids[:grain/2]
			logits := uint64(grain * m.Cfg.NVocab * 4)
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					store := tune.New(tune.NewMemory())
					type card struct {
						g    *gpu.GPU
						s, o *Instance
					}
					open := func(rows int, budget uint64, step int, violate bool) card {
						t.Helper()
						opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithTuneStore(store), uploadMisses(),
							gpu.WithConfig(func(c *gpu.Config) {
								c.PromptRows, c.StepRows, c.Sessions, c.PromptBesideStepLogits = rows, step, 2, violate
							})}
						if budget > 0 {
							opts = append(opts, gpu.WithBudget(sched.Bytes(budget)))
						}
						g, err := openGPU(t, opts...)
						if err != nil || g == nil {
							noDevice(t, dev, err)
						}
						c := card{g: g,
							s: testInstance(t, m, len(ids)+len(toks)+4, WithHeadPlacement(false)),
							o: testInstance(t, m, len(lead)+len(toks)+4, WithHeadPlacement(false))}
						for _, in := range []*Instance{c.s, c.o} {
							in.SetDeviceFallback(false)
							if err := in.SetDevice(g); err != nil {
								t.Fatalf("%d step rows under %d bytes: %v (%s)", step, budget, err, g.Err())
							}
						}
						return c
					}
					shut := func(c card) {
						c.o.Close()
						c.s.Close()
						c.g.Close()
					}
					answer := func(c card) [][]float32 {
						t.Helper()
						lg, err := c.s.Prefill(ids)
						if err != nil {
							t.Fatal(err)
						}
						out := [][]float32{append([]float32(nil), lg...)}
						for _, tok := range toks {
							if lg, err = c.s.Forward(tok); err != nil {
								t.Fatal(err)
							}
							out = append(out, append([]float32(nil), lg...))
						}
						return out
					}

					c := open(grain, 0, 0, false)
					st := c.g.Stats()
					budget := st.BudgetUsed + st.Slack
					shut(c)
					if st.ReservedPrompt != grain {
						t.Fatalf("the stepless card reserved a prompt of %d rows, not the %d asked", st.ReservedPrompt, grain)
					}
					if logits <= budget {
						t.Fatalf("%d rows of logits are %d bytes, inside the budget of %d: the gate does not discriminate", grain, logits, budget)
					}

					for _, rows := range []int{grain, 0} {
						t.Run(fmt.Sprintf("prompt%d", rows), func(t *testing.T) {
							c := open(rows, budget, 0, false)
							want := c.g.Stats()
							wantBlocks := c.s.GPULayers()
							ref := answer(c)
							shut(c)

							c = open(rows, budget, MaxStepRows, true)
							if got := c.g.Stats().ReservedPrompt; got != 0 {
								t.Errorf("held to the step's logits, the card reserved a prompt of %d rows: the violation does not reach the window", got)
							}
							shut(c)

							c = open(rows, budget, MaxStepRows, false)
							defer shut(c)
							st := c.g.Stats()
							if st.ReservedPrompt == 0 || st.ReservedPrompt != want.ReservedPrompt {
								t.Fatalf("the card stating the step reserved a prompt of %d rows, the stepless card %d", st.ReservedPrompt, want.ReservedPrompt)
							}
							if got := c.s.GPULayers(); got != wantBlocks {
								t.Fatalf("the card stating the step placed %d blocks, the stepless card %d", got, wantBlocks)
							}
							got := answer(c)
							for i := range ref {
								if e, _ := nmseOf(got[i], ref[i]); !(e == 0) {
									t.Fatalf("token %d: NMSE %.3e from the stepless card's", i, e)
								}
							}
							lg, err := c.o.Prefill(lead)
							if err != nil {
								t.Fatal(err)
							}
							runs := []Run{{Instance: c.o, Tokens: []int32{Greedy(lg)}, Logits: true}, {Instance: c.s, Tokens: toks[:1], Logits: true}}
							if _, err := StepRuns(runs); err != nil {
								t.Fatalf("a step of two sessions: %v (%s)", err, c.g.Err())
							}
							t.Logf("%s prompt %d: the card stating the step reserves %d rows and %d of step, %d blocks, as the stepless card does",
								dev, rows, st.ReservedPrompt, st.ReservedStep, wantBlocks)
						})
					}

					c = open(0, 0, MaxStepRows, false)
					st = c.g.Stats()
					shut(c)
					if st.ReservedPrompt != MaxStepRows || st.ReservedStep != MaxStepRows {
						t.Fatalf("untight, the card reserved a prompt of %d rows and a step of %d, not %d and %d",
							st.ReservedPrompt, st.ReservedStep, MaxStepRows, MaxStepRows)
					}
				})
			}
		})
	}
}
