//go:build jitllmfault

package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAShrunkSpaceKeepsItsBlocksFormed: two sessions on one card whose
// budget is what a 32-row prompt and every block take, the mixtures'
// routed banks streamed through the card's page space. One session's
// prompt and decodes, the other's prompt, then a step of both: the step's
// history grows past the room, and the page space gives back what it can.
// Where not even a call's selection and a slot fits with it given back,
// the space stays and its blocks keep the forms made over it, so every
// step runs and none is asked a form placement did not make.
//
// VIOLATION SIGNATURE. Shrink the space there anyway ("shrinkplain"): its
// blocks go to their plain banks, and the step is refused ("not formed at
// placement ... held 2").
func TestAShrunkSpaceKeepsItsBlocksFormed(t *testing.T) {
	const grain, reps = 32, 2
	caught := 0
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
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					store := tune.New(tune.NewMemory())
					open := func(rows int, budget uint64, faults *gpu.Faults) (*gpu.GPU, *Instance, *Instance) {
						t.Helper()
						opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithTuneStore(store), uploadMisses(),
							gpu.WithConfig(func(c *gpu.Config) { c.PromptRows, c.StepRows, c.Sessions = rows, 0, 2 })}
						if budget > 0 {
							opts = append(opts, gpu.WithBudget(sched.Bytes(budget)))
						}
						if faults != nil {
							opts = append(opts, gpu.WithFaults(faults))
						}
						g, err := openGPU(t, opts...)
						if err != nil || g == nil {
							noDevice(t, dev, err)
						}
						s := testInstance(t, m, len(ids)+len(toks)+4, WithHeadPlacement(false))
						o := testInstance(t, m, len(lead)+len(toks)+4, WithHeadPlacement(false))
						for _, in := range []*Instance{s, o} {
							in.SetDeviceFallback(false)
							if err := in.SetDevice(g); err != nil {
								t.Fatalf("under %d bytes: %v (%s)", budget, err, g.Err())
							}
						}
						return g, s, o
					}
					// step runs s's prompt and decodes, o's prompt, and a step
					// of both, and returns the card's stats and the step's error.
					step := func(rows int, budget uint64, faults *gpu.Faults) (gpu.Stats, error) {
						t.Helper()
						g, s, o := open(rows, budget, faults)
						defer g.Close()
						defer s.Close()
						defer o.Close()
						if _, err := s.Prefill(ids); err != nil {
							t.Fatal(err)
						}
						for _, tok := range toks {
							if _, err := s.Forward(tok); err != nil {
								t.Fatal(err)
							}
						}
						lg, err := o.Prefill(lead)
						if err != nil {
							t.Fatal(err)
						}
						_, err = StepRuns([]Run{{Instance: o, Tokens: []int32{Greedy(lg)}, Logits: true}, {Instance: s, Tokens: toks[:1], Logits: true}})
						return g.Stats(), err
					}
					g, s, o := open(grain, 0, nil)
					st := g.Stats()
					budget := st.BudgetUsed + st.Slack
					o.Close()
					s.Close()
					g.Close()
					for _, rows := range []int{grain, 0} {
						for rep := range reps {
							st, err := step(rows, budget, nil)
							if st.StreamBlocks == 0 {
								t.Fatalf("rows %d: no block streamed under %d bytes: the card is not tight", rows, budget)
							}
							if err != nil || st.UnformedAtStep != 0 {
								t.Fatalf("rows %d rep %d: the step: %v, %d forms asked at a step", rows, rep, err, st.UnformedAtStep)
							}
							var faults gpu.Faults
							faults.SetRoomFault("shrinkplain")
							fst, ferr := step(rows, budget, &faults)
							if ferr != nil {
								caught++
							}
							t.Logf("rows %d rep %d: %d streamed, %d shrinks, %d kept, %d forms asked at a step; under shrinkplain %d shrinks, %d dropped, step %v",
								rows, rep, st.StreamBlocks, st.SpaceShrinks, st.SpacesKept, st.UnformedAtStep, fst.SpaceShrinks, fst.CachesDropped, ferr)
						}
					}
				})
			}
		})
	}
	if caught == 0 {
		t.Fatalf("under shrinkplain every step ran: no card shrank its space past a call's selection")
	}
}
