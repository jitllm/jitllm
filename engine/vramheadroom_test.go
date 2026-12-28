package engine

import (
	"os"
	"slices"
	"strconv"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// headroomModels are the containers the headroom gate places: two small
// mixtures, and the one JITLLM_HEADROOM_MODEL names (a container file name in
// JITLLM_MODELS), whose prompt is read at the length JITLLM_HEADROOM_CTX says
// (4096 where unset): the growth the budget's headroom owes the card follows
// the kernels a run compiled, which follow the model and the context.
func headroomModels() (files []string, ctx int) {
	ctx = 256
	files = []string{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "synth-deepseek-lite"}
	if f := os.Getenv("JITLLM_HEADROOM_MODEL"); f != "" {
		files, ctx = []string{f}, 4096
		if n, err := strconv.Atoi(os.Getenv("JITLLM_HEADROOM_CTX")); err == nil && n > 0 {
			ctx = n
		}
	}
	return files, ctx
}

// TestHeadroomCoversTheCardsGrowth places a model on the card at several
// headrooms and decodes it, holding each to the budget it asked for (the
// option reached the budget: its limit is free memory at open less the
// headroom), to every block landing on the card, to the card's growth beyond
// the ledger fitting inside the headroom (gpu.VRAM.Over) after one instance
// and again after a second, of another context, shares the tier -- two
// instances compile two sets of forms against one driver -- and to the same
// answer logit for logit: the headroom is a memory decision, never an
// arithmetic one. A one-byte headroom is the violation: Over must refuse it,
// or what this holds is a check that cannot fail.
func TestHeadroomCoversTheCardsGrowth(t *testing.T) {
	files, ctx := headroomModels()
	exact := os.Getenv("JITLLM_HEADROOM_MODEL") == ""
	for _, file := range files {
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
			if n := int(m.Cfg.NCtx); n > 0 {
				ctx = min(ctx, n-64)
			}
			ids = ids[:min(len(ids), ctx)]
			toks, _ := trainedToks(t, m, ids, 16)
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					type result struct {
						logits   [][]float32
						one, two gpu.VRAM
						budget   gpu.Budget
					}
					run := func(t *testing.T, headroom uint64) result {
						g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff),
							gpu.WithHeadroom(headroom), uploadMisses()}, testTierOpts(t)...)...)
						if err != nil || g == nil {
							noDevice(t, dev, err)
						}
						closers := []func(){g.Close}
						defer func() {
							for i := len(closers) - 1; i >= 0; i-- {
								closers[i]()
							}
						}()
						decode := func(maxSeq int, prompt []int32) [][]float32 {
							s := testInstance(t, m, maxSeq)
							closers = append(closers, func() { s.Close() })
							s.SetDeviceFallback(false)
							if err := s.SetDevice(g); err != nil {
								t.Fatal(err)
							}
							if s.GPULayers() != m.Cfg.NLayer {
								t.Fatalf("%d of %d blocks on the card at a headroom of %d: %s", s.GPULayers(), m.Cfg.NLayer, headroom, g.Err())
							}
							l, err := s.Prefill(prompt)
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
							if s.DeviceDemotions() != 0 {
								t.Fatalf("the device failed %d time(s) at a headroom of %d: %s", s.DeviceDemotions(), headroom, g.Err())
							}
							return out
						}
						var r result
						r.logits = decode(len(ids)+len(toks)+4, ids)
						r.one, r.budget = g.VRAM()[0], g.Budgets()[0]
						// A second instance of another context and another chunk,
						// the first still holding its forms.
						decode(2*(len(ids)+len(toks))+4, ids[:len(ids)/3])
						r.two = g.VRAM()[0]
						return r
					}
					want := run(t, 256<<20)
					// The control: the same run again, whose own difference from
					// the first is the band the arms are held to where the
					// answer is not exact.
					band := 1e-6
					if !exact {
						again := run(t, 256<<20)
						for i := range want.logits {
							n, _ := nmseOf(again.logits[i], want.logits[i])
							band = max(band, 4*n)
						}
						t.Logf("the same run twice differs by up to %.2e; the arms are held to four times that", band/4)
					}
					arms := []uint64{64 << 20, 128 << 20, 256 << 20}
					if !exact {
						// A real model's compiled kernels outgrow 64 MiB: the gate
						// states the headroom a run of it must be given.
						arms = arms[1:]
					}
					// grew records that this card took anything beyond the
					// ledger at all: the one-byte violation below can only
					// catch a card that grows, and whether this one does is
					// the driver's property, not the gate's to assume.
					grew := false
					for _, headroom := range arms {
						got := run(t, headroom)
						grew = grew || got.one.Grown > 0 || got.two.Grown > 0
						// The option reached the budget, within the free memory
						// moving between the budget's read and the tier's.
						const slop = 16 << 20
						if v := got.one; v.FreeAtOpen == 0 || v.Headroom+slop < headroom || v.Headroom > headroom+slop {
							t.Errorf("headroom %d: the budget left %d beside %d free at open: the option did not set the budget", headroom, v.Headroom, v.FreeAtOpen)
						}
						for name, v := range map[string]gpu.VRAM{"one instance": got.one, "two instances": got.two} {
							if err := v.Over(); err != nil {
								t.Errorf("headroom %d, %s: %v", headroom, name, err)
							}
							if v.Used > v.Limit {
								t.Errorf("headroom %d, %s: the tier charged %d bytes against a %d-byte budget", headroom, name, v.Used, v.Limit)
							}
						}
						// A model that fits holds the same pages whatever the
						// headroom, so its answer is exact. A mixture too large for
						// the card pages its experts through a space of as many
						// slots as the budget leaves, and a miss sums its experts
						// in another order than a hit: the answer is held to the
						// reduction-order band instead.
						worst := 0.0
						for i := range want.logits {
							if exact {
								if !slices.Equal(got.logits[i], want.logits[i]) {
									t.Fatalf("headroom %d: step %d's logits differ from the 256 MiB run's: a headroom moved the answer", headroom, i)
								}
								continue
							}
							n, _ := nmseOf(got.logits[i], want.logits[i])
							worst = max(worst, n)
						}
						if worst > band {
							t.Errorf("headroom %d: logits differ from the 256 MiB run's by an NMSE of %.2e", headroom, worst)
						}
						t.Logf("headroom %d: worst NMSE against the 256 MiB run %.2e", headroom, worst)
						t.Logf("headroom %3d MiB: budget %.0f MiB, charged %.0f MiB, grown %.1f MiB after one instance, %.1f MiB after two",
							headroom>>20, float64(got.budget.Limit)/(1<<20), float64(got.one.Used)/(1<<20),
							float64(got.one.Grown)/(1<<20), float64(got.two.Grown)/(1<<20))
					}
					// The violation. Over can only catch a card that takes
					// memory beyond the ledger, and whether this driver does
					// is measured, not assumed: a Vulkan card grows a few MiB
					// or nothing, and CUDA on Ada grew nothing at all under a
					// dense 3B. Demanding Over fire there is a red gate that
					// says more about the driver than about the code, so the
					// arm that always CAN fail is
					// gpu.TestOverNamesACardPastItsHeadroom, over a stated
					// growth and headroom, and this one holds the two readings
					// to each other.
					switch v := run(t, 1).two; {
					case v.Grown > 0 && v.Over() == nil:
						t.Errorf("a one-byte headroom held a card that grew %d bytes: the check cannot fail", v.Grown)
					case v.Grown == 0 && grew:
						t.Errorf("the card grew beyond the ledger at a larger headroom and nothing at one byte: "+
							"the arms did not run the same work (grew=%v)", grew)
					default:
						t.Logf("a one-byte headroom: the card grew %d bytes beyond the ledger, Over says %v "+
							"(this driver grows past the ledger: %v)", v.Grown, v.Over(), grew)
					}
				})
			}
		})
	}
}
