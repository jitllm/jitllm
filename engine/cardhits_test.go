package engine

import (
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// cardHitModels are the mixtures the card-hits gate decodes: a mixture of
// every block, small and real; a hybrid of linear and attention blocks,
// whose token is a chain of two scratch sets and whose linear blocks step
// between two halves; and a mixture of DeepSeek's routing with a dense lead.
func cardHitModels() []string {
	return []string{"Qwen3-MOE-4x0.6B-Q4_K_M.gguf", "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf",
		"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "synth-deepseek-lite"}
}

// cardStep is what one decode step cost the device: its counters' moves.
type cardStep struct {
	blocks, resumes, mid, reads, submits, replays, captures int
}

func cardStepOf(a, b gpu.Stats) cardStep {
	return cardStep{blocks: b.CardBlocks - a.CardBlocks, resumes: b.CardResumes - a.CardResumes, mid: b.MidReads - a.MidReads,
		reads: b.CardReads - a.CardReads, submits: b.Submits - a.Submits, replays: b.Replays - a.Replays, captures: b.Captures - a.Captures}
}

// TestStreamedHitsRunOnTheCard decodes mixtures whose routed experts page
// through the card's page space, and holds a step whose every selection the
// space holds to running on the card alone: no selection read back
// mid-block, one read of the selection log once the step is through, and
// on a card that records, the step a replay. Each arm is held, logit for
// logit, to the same space run the old way (Config.CardHits -1), every
// block's selection read back mid-block: a space holding every expert,
// where all but the first steps hit; and two holding a share of them, where
// steps miss and go again from the block that missed, forced onto the card
// at every step so the resume runs. A step on the card that read the wrong
// pages, settled a missed block as a hit, or went again from the wrong rows
// or with a linear block's half committed twice moves a logit.
func TestStreamedHitsRunOnTheCard(t *testing.T) {
	ran := 0
	for _, file := range cardHitModels() {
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
			e, k, mb := int(m.Cfg.NExpert), int(m.Cfg.NExpertUsed), mixtureBlocks(m)
			if e == 0 || mb == 0 {
				t.Fatalf("%s holds no routed bank to stream", file)
			}
			// A prompt long enough to route through every expert of every
			// block, so a space holding every expert holds every selection
			// the steps after it make rather than filling on first use.
			text, err := os.ReadFile("testdata/prompt-28k.txt")
			if err != nil {
				t.Fatal(err)
			}
			ids := m.Vocab.Encode(string(text), true)
			if n := int(m.Cfg.NCtx); n > 0 {
				ids = ids[:min(len(ids), 512, n-40)]
			} else {
				ids = ids[:min(len(ids), 512)]
			}
			toks, _ := trainedToks(t, m, ids, 32)
			decode := func(t *testing.T, dev string, pages, hits int, misses gpu.Option) ([][]float32, []cardStep, gpu.Stats) {
				opts := append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), misses,
					gpu.WithConfig(func(c *gpu.Config) {
						c.PromptRows, c.StreamExperts, c.SpacePages, c.CardHits = 64, true, pages, hits
					})}, testTierOpts(t)...)
				g, err := openGPU(t, opts...)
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
					t.Fatalf("%s took %d of %d blocks: %s", dev, s.GPULayers(), m.Cfg.NLayer, g.Err())
				}
				l, err := s.Prefill(ids)
				if err != nil {
					t.Fatal(err)
				}
				out := [][]float32{slices.Clone(l)}
				var steps []cardStep
				for _, tok := range toks {
					a := g.Stats()
					if l, err = s.Forward(tok); err != nil {
						t.Fatal(err)
					}
					steps = append(steps, cardStepOf(a, g.Stats()))
					out = append(out, slices.Clone(l))
				}
				if s.DeviceDemotions() != 0 {
					t.Fatalf("the device failed %d time(s) and its blocks moved home: %s", s.DeviceDemotions(), g.Err())
				}
				st := g.Stats()
				if st.StreamBlocks == 0 || st.SpaceBlocks == 0 {
					t.Fatalf("%d blocks streamed, %d of them in the page space: the configuration under test was not selected", st.StreamBlocks, st.SpaceBlocks)
				}
				return out, steps, st
			}
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					records := strings.HasPrefix(dev, "cuda")
					// Where a miss runs -- uploaded, or on the host -- is a choice
					// the measured rates make (missUploads), each a different
					// answer: pinned, so both arms make the same one.
					for _, arm := range []struct {
						name   string
						pages  int
						hits   int
						misses gpu.Option
					}{{"every expert", e * mb, 0, uploadMisses()}, {"half the experts", max(2*k, e*mb/2), 1, uploadMisses()},
						{"two selections", 2 * k, 1, uploadMisses()}, {"two selections, misses on the host", 2 * k, 1, hostMisses()}} {
						t.Run(arm.name, func(t *testing.T) {
							want, old, _ := decode(t, dev, arm.pages, -1, arm.misses)
							again, _, _ := decode(t, dev, arm.pages, -1, arm.misses)
							got, steps, st := decode(t, dev, arm.pages, arm.hits, arm.misses)
							for i := range want {
								if !slices.Equal(again[i], want[i]) {
									t.Fatalf("step %d: the old way's logits differ from themselves: the comparison cannot tell the arms apart", i)
								}
							}
							for i := range want {
								if !slices.Equal(got[i], want[i]) {
									worst := 0.0
									for j := range want[i] {
										worst = max(worst, math.Abs(float64(got[i][j]-want[i][j])))
									}
									t.Fatalf("step %d: the logits run on the card differ from the old way's by %.3g; the steps on the card %+v, the old way's %+v",
										i, worst, steps[:min(i+1, len(steps))], old[:min(i+1, len(old))])
								}
							}
							whole, oldMid := 0, 0
							for i, c := range steps {
								oldMid += old[i].mid
								if old[i].blocks != 0 || old[i].resumes != 0 || old[i].reads != 0 {
									t.Fatalf("step %d of the old way ran on the card: %+v", i, old[i])
								}
								if c.blocks != mb || c.resumes != 0 {
									continue
								}
								whole++
								switch {
								case c.mid != 0:
									t.Fatalf("step %d ran its %d streamed blocks on the card and read back %d selections mid-block", i, mb, c.mid)
								case c.reads != 1:
									t.Fatalf("step %d ran its streamed blocks on the card and read the selection log %d times", i, c.reads)
								case records && i > 0 && c.replays == 0 && c.captures == 0:
									t.Fatalf("step %d ran its streamed blocks on the card and was neither recorded nor replayed: %+v", i, c)
								}
							}
							replays := 0
							for _, c := range steps {
								replays += c.replays
							}
							t.Logf("%s: %d of %d steps whole on the card (%d replays); %d block steps on the card, %d resumes, %d blocks run again; "+
								"selections read mid-block %d (the old way %d); %d submits; a space of %d pages (%d short, %d shrinks, %d dropped), %d hits, %d misses, %d warmed",
								arm.name, whole, len(steps), replays, st.CardBlocks, st.CardResumes, st.CardRedone, st.MidReads, oldMid, st.Submits,
								st.StreamCacheSize, st.StreamCacheShort, st.SpaceShrinks, st.CachesDropped, st.StreamCacheHits, st.StreamCacheMisses, st.StreamWarmed)
							switch {
							case arm.hits == 0 && whole < len(steps)/2:
								t.Fatalf("%d of %d steps ran whole on the card with the space holding every expert", whole, len(steps))
							case arm.hits == 0 && records && replays == 0:
								t.Fatal("no step on the card was replayed")
							case arm.pages == 2*k && st.CardResumes == 0:
								t.Fatal("no step on the card missed in a space of two selections: the resume was not run")
							case oldMid == 0:
								t.Fatal("the old way read no selection back: nothing streamed")
							}
						})
					}
					ran++
				})
			}
		})
	}
	if ran == 0 {
		t.Fatalf("no model of %v ran on any device of %v", cardHitModels(), stepDevices())
	}
}

// TestAPromptsPagesStayInTheSpace prefills mixtures whose routed experts
// page through the card's page space, the space sized from the card's room
// and the misses placed by the rates the steps measure, as shipped: every
// page a prompt chunk misses is uploaded into a slot of the space and is
// still there when the prompt is through, none run on the host where it
// is, none evicted, so decode after it misses only experts the prompt never
// selected. The space's slots are those its classes hold, every block of
// the model in one.
//
// VIOLATION SIGNATURE. A prompt chunk whose misses run on the host leaves
// their pages off the card (a hosted prompt step). A chunk read through a
// buffer it does not keep, or a space that gives its pages back after the
// chunk, holds fewer pages than the prompt missed.
func TestAPromptsPagesStayInTheSpace(t *testing.T) {
	ran := 0
	for _, file := range cardHitModels() {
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
			if int(m.Cfg.NExpert) == 0 || mixtureBlocks(m) == 0 {
				t.Fatalf("%s holds no routed bank to stream", file)
			}
			text, err := os.ReadFile("testdata/prompt-28k.txt")
			if err != nil {
				t.Fatal(err)
			}
			ids := m.Vocab.Encode(string(text), true)
			if n := int(m.Cfg.NCtx); n > 0 {
				ids = ids[:min(len(ids), 512, n-40)]
			} else {
				ids = ids[:min(len(ids), 512)]
			}
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					opts := append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff),
						gpu.WithConfig(func(c *gpu.Config) { c.PromptRows, c.StreamExperts = 64, true })}, testTierOpts(t)...)
					g, err := openGPU(t, opts...)
					if err != nil || g == nil {
						noDevice(t, dev, err)
					}
					defer g.Close()
					s := testInstance(t, m, len(ids)+40)
					defer s.Close()
					s.SetDeviceFallback(false)
					if err := s.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if s.GPULayers() != m.Cfg.NLayer {
						t.Fatalf("%s took %d of %d blocks: %s", dev, s.GPULayers(), m.Cfg.NLayer, g.Err())
					}
					a := g.Stats()
					l, err := s.Prefill(ids)
					if err != nil {
						t.Fatal(err)
					}
					p := g.Stats()
					missed := p.StreamCacheMisses - a.StreamCacheMisses
					t.Logf("the prompt of %d rows: %d pages missed, %d held of %d slots in %d classes; %d prompt steps uploaded, %d hosted, %d split; %d evictions",
						len(ids), missed, p.SpaceHeld, p.SpaceSlots, p.SpaceClasses, p.MissUploads[1]-a.MissUploads[1], p.MissHosted[1]-a.MissHosted[1],
						p.SplitRowSteps-a.SplitRowSteps, p.CrossBlockEvictions)
					switch {
					case p.StreamBlocks == 0 || p.SpaceBlocks == 0:
						t.Fatalf("%d blocks streamed, %d of them in the page space: the configuration under test was not selected", p.StreamBlocks, p.SpaceBlocks)
					case missed == 0:
						t.Fatal("the prompt missed no page: nothing streamed through the space")
					case p.MissHosted[1] != a.MissHosted[1] || p.SplitRowSteps != a.SplitRowSteps:
						t.Fatalf("%d prompt steps ran their misses on the host: their pages are not on the card", p.MissHosted[1]-a.MissHosted[1])
					case p.SpaceHeld != p.StreamCacheMisses || p.CrossBlockEvictions != 0:
						t.Fatalf("the space holds %d pages of the %d missed, %d evicted: the prompt's pages did not stay", p.SpaceHeld, p.StreamCacheMisses, p.CrossBlockEvictions)
					}
					tok := int32(0)
					for range 32 {
						best := float32(math.Inf(-1))
						for j, v := range l {
							if v > best {
								best, tok = v, int32(j)
							}
						}
						if l, err = s.Forward(tok); err != nil {
							t.Fatal(err)
						}
					}
					d := g.Stats()
					t.Logf("32 tokens after it: %d hits, %d misses, %d of %d streamed submissions held every selection; %d pages held",
						d.StreamCacheHits-p.StreamCacheHits, d.StreamCacheMisses-p.StreamCacheMisses, d.CleanSteps-p.CleanSteps, d.StreamSteps-p.StreamSteps, d.SpaceHeld)
					if d.SpaceHeld != d.StreamCacheMisses || d.CrossBlockEvictions != 0 {
						t.Fatalf("after decode the space holds %d pages of the %d missed, %d evicted", d.SpaceHeld, d.StreamCacheMisses, d.CrossBlockEvictions)
					}
					ran++
				})
			}
		})
	}
	if ran == 0 {
		t.Fatalf("no model of %v ran on any device of %v", cardHitModels(), stepDevices())
	}
}
