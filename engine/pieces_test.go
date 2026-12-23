package engine

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestACutBlockRunsInRecordedPieces decodes mixtures whose routed experts page
// through the card's page space with every selection read back mid-block
// (Config.CardHits -1), the case where a token is cut at every streamed block
// and cannot be recorded whole. The stretches between the cuts are recorded
// and replayed (pieces.go), and the arm that issues them launch by launch
// (Config.NoPieces) is the answer they are held to, logit for logit, and the
// count they are held under: a token of the recorded arm issues a handful of
// launches outside a recording where the other issues every one.
//
// Two spaces: one holding every expert, where nothing misses after the first
// fills, and one of two selections, where blocks miss and fill every step.
// A recording that bound a buffer an issued launch would not have, or kept a
// group count past the history it was made for, moves a logit; one never
// replayed leaves the count of launches where it was.
func TestACutBlockRunsInRecordedPieces(t *testing.T) {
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
			text, err := os.ReadFile("testdata/prompt-28k.txt")
			if err != nil {
				t.Fatal(err)
			}
			ids := m.Vocab.Encode(string(text), true)
			ids = ids[:min(len(ids), 512, max(int(m.Cfg.NCtx)-40, 64))]
			toks, _ := trainedToks(t, m, ids, 32)
			decode := func(t *testing.T, dev string, pages int, pieces bool) ([][]float32, gpu.Stats, int64) {
				opts := append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), uploadMisses(),
					gpu.WithConfig(func(c *gpu.Config) {
						c.PromptRows, c.StreamExperts, c.SpacePages, c.CardHits = 64, true, pages, -1
						c.NoPieces = !pieces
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
				for _, tok := range toks[:4] {
					if l, err = s.Forward(tok); err != nil {
						t.Fatal(err)
					}
					out = append(out, slices.Clone(l))
				}
				a, c0 := g.Stats(), g.Counters().DriverCalls()
				for _, tok := range toks[4:] {
					if l, err = s.Forward(tok); err != nil {
						t.Fatal(err)
					}
					out = append(out, slices.Clone(l))
				}
				if s.DeviceDemotions() != 0 {
					t.Fatalf("the device failed %d time(s) and its blocks moved home: %s", s.DeviceDemotions(), g.Err())
				}
				st := g.Stats()
				if st.StreamBlocks == 0 || st.SpaceBlocks == 0 || st.MidReads-a.MidReads == 0 {
					t.Fatalf("%d blocks streamed, %d of them in the page space, %d selections read mid-block: the configuration under test was not selected",
						st.StreamBlocks, st.SpaceBlocks, st.MidReads-a.MidReads)
				}
				st.PieceReplays -= a.PieceReplays
				st.PieceCaptures -= a.PieceCaptures
				return out, st, g.Counters().DriverCalls().Launches - c0.Launches
			}
			for _, dev := range stepDevices() {
				if !strings.HasPrefix(dev, "cuda") {
					continue
				}
				t.Run(dev, func(t *testing.T) {
					for _, arm := range []struct {
						name  string
						pages int
					}{{"every expert", e * mb}, {"two selections", 2 * k}} {
						t.Run(arm.name, func(t *testing.T) {
							want, off, issued := decode(t, dev, arm.pages, false)
							got, on, fewer := decode(t, dev, arm.pages, true)
							if off.PieceReplays != 0 || off.PieceCaptures != 0 {
								t.Fatalf("the arm without pieces replayed %d and recorded %d", off.PieceReplays, off.PieceCaptures)
							}
							for i := range want {
								if !slices.Equal(got[i], want[i]) {
									t.Fatalf("step %d: the logits with the stretches replayed differ from those with every launch issued", i)
								}
							}
							if on.PieceReplays == 0 {
								t.Fatalf("no stretch of a cut block was replayed (%d recorded, %d declined)", on.PieceCaptures, on.PieceDeclined)
							}
							if fewer*2 > issued {
								t.Fatalf("a token issued %d launches one by one with pieces and %d without: the stretches were not replayed in place of them", fewer, issued)
							}
							t.Logf("%s: %d stretches replayed, %d recorded over the steps; %d launches issued one by one against %d",
								arm.name, on.PieceReplays, on.PieceCaptures, fewer, issued)
						})
					}
					ran++
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no model of %v ran on a CUDA device of %v -- this gate proved nothing", cardHitModels(), stepDevices())
	}
}
