package engine

import (
	"image"
	"math"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// pictureChatSpans is a user's turn asking about img, as the chat template
// lays it out, ready for its answer.
func pictureChatSpans(t *testing.T, m *model.Model, img image.Image) []model.Span {
	t.Helper()
	sp, err := m.PictureSpan(img)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := m.ChatSpans([]model.ChatMessage{{Role: "user", Content: "Describe this picture.", Images: 1}},
		[]model.Span{sp}, nil, model.ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	return spans
}

// budgetRun is one card's answer to spans and n greedy tokens after them, at
// a budget of the card's (0 for the card's own): the logits of the prompt
// and of every token, the card's budget after it, its paging, and how many
// of the picture's head and taps it formed.
type budgetRun struct {
	logits [][]float32
	budget gpu.Budget
	stats  gpu.Stats
	parts  int
	// placed is what the budget spends on the placement past what it gives
	// back for room (placedBytes), blocks its "block weights" line, both
	// read once the blocks are placed.
	placed, blocks uint64
}

func runAtBudget(t *testing.T, m *model.Model, opts []Option, spans []model.Span, n int, dev string, budget uint64) budgetRun {
	t.Helper()
	gopts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithPoisonScratch(true), gpu.WithPoisonKV(true)}
	if budget > 0 {
		gopts = append(gopts, gpu.WithBudget(sched.Bytes(budget)))
	}
	g, err := openGPU(t, gopts...)
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	// The card alone is listed, so every block is on it, paged where the
	// budget does not hold it (TestBlocksPageOnTheListedCard).
	s := testInstance(t, m, model.SpanPositions(spans, m.Cfg.NEmbd)+n+1, append(append([]Option(nil), opts...), WithDevices(dev))...)
	defer s.Close()
	s.SetDeviceFallback(false)
	if err := s.SetDeviceLayers(g, -1); err != nil {
		t.Fatalf("%v (%s)", err, g.Err())
	}
	tr := runOf(s, jlm.FrontInputPixels)
	if s.GPULayers() != m.Cfg.NLayer || placedBlocks(s, tr) != len(tr.run.Graphs.Blocks) {
		t.Fatalf("at a budget of %d: %d of %d text blocks and %d of the picture's %d on %s (declined %v): %s",
			budget, s.GPULayers(), m.Cfg.NLayer, placedBlocks(s, tr), len(tr.run.Graphs.Blocks), dev, s.DeviceDeclines(), g.Err())
	}
	var r budgetRun
	r.placed = placedBytes(g)
	for _, l := range g.VRAM()[0].Charged {
		if strings.HasPrefix(l.Name, "block weights") {
			r.blocks = l.Bytes
		}
	}
	lg, err := s.PrefillMixed(spans...)
	if err != nil {
		t.Fatalf("%v (%s)", err, g.Err())
	}
	r.logits = append(r.logits, append([]float32(nil), lg...))
	for range n {
		if lg, err = s.Forward(argmaxID(lg)); err != nil {
			t.Fatalf("%v (%s)", err, g.Err())
		}
		r.logits = append(r.logits, append([]float32(nil), lg...))
	}
	r.budget, r.stats = g.Budgets()[0], g.Stats()
	r.parts = partsOnCard(s, tr)
	return r
}

// TestTheBudgetHoldsThroughAPicturePrompt is a picture model on a card whose
// budget is three quarters of its blocks' weights below what its placement
// spends, so its blocks page: through placement, a picture prompt's
// prefill and the tokens after it, the card never spends past its budget
// (Budget.Peak), it pages, it forms the picture's parts over rows in the
// room paging leaves, and its answer is the unbudgeted card's. Real
// checkpoints, whose blocks outweigh what a card holds beside them.
func TestTheBudgetHoldsThroughAPicturePrompt(t *testing.T) {
	const n = 8
	for _, pair := range budgetPictureModels() {
		t.Run(pair[0], func(t *testing.T) {
			m := openBudgetPictureModel(t, pair)
			defer m.Close()
			spans := pictureChatSpans(t, m, principlePicture())
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					whole := runAtBudget(t, m, nil, spans, n, dev, 0)
					if whole.stats.PageIns != 0 || whole.parts == 0 || whole.blocks == 0 {
						t.Fatalf("unbudgeted: %d page-ins, %d of the picture's parts on the card, %d bytes of blocks", whole.stats.PageIns, whole.parts, whole.blocks)
					}
					budget := whole.placed - whole.blocks*3/4
					capped := runAtBudget(t, m, nil, spans, n, dev, budget)
					b := capped.budget
					t.Logf("%s on %s: budget %d, the placement's %d less three quarters of its %d of blocks; peak %d, %d page-ins, %d of %d parts on the card",
						pair[0], dev, b.Limit, whole.placed, whole.blocks, b.Peak, capped.stats.PageIns, capped.parts, whole.parts)
					if b.Limit != budget || b.Peak > b.Limit {
						t.Errorf("the card spent %d at its peak against a budget of %d", b.Peak, b.Limit)
					}
					if capped.stats.PageIns == 0 || capped.parts == 0 {
						t.Fatalf("at the budget: %d page-ins and %d of the picture's parts on the card: the gate held nothing", capped.stats.PageIns, capped.parts)
					}
					for i := range whole.logits {
						if e, worst := nmseOf(capped.logits[i], whole.logits[i]); math.IsNaN(e) || e > 1e-4 {
							t.Fatalf("logits %d at the budget: NMSE %.3e, max|d| %.4f from the unbudgeted card's", i, e, worst)
						}
					}
				})
			}
		})
	}
}

// budgetPictureModels are the real picture models the budget gates run.
func budgetPictureModels() [][2]string {
	return [][2]string{
		{"SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"},
		{"Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"},
	}
}

// openBudgetPictureModel opens pair's text model and projector as one model.
func openBudgetPictureModel(t *testing.T, pair [2]string) *model.Model {
	t.Helper()
	text, proj := testmodels.Path(pair[0]), testmodels.Path(pair[1])
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and %s (set JITLLM_MODELS; see docs/testing.md) -- this gate proved nothing", text, proj)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestAPictureStepsBesideDecodeUnderABudget is batching under a budget: on a
// card whose budget is three quarters of the blocks' weights below what one
// instance's placement spends, a session's prompt carrying a picture
// prefills in a StepRuns step beside two sessions decoding, and then all
// three decode together. Every token row runs in a step across the
// sessions, as on an unbudgeted card (the decoding session is not held back
// a step), the card pages and never spends past its budget, and each
// session's logits are its own on the unbudgeted card, run alone.
func TestAPictureStepsBesideDecodeUnderABudget(t *testing.T) {
	for _, pair := range budgetPictureModels() {
		t.Run(pair[0], func(t *testing.T) {
			m := openBudgetPictureModel(t, pair)
			defer m.Close()
			img := principlePicture()
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					p := pictureStep{early: []string{"The capital of France is", "Water boils at a temperature of"}, steps: 4}
					free := stepTier(t, m, dev, false)
					want := p.alone(t, m, free, img)
					st := p.plan.placed(t, m, free, 64)
					placed := placedBytes(free)
					var blocks uint64
					for _, l := range free.VRAM()[0].Charged {
						if strings.HasPrefix(l.Name, "block weights") {
							blocks = l.Bytes
						}
					}
					st.Close()
					free.Close()
					if blocks == 0 {
						t.Fatal("no block weights on the unbudgeted card")
					}
					budget := placed - blocks*3/4
					g := stepTier(t, m, dev, false, gpu.WithBudget(sched.Bytes(budget)))
					defer g.Close()
					s0 := g.Stats()
					got, rows, _ := p.together(t, m, g, img)
					s1, b := g.Stats(), g.Budgets()[0]
					t.Logf("%s on %s: budget %d (placement %d less three quarters of its %d of blocks); peak %d, %d page-ins, %d of %d token rows across sessions",
						pair[0], dev, b.Limit, placed, blocks, b.Peak, s1.PageIns-s0.PageIns, s1.SessionRows-s0.SessionRows, rows)
					if b.Peak > b.Limit {
						t.Errorf("the card spent %d at its peak against a budget of %d", b.Peak, b.Limit)
					}
					if s1.PageIns == s0.PageIns {
						t.Fatalf("no page-ins at a budget of %d: the gate held nothing", budget)
					}
					if n := s1.SessionRows - s0.SessionRows; n != rows {
						t.Fatalf("%d of %d token rows ran across sessions: a step under the budget went one session after another (%s)", n, rows, g.Err())
					}
					if w, at := worstStep(got, want); !(w <= mlaDeviceNMSE) {
						t.Fatalf("under the budget a session parts from itself alone unbudgeted: NMSE %.3e at logit row %d (bound %.0e)", w, at, mlaDeviceNMSE)
					}
				})
			}
		})
	}
}
