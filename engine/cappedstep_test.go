package engine

import (
	"fmt"
	"image"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAPictureStepsBesideDecodeOnACappedCard is the batching gate's three
// instances -- two sessions decoding and a prompt carrying a picture,
// prefilled in a StepRuns step beside them -- on cards whose budgets run
// from a quarter of the blocks' weights above what one instance's
// placement spends to half of them below it. The picture's instance asks
// for a longer context than the two placed before it, and its placement
// builds the card's scratch for it or is declined, the two placed before
// it keeping the card whole. At every budget where the early instances are
// whole the steps run, and every session's logits are its own run alone:
// on the uncapped card, or for a declined picture's instance on the host,
// which then steps apart from instances placed elsewhere. The violations
// are the scratch grown at a step instead, where under the cap a ragged
// step meets a lane at the old bound or a part the placement never formed,
// and a routed step over instances placed apart, whose rows read the first
// instance's devices for a history that is on another.
func TestAPictureStepsBesideDecodeOnACappedCard(t *testing.T) {
	for _, pair := range [][2]string{
		{"SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"},
		{"Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"},
	} {
		t.Run(pair[0], func(t *testing.T) {
			text, proj := testmodels.Path(pair[0]), testmodels.Path(pair[1])
			if !sourcePresent(text, proj) {
				testmodels.Missing(t, "MODEL MISSING: %s and %s (set JITLLM_MODELS; see docs/testing.md) -- this gate proved nothing", text, proj)
			}
			m, err := model.Open(jlmOfPair(t, text, proj))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			img := principlePicture()
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					p := pictureStep{early: []string{"The capital of France is", "Water boils at a temperature of"}, steps: 4, mayDecline: true}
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
						t.Fatal("no block weights on the uncapped card")
					}
					ran := 0
					for k := int64(-2); k <= 4; k++ {
						t.Run(fmt.Sprintf("%d eighths", k), func(t *testing.T) {
							budget := uint64(int64(placed) - int64(blocks)*k/8)
							g := stepTier(t, m, dev, false, gpu.WithBudget(sched.Bytes(budget)))
							defer g.Close()
							got, rows, _ := p.together(t, m, g, img)
							t.Logf("%s on %s: budget %d (placement %d less %d eighths of its %d of blocks), %d token rows, %d of the picture instance's blocks declined",
								pair[0], dev, budget, placed, k, blocks, rows, p.declined)
							ref := want
							if p.declined > 0 {
								ref = p.withLateOnHost(t, m, img, want)
							}
							if w, at := worstStep(got, ref); !(w <= mlaDeviceNMSE) {
								t.Fatalf("on the capped card a session parts from itself alone uncapped: NMSE %.3e at logit row %d (bound %.0e)", w, at, mlaDeviceNMSE)
							}
							ran++
						})
					}
					if ran == 0 {
						t.Fatalf("no budget placed the three instances whole: the gate proved nothing")
					}
				})
			}
		})
	}
}

// withLateOnHost is want with the picture's session's rows those of its run
// alone on the host, fed the tokens alone fed it: the reference for a
// picture's instance the capped card declined.
func (p *pictureStep) withLateOnHost(t *testing.T, m *model.Model, img image.Image, want [][]float32) [][]float32 {
	t.Helper()
	spans := p.spans(t, m, img)
	st := p.plan.placed(t, m, nil, model.SpanPositions(spans, m.Cfg.NEmbd)+p.steps+2)
	defer st.Close()
	lg, err := st.PrefillMixed(spans...)
	if err != nil {
		t.Fatal(err)
	}
	ref := append([][]float32(nil), want...)
	at := len(p.early)
	ref[at] = append([]float32(nil), lg...)
	for _, next := range p.lateToks {
		if lg, err = st.Forward(next); err != nil {
			t.Fatal(err)
		}
		at += len(p.early) + 1
		ref[at] = append([]float32(nil), lg...)
	}
	return ref
}
