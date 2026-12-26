package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
)

// collectiveArm is one side of the collective-load comparison: the prompt's
// logits, the greedy ids of the prompt and of the tokens after it, and how
// many operand tile loads the placement formed as a warp's collective read.
type collectiveArm struct {
	logits     []float32
	ids        []int32
	collective int
}

// collectivePrompt prefills ids with every block on the device and decodes
// after, the matrix unit's staged operands loaded collectively or a word at a
// time (gpu.WithoutLdMatrix).
func collectivePrompt(t *testing.T, m *model.Model, ids []int32, decode int, off bool) collectiveArm {
	t.Helper()
	opts := []gpu.Option{gpu.WithDeviceTune(gpu.TuneOff)}
	if off {
		opts = append(opts, gpu.WithoutLdMatrix())
	}
	g, err := openGPU(t, opts...)
	if err != nil || g == nil {
		noDevice(t, "device", err)
	}
	defer g.Close()
	st := testInstance(t, m, len(ids)+decode+4)
	defer st.Close()
	st.SetDevice(g)
	if st.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("placed %d of %d blocks: %s", st.GPULayers(), m.Cfg.NLayer, g.Err())
	}
	logits, err := st.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	if st.DeviceDemotions() != 0 {
		t.Fatalf("the device demoted: %s", g.Err())
	}
	// The tier is this call's own and composes at placement, so its whole
	// count is this arm's.
	a := collectiveArm{logits: append([]float32(nil), logits...),
		collective: g.Stats().CollectiveTiles}
	tok := Greedy(logits)
	for i := 0; i < decode; i++ {
		a.ids = append(a.ids, tok)
		l, err := st.Forward(tok)
		if err != nil {
			t.Fatal(err)
		}
		tok = Greedy(l)
	}
	a.ids = append(a.ids, tok)
	return a
}

// TestCollectiveTileLoadsAnswerAlike is the end-to-end gate on the matrix
// unit's collective operand loads (one ldmatrix a run of atoms on a PTX card,
// Device.LdMatrix): the same prompt, every block placed, prefilled and decoded
// from with the collective loads and with the word loads they replace answers
// alike -- the same greedy ids, and each arm's logits inside the host band the
// tier's own prompt sets.
//
// Stats.CollectiveTiles is what says WHICH arm ran. Without it the two are the
// same call returning the same answer at the same speed, which is exactly the
// shape of a capability that never got switched on (RULE 10): the gate asserts
// the count is positive on one arm and zero on the other, and a card with no
// such load (sm_70's quad-pair layout, Metal, Vulkan) reads zero on both and
// says so.
func TestCollectiveTileLoadsAnswerAlike(t *testing.T) {
	for _, name := range []string{"Qwen3-0.6B-Q8_0", "Qwen3-MOE-4x0.6B-Q4_K_M"} {
		t.Run(name, func(t *testing.T) {
			m, ids, want := composedPromptModel(t, name)
			defer m.Close()
			const decode = 8
			on := collectivePrompt(t, m, ids, decode, false)
			off := collectivePrompt(t, m, ids, decode, true)
			if off.collective != 0 {
				t.Fatalf("with the collective loads off the placement still formed %d of them", off.collective)
			}
			if on.collective == 0 {
				t.Skipf("this device forms no collective operand load (it has none): both arms are the word-load path")
			}
			for i := range on.ids {
				if on.ids[i] != off.ids[i] {
					t.Fatalf("token %d: %d with %d collective loads, %d with none (ids %v against %v)",
						i, on.ids[i], on.collective, off.ids[i], on.ids, off.ids)
				}
			}
			te := promptNMSE(t, off.logits, want)
			e := promptNMSE(t, on.logits, want)
			if !(e <= bandRatio*te) {
				t.Fatalf("the collective arm's logits NMSE %.3e against the host, the word-load arm's %.3e (band %.1fx)",
					e, te, bandRatio)
			}
			t.Logf("%d collective operand loads against 0, %d greedy ids alike, logits NMSE %.3e against the host and %.3e without",
				on.collective, len(on.ids), e, te)
		})
	}
}
