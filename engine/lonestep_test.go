package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestALoneStepLeavesItsToken: a run of one token that steps alone and wants
// only its next token (Run.Argmax, Run.Draw) gets the token Forward's logits
// give -- the largest, or the seeded draw the host's Sample makes from them --
// with nil in place of the logits and the token left in the session
// (StepArgmax), step after step. On a card holding the head no row of
// logits comes back across those steps: the card's read bytes stay under one
// row's vocabulary. Both arms are fed the logits arm's tokens. The
// violation: the same run asking for its logits reads a row back each step,
// and the count catches it.
func TestALoneStepLeavesItsToken(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	t.Run("cpu", func(t *testing.T) { loneStep(t, m, nil) })
	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)},
				testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			loneStep(t, m, g)
		})
	}
}

func loneStep(t *testing.T, m *model.Model, g *gpu.GPU) {
	const steps = 8
	vocab := uint64(m.Cfg.NVocab)
	ids := m.Vocab.Encode(stepPrompts()[0], true)
	arm := func() (*Instance, int32) {
		st := testInstance(t, m, len(ids)+steps+2, WithKVF16(false))
		t.Cleanup(func() { st.Close() })
		if g != nil {
			if err := st.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if st.GPULayers() != m.Cfg.NLayer || !st.HeadOnDevice() {
				t.Skipf("CARD TOO SMALL: %d of %d blocks, head %v -- this gate proved nothing here (%s)",
					st.GPULayers(), m.Cfg.NLayer, st.HeadOnDevice(), g.Err())
			}
		}
		lg, err := st.Prefill(ids)
		if err != nil {
			t.Fatal(err)
		}
		return st, Greedy(lg)
	}
	reads := func() uint64 {
		if g == nil {
			return 0
		}
		_, b := g.Counters().HostReads()
		return b
	}
	step := func(st *Instance, tok int32, r Run) ([]float32, uint64) {
		r.Instance, r.Tokens, r.Logits = st, []int32{tok}, true
		b0 := reads()
		out, err := StepRuns([]Run{r})
		if err != nil {
			t.Fatal(err)
		}
		return out[0], reads() - b0
	}
	for _, c := range []struct {
		name string
		draw bool
	}{{"argmax", false}, {"draw", true}} {
		t.Run(c.name, func(t *testing.T) {
			logits, tok := arm()
			alone, _ := arm()
			host := Sampler{Temp: 0.8, TopK: 20, TopP: 0.95, Seed: 7}
			dev := host
			var read uint64
			for s := range steps {
				lg, _ := step(logits, tok, Run{})
				want := Greedy(lg)
				r := Run{Argmax: true}
				if c.draw {
					var err error
					if want, err = logits.Sample(&host, lg); err != nil {
						t.Fatal(err)
					}
					r = Run{Draw: &dev}
				}
				out, b := step(alone, tok, r)
				read += b
				got, ok := alone.Session.StepArgmax()
				switch {
				case out != nil || !ok:
					t.Fatalf("step %d: logits %v and a token %v -- the token-only path did not run", s, out != nil, ok)
				case got != want:
					t.Fatalf("step %d: the step left %d, its logits give %d", s, got, want)
				}
				tok = want
			}
			if g == nil {
				return
			}
			if read >= 4*vocab {
				t.Fatalf("%d token-only steps read %d bytes back, a row's logits are %d", steps, read, 4*vocab)
			}
			if _, b := step(alone, tok, Run{}); b < 4*vocab {
				t.Fatalf("a step asking for its logits read %d bytes, a row's logits are %d: the count does not discriminate",
					b, 4*vocab)
			}
		})
	}
}
