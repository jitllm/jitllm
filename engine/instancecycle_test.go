package engine

import (
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAnInstanceReturnsEveryByteItCharged runs one instance after another on
// one tier -- each placed, prefilled, decoded and closed, as a benchmark's
// repeats or a server's reloads do -- and holds the card's ledger to the same
// figures at the same point of every cycle: what the tier holds while the
// instance lives, by category, and what it holds once it is closed. A charge
// that a close does not give back narrows the room the next placement sizes
// its page space from, cycle by cycle, with the card's real memory free
// beside it: on a V100 the scratch category grew 50.6 MiB a cycle and the
// page space shrank by the same, 2% of residency lost every four repeats.
func TestAnInstanceReturnsEveryByteItCharged(t *testing.T) {
	for _, file := range append([]string{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "synth-deepseek-lite", "synth-qwen4exp.gguf", "synth-qwen4exp-mtp.gguf"}, cardHitModels()[:1]...) {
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
			// More than one prompt chunk, a tail of another width among them.
			ids = ids[:min(len(ids), 1100, max(int(m.Cfg.NCtx)-64, 100))]
			toks, _ := trainedToks(t, m, ids, 4)
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), uploadMisses())
					if err != nil || g == nil {
						noDevice(t, dev, err)
					}
					defer g.Close()
					const cycles = 4
					var alive, closed []gpu.VRAM
					for range cycles {
						// A short instance first, a one-token prompt as a
						// benchmark's prompt half is, then the long one whose
						// history the first was too small for: the tier's scratch is
						// sized by the history an instance asks for.
						short := testInstance(t, m, 2)
						short.SetDeviceFallback(false)
						if err := short.SetDevice(g); err != nil {
							t.Fatal(err)
						}
						if _, err := short.Prefill(ids[:1]); err != nil {
							t.Fatal(err)
						}
						short.Close()
						s := testInstance(t, m, len(ids)+len(toks)+4)
						s.SetDeviceFallback(false)
						if err := s.SetDevice(g); err != nil {
							t.Fatal(err)
						}
						if _, err := s.Prefill(ids); err != nil {
							t.Fatal(err)
						}
						for _, tok := range toks {
							if _, err := s.Forward(tok); err != nil {
								t.Fatal(err)
							}
						}
						alive = append(alive, g.VRAM()[0])
						s.Close()
						closed = append(closed, g.VRAM()[0])
					}
					lines := func(v gpu.VRAM) map[string]uint64 {
						out := map[string]uint64{}
						for _, l := range v.Charged {
							out[l.Name] = l.Bytes
						}
						return out
					}
					const slop = 1 << 20
					for _, run := range []struct {
						name string
						vs   []gpu.VRAM
					}{{"while the instance lives", alive}, {"after it is closed", closed}} {
						first := lines(run.vs[0])
						for i, v := range run.vs[1:] {
							for name, n := range lines(v) {
								if n > first[name]+slop {
									t.Errorf("cycle %d %s: %q holds %d bytes, cycle 1 held %d: a charge the close did not give back",
										i+2, run.name, name, n, first[name])
								}
							}
							if v.Used > run.vs[0].Used+slop {
								t.Errorf("cycle %d %s: the tier holds %d bytes, cycle 1 held %d", i+2, run.name, v.Used, run.vs[0].Used)
							}
						}
					}
					t.Logf("charged while alive per cycle: %v; after close: %v", usedOf(alive), usedOf(closed))
					if slices.Equal(usedOf(alive), usedOf(closed)) {
						t.Errorf("closing an instance gave back nothing: the gate read the tier before its blocks went")
					}
				})
			}
		})
	}
}

// usedOf is each reading's charged bytes, in MiB.
func usedOf(vs []gpu.VRAM) []uint64 {
	out := make([]uint64, len(vs))
	for i, v := range vs {
		out[i] = v.Used >> 20
	}
	return out
}
