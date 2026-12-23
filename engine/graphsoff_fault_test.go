//go:build jitllmfault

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

// TestAFailedReplayIsReported decodes a model on every card that records its
// steps with the driver refusing every replay (gpu.Faults.SetFailReplay), and
// holds the tier to saying so: Stats.GraphsOff counts the device that gave up
// its graphs and GraphsOffWhy keeps the first reason, where the last error
// the tier holds is the next failure's to overwrite -- a tier that carried on
// issuing every launch one by one unremarked cost a decode six times its wall.
// The unarmed run is the control: it replays, and reports none, so a
// counter that always reads nonzero or always zero fails one arm. The answer is
// the unarmed run's either way: issuing a step unrecorded is the same step.
func TestAFailedReplayIsReported(t *testing.T) {
	for _, file := range []string{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "synth-deepseek-lite"} {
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
			ids := m.Vocab.Encode("Once upon a time", true)
			toks := make([]int32, 12)
			for i := range toks {
				toks[i] = int32((int(ids[i%len(ids)])*7 + i) % m.Vocab.Size())
			}
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					run := func(t *testing.T, fail bool) ([][]float32, gpu.Stats, *gpu.Faults) {
						f := &gpu.Faults{}
						f.SetFailReplay(fail)
						g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithFaults(f))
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
						l, err := s.Prefill(ids)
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
						return out, g.Stats(), f
					}
					want, ctl, _ := run(t, false)
					if ctl.Replays == 0 {
						t.Skipf("%s replays nothing: no recording to fail", dev)
					}
					if ctl.GraphsOff != 0 {
						t.Errorf("the unarmed run gave up its graphs: %d device(s), %q", ctl.GraphsOff, ctl.GraphsOffWhy)
					}
					got, st, f := run(t, true)
					if f.ReplaysFailed() == 0 {
						t.Fatalf("no replay was failed: the fault did not reach the card (%d replays unarmed)", ctl.Replays)
					}
					if st.GraphsOff == 0 || !strings.Contains(st.GraphsOffWhy, "injected replay failure") {
						t.Errorf("%d replay(s) failed and the tier reports %d device(s) off graphs, %q", f.ReplaysFailed(), st.GraphsOff, st.GraphsOffWhy)
					}
					if st.Replays != 0 {
						t.Errorf("%d replay(s) counted with every one failed", st.Replays)
					}
					for i := range want {
						if n, _ := nmseOf(got[i], want[i]); !(n < 1e-9) {
							t.Fatalf("step %d: issued unrecorded the logits differ from the recorded run's (NMSE %.2e)", i, n)
						}
					}
				})
			}
		})
	}
}
