package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestARestoredPromptsLastRowRunsAsThePrompt: a prompt one row past a
// restore point (a kvChunk boundary) that a longer prompt before it left in
// the store restores every row but its last two and runs those as one chunk,
// as the prompt computed whole ran them, and the logits it ends on and every
// decode step's after it are that run's, bit for bit -- on the host and with
// every block on each device. Against a restore that leaves the last row
// alone, a chunk of one row in another form than the prompt's, the logits
// part at the prompt's end.
func TestARestoredPromptsLastRowRunsAsThePrompt(t *testing.T) {
	const n, gen = 2*kvChunk + 1, 8
	m, err := model.Open(jlmOf(t, testmodels.Path("Qwen3-0.6B-Q8_0.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int32, n+7)
	for j := range prompt {
		prompt[j] = int32((300 + j*7) % m.Cfg.NVocab)
	}
	for _, arm := range append([]string{"host"}, stepDevices()...) {
		var g *gpu.GPU
		if arm != "host" {
			if g, err = openGPU(t, append([]gpu.Option{gpu.WithDevices(arm),
				gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...); err != nil || g == nil {
				t.Logf("%s: not present (%v)", arm, err)
				continue
			}
		}
		t.Run(arm, func(t *testing.T) {
			if g != nil {
				defer g.Close()
			}
			store := NewMemStore()
			run := func(p []int32, cached bool) ([][]float32, int) {
				t.Helper()
				s := testInstance(t, m, n+gen+8, sharedCPU(t))
				defer s.Close()
				if g != nil {
					if err := s.SetDeviceLayers(g, -1); err != nil {
						t.Fatal(err)
					}
					if s.GPULayers() != cardBlocks(m) {
						t.Fatalf("placed %d of %d blocks: %v", s.GPULayers(), m.Cfg.NLayer, s.DeviceDeclines())
					}
				}
				var lg []float32
				var err error
				if cached {
					s.SetKVStore(store)
					mustKey(t, s, "restored-tail/"+arm)
					lg, err = s.PrefillCached(p)
				} else {
					lg, err = s.Prefill(p)
				}
				if err != nil {
					t.Fatal(err)
				}
				out := [][]float32{slices.Clone(lg)}
				for range gen {
					if lg, err = s.Forward(Greedy(lg)); err != nil {
						t.Fatal(err)
					}
					out = append(out, slices.Clone(lg))
				}
				return out, s.KVRestored()
			}
			want, _ := run(prompt[:n], false)
			if _, k := run(prompt, true); k != 0 {
				t.Fatalf("the longer prompt restored %d positions from an empty store", k)
			}
			got, k := run(prompt[:n], true)
			for p := range want {
				if !slices.Equal(want[p], got[p]) {
					worst := float32(0)
					for i, v := range want[p] {
						worst = max(worst, max(got[p][i]-v, v-got[p][i]))
					}
					t.Fatalf("step %d after the prompt: the logits are up to %g from the prompt computed whole", p, worst)
				}
			}
			if k != n-2 {
				t.Fatalf("the prompt restored %d of its %d positions, want all but its last two", k, n)
			}
			t.Logf("restored %d of %d; the prompt's logits and %d decode steps' identical", k, n, gen)
		})
	}
}
