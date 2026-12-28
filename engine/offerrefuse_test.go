package engine

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestRefusedBlocksCostNothing squeezes a card to a fraction of the model and
// requires two things of the refusals that follow: the tier's count of
// blocks placed is the blocks the instance runs on it (a count above it reads
// as a working card that contributes nothing), and once the card has refused a
// block for room the blocks too big for what is left are declined unread, not
// read to be refused the same way.
//
// VIOLATION SIGNATURE. With devTier.knownNoRoom returning false the second
// check fails at every budget: every block is read to be offered.
func TestRefusedBlocksCostNothing(t *testing.T) {
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "qwen35/Qwen3.5-4B-Q4_K_M.gguf"} {
		t.Run(name, func(t *testing.T) {
			p := jlmOf(t, testmodels.Path(name))
			m, err := model.Open(p)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { m.Close() })
			ids := m.Vocab.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", 20), true)[:16]
			n := m.Cfg.NLayer
			for _, div := range []uint64{8, 4, 2} {
				budget := m.WeightBytes() / div
				// No ragged step runs here, so none is stated: the tier forms no per-row head
				// (gpu.Config.StepRows), which openGPU would otherwise reserve at the
				// server's width out of a budget this small.
				g, err := openGPU(t, relocOpts(gpu.WithBudget(sched.Bytes(budget)),
					gpu.WithConfig(func(c *gpu.Config) { c.StepRows = 0 }))...)
				if err != nil || g == nil {
					noDevice(t, "device", err)
				}
				st := testInstance(t, m, relocMaxSeq, WithKVPrewarm(false))
				if err := st.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				on, read := st.GPULayers(), st.OffersRead()
				if on == 0 || on == n {
					t.Fatalf("budget 1/%d: the card took %d of %d blocks (%q): nothing was refused", div, on, n, g.Err())
				}
				copied, _ := g.HostSourced()
				resident := g.Bytes()
				for _, id := range ids {
					if _, err := st.Forward(id); err != nil {
						t.Fatal(err)
					}
				}
				placed := 0
				for _, p := range g.Placed() {
					placed += p
				}
				t.Logf("budget 1/%d of the weights: the card took %d of %d blocks, %d blocks read to be offered, "+
					"%d bytes copied, %d resident; %d placed by the tier and %d run on it after the tokens",
					div, on, n, read, copied, resident, placed, st.GPULayers())
				if placed != st.GPULayers() {
					t.Errorf("budget 1/%d: the tier reports %d blocks placed and the instance runs %d on the card", div, placed, st.GPULayers())
				}
				if read > on+(n-on)/2 {
					t.Errorf("budget 1/%d: %d blocks read from the container to be offered to a card that took %d of %d: "+
						"blocks refused for room were read before being refused", div, read, on, n)
				}
				st.Close()
				g.Close()
			}
		})
	}
}
