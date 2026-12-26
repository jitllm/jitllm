package engine

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// TestAFailedPlacementLeavesTheLedgerFlat makes, on a card whose budget
// holds part of a model, each instance TestEveryModelRunsOnACard makes of a
// model too big for its card, and closes it: one listing the CPU beside the
// card, which takes some blocks; one listing the card alone, which pages
// them and runs two steps; and one listing the card alone under a budget
// below any block, whose placement fails. After each closes the card holds
// nothing charged: one card serves every model in turn, and what one leaves
// the next finds. Each arm counts what it placed, so an arm that placed
// nothing cannot pass for one that gave it back.
func TestAFailedPlacementLeavesTheLedgerFlat(t *testing.T) {
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "synth-deepseek32.gguf"} {
		t.Run(name, func(t *testing.T) {
			src, ok := existingModel(testmodels.Path(name))
			if !ok {
				testmodels.Missing(t, "MODEL MISSING: %s (see docs/testing.md)", testmodels.Path(name))
			}
			m, err := model.Open(jlmOf(t, src))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			var blocks, smallest uint64
			for li := range m.Cfg.NLayer {
				n, _ := m.BlockBytes(li)
				blocks += n
				if smallest == 0 || n < smallest {
					smallest = n
				}
			}
			spec := testdevices.One("cuda:0")
			card := nn.DeviceName(spec)
			open := func(budget uint64) *gpu.GPU {
				g, err := openGPU(t, gpu.WithBudget(sched.Bytes(budget)))
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				return g
			}
			flat := func(g *gpu.GPU, what string) {
				t.Helper()
				if s := g.Stats(); s.BudgetUsed != 0 {
					t.Errorf("%s: the card holds %d bytes charged once its instance closed (KV %d, KV pool %d, recurrent %d, head %d, scratch %d, composed %d, banks %d, rounding %d)",
						what, s.BudgetUsed, s.KVBytes, s.KVPoolBytes, s.RecBytes, s.HeadBytes, s.ScratchBytes, s.ComposedBytes, s.SharedBankBytes, s.RoundingBytes)
				}
			}

			g := open(blocks / 2)
			defer g.Close()
			flat(g, "the card opened")
			st := testInstance(t, m, 16, WithKVF16(false))
			if err := st.SetDeviceLayers(g, -1); err != nil {
				t.Fatalf("with the CPU: placement: %v (%s)", err, g.Err())
			}
			if n := st.GPULayers(); n == 0 || n == m.Cfg.NLayer {
				t.Fatalf("with the CPU under half the model's bytes the card took %d of %d blocks: the arm is not a partial placement", n, m.Cfg.NLayer)
			}
			st.Close()
			flat(g, "with the CPU, some blocks placed")

			st = testInstance(t, m, 16, WithKVF16(false), WithDevices(spec))
			if err := st.SetDevice(g); err != nil {
				t.Fatalf("the card listed alone: %v (%s)", err, g.Err())
			}
			for li := range m.Cfg.NLayer {
				if at := st.WhereIs(li); at == nn.CPU {
					t.Fatalf("the card %s listed alone: block %d runs on the CPU", card, li)
				}
			}
			for i := range 2 {
				if _, err := st.Forward(int32(1 + i)); err != nil {
					t.Fatalf("Forward on the card listed alone: %v (%s)", err, g.Err())
				}
			}
			if s := g.Stats(); s.BudgetUsed == 0 {
				t.Fatal("the card listed alone charged nothing: the arm proved nothing")
			}
			st.Close()
			flat(g, "the card listed alone, paged")

			tight := open(smallest / 2)
			defer tight.Close()
			st = testInstance(t, m, 16, WithKVF16(false), WithDevices(spec))
			err = st.SetDevice(tight)
			st.Close()
			if err == nil {
				t.Fatalf("the card listed alone under %d bytes, below the smallest block's %d, placed the model", smallest/2, smallest)
			}
			t.Logf("under %d bytes the placement failed: %s", smallest/2, firstLine(err))
			flat(tight, "the card listed alone, placement failed")
		})
	}
}

// firstLine is err's text up to 300 bytes.
func firstLine(err error) string {
	s := fmt.Sprint(err)
	if len(s) > 300 {
		return s[:300]
	}
	return s
}
