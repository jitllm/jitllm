package engine

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAFailedPlacementLeavesTheLedgerFlat makes, on a card whose budget
// holds part of a model, each instance TestEveryModelRunsOnACard makes of a
// model too big for its card, and closes it: one listing the CPU beside the
// card, which takes some blocks; one listing the card alone, which pages
// them and runs two steps; and one listing the card alone under a budget
// below any block, whose placement fails; and, of a mixture, one listing the
// card alone with its experts streamed. After each closes the card holds
// nothing charged: one card serves every model in turn, and what one leaves
// the next finds. Each arm counts what it placed, so an arm that placed
// nothing cannot pass for one that gave it back.
func TestAFailedPlacementLeavesTheLedgerFlat(t *testing.T) {
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "DeepSeek-V2-Lite.Q4_K_M.gguf"} {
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

			// full is what the card charges holding every block, the CPU
			// listed beside it; the budgets below are cut from it.
			wide := open(0)
			defer wide.Close()
			st := testInstance(t, m, 16, WithKVF16(false))
			if err := st.SetDeviceLayers(wide, -1); err != nil {
				t.Fatalf("placement: %v (%s)", err, wide.Err())
			}
			if n := st.GPULayers(); n != m.Cfg.NLayer {
				t.Fatalf("the card took %d of %d blocks with its whole budget", n, m.Cfg.NLayer)
			}
			full := wide.Stats().BudgetUsed
			st.Close()
			flat(wide, "with the CPU, every block placed")
			wide.Close()

			// place makes an instance, the CPU listed or the card alone, on a
			// card budgeted at budget, runs two steps where it placed, and
			// closes it. It returns the blocks on the card and the placement's
			// error.
			place := func(budget uint64, cpu bool) (int, error) {
				g := open(budget)
				defer g.Close()
				opts := []Option{WithKVF16(false)}
				if !cpu {
					opts = append(opts, WithDevices(spec))
				}
				st := testInstance(t, m, 16, opts...)
				var err error
				if cpu {
					err = st.SetDeviceLayers(g, -1)
				} else {
					err = st.SetDevice(g)
				}
				n := st.GPULayers()
				for li := range m.Cfg.NLayer {
					if err == nil && !cpu && st.WhereIs(li) == device.CPU {
						t.Errorf("the card listed alone under %d bytes: block %d runs on the CPU", budget, li)
					}
				}
				if err == nil {
					for i := range 2 {
						if _, err := st.Forward(int32(1 + i)); err != nil {
							t.Errorf("Forward under %d bytes: %v (%s)", budget, err, g.Err())
							break
						}
					}
				}
				st.Close()
				what := fmt.Sprintf("the card listed alone under %d bytes", budget)
				if cpu {
					what = fmt.Sprintf("with the CPU under %d bytes", budget)
				}
				if err != nil {
					what += ", placement failed"
				}
				flat(g, what)
				return n, err
			}
			// The charge beside the blocks shrinks with the budget, so the
			// budget that leaves some blocks off is searched down from half
			// the blocks short of full, a quarter less a try.
			partial := uint64(0)
			for b, try := full-blocks/2, 0; partial == 0 && try < 16; b, try = b*3/4, try+1 {
				if n, err := place(b, true); err == nil && n > 0 && n < m.Cfg.NLayer {
					partial = b
				}
			}
			if partial == 0 {
				t.Fatalf("with the CPU no budget from %d down took some of the %d blocks and not all: no arm was a partial placement", full-blocks/2, m.Cfg.NLayer)
			}
			if _, err := place(partial, false); err != nil {
				t.Errorf("the card listed alone under %d bytes did not page the model: %s", partial, firstLine(err))
			}
			if _, err := place(smallest/2, false); err == nil {
				t.Errorf("the card listed alone under %d bytes, below the smallest block's %d, placed the model", smallest/2, smallest)
			}
			if !m.Cfg.MoE() {
				return
			}
			// A mixture's blocks streamed from the card alone: each block
			// placed widens the card's expert tables, which are made again
			// at every width, and every width they passed through is given
			// back with the instance.
			g, err := openGPU(t, gpu.WithConfig(func(c *gpu.Config) { c.StreamExperts = true }))
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			st = testInstance(t, m, 16, WithKVF16(false), WithDevices(spec))
			if err := st.SetDevice(g); err != nil {
				t.Fatalf("the card listed alone, its experts streamed: %s (%s)", firstLine(err), g.Err())
			}
			if s := g.Stats(); s.StreamBlocks < 2 {
				t.Fatalf("the card listed alone streamed %d blocks: the arm never widened the expert tables", s.StreamBlocks)
			}
			for i := range 2 {
				if _, err := st.Forward(int32(1 + i)); err != nil {
					t.Fatalf("Forward with the experts streamed: %v (%s)", err, g.Err())
				}
			}
			st.Close()
			flat(g, "the card listed alone, its experts streamed")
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
