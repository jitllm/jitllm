package engine

import (
	"strconv"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestWarmedCodeLeavesTheCardAsFullAsOneOfferAtATime places a model whose
// blocks differ in format on a card too small to hold it, at budgets from a
// sliver under what the whole model charges down to a fraction of it, with the
// CPU listed (a block the card refuses runs there) and not (the blocks page),
// once with every block's forms composed ahead of its offer and once with each
// composed at its own. The card must land the same blocks in the same slots:
// forms composed early may not take room the later blocks' weights would have
// had, as a batch scratch grown to every block's plan at the first offer
// would.
//
// VIOLATION SIGNATURE: a warm pass that grows the card's scratch to the union
// of the blocks' plans before they are placed lands fewer blocks, or fewer
// slots, than the placement that does not warm, and fails "blocks on the
// card"; a gate whose budgets never bind fails "never short of room".
func TestWarmedCodeLeavesTheCardAsFullAsOneOfferAtATime(t *testing.T) {
	const name = "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"
	path := jlmOf(t, testmodels.Path(name))
	probe, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	nl := probe.Cfg.NLayer
	var blocks uint64
	for li := 0; li < nl; li++ {
		n, _ := probe.BlockBytes(li)
		blocks += n
	}
	probe.Close()
	type result struct {
		err           bool
		onCard, slots int
	}
	for _, spec := range testdevices.Specs("cuda:0") {
		place := func(budget uint64, cpu bool, opts ...gpu.Option) (result, uint64) {
			t.Helper()
			ds := spec
			if budget > 0 {
				ds += "=" + strconv.FormatUint(budget, 10)
			}
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff)}, opts...)...)
			if err != nil || g == nil {
				noDevice(t, ds, err)
			}
			defer g.Close()
			devs := []string{spec}
			if cpu {
				devs = append(devs, "cpu")
			}
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			st := testInstance(t, m, 64, WithKVF16(false), WithDevices(devs...))
			defer st.Close()
			perr := st.SetDevice(g)
			return result{perr != nil, st.devCount(), g.Stats().Slots}, g.Budgets()[0].Used
		}
		whole, used := place(0, true)
		if whole.err || whole.onCard != nl {
			t.Fatalf("the unbudgeted card holds %d of %d blocks", whole.onCard, nl)
		}
		avg := blocks / uint64(nl)
		short := false
		for _, b := range []uint64{used - avg/2, used - 3*avg, used * 7 / 10, used * 4 / 10} {
			for _, cpu := range []bool{true, false} {
				warm, _ := place(b, cpu)
				cold, _ := place(b, cpu, gpu.WithoutCodeWarm())
				t.Logf("%s at %d bytes, CPU listed %v: warmed %+v, one offer at a time %+v", spec, b, cpu, warm, cold)
				if warm != cold {
					t.Errorf("%s at %d bytes, CPU listed %v: %d blocks on the card in %d slots (error %v) warmed, %d in %d (error %v) not",
						spec, b, cpu, warm.onCard, warm.slots, warm.err, cold.onCard, cold.slots, cold.err)
				}
				if cold.err || cold.onCard < nl || cold.slots < nl {
					short = true
				}
			}
		}
		if !short {
			t.Fatal("no budget refused a block or paged: the card was never short of room")
		}
	}
}
