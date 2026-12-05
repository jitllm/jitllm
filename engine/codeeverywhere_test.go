package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestEveryListedDeviceComposesEveryBlock holds the CPU device to the code
// half of weights are pages: code is composed for every block on every
// listed device when the instance is made, and stays. With the lower half
// of the blocks on a card and the upper half on the CPU device, the CPU
// device holds every block's code after the instance is made (nn.CodeKeeper),
// a card block moved to the CPU and back and a CPU block moved to the card
// and back ask the CPU device for no form (Account's Asks), it still holds
// every block's code after them, and a prompt with block 0 moved onto the
// CPU's kept code reads the logits an instance placed that way from the
// start reads.
func TestEveryListedDeviceComposesEveryBlock(t *testing.T) {
	ran := 0
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "qwen35/Qwen3.5-0.8B-Q4_K_M.gguf"} {
		t.Run(name, func(t *testing.T) {
			path, ok := existingModel(testmodels.Path(name))
			if !ok {
				testmodels.Missing(t, "MODEL MISSING: %s", name)
			}
			m, err := model.Open(jlmOf(t, path))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			n := m.Cfg.NLayer
			ids := m.Vocab.Encode("The river rose every spring until the bridges were islands, and the clerk counted", true)
			for _, spec := range stepDevices() {
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
					if err != nil || g == nil {
						t.Skipf("%s: not present", spec)
					}
					defer g.Close()
					ran++
					place := func(lo int) *Instance {
						blocks := map[int]Place{}
						for li := lo; li < n/2; li++ {
							blocks[li] = Place{On: spec}
						}
						st := testInstance(t, m, len(ids)+8, WithPlacement(Placement{Blocks: blocks, Rest: &Place{On: nn.CPU}, Strict: true}))
						if err := st.SetDevice(g); err != nil {
							st.Close()
							t.Fatalf("%v (%s)", err, g.Err())
						}
						if st.GPULayers() != n/2-lo {
							st.Close()
							t.Fatalf("%d blocks on the card, placed %d", st.GPULayers(), n/2-lo)
						}
						return st
					}
					ref := place(1)
					want, err := ref.Prefill(ids)
					ref.Close()
					if err != nil {
						t.Fatal(err)
					}
					st := place(0)
					defer st.Close()
					held := func(phase string) {
						t.Helper()
						cpu, ok := st.places[routeLanes].(nn.CodeKeeper)
						if !ok {
							t.Fatalf("%s: the CPU device keeps no block's code (nn.CodeKeeper)", phase)
						}
						for li := range n {
							if !cpu.Keeps(li, st.planFor(li)) {
								at, _ := st.DeviceOf(li)
								t.Fatalf("%s: the CPU device holds no code of block %d (on %s)", phase, li, at)
							}
						}
					}
					held("the instance made")
					move := func(lo, hi int, to string) {
						t.Helper()
						mv, err := st.MoveBlocks(lo, hi, to)
						if err != nil {
							t.Fatal(err)
						}
						for li := lo; li < hi; li++ {
							// A block on the CPU device is held by no card.
							if at, onCard := st.DeviceOf(li); onCard == onCPU(to) || onCard && at != to {
								t.Fatalf("block %d is on %q after a move to %s (declined %v)", li, at, to, mv.Declined)
							}
						}
					}
					a0 := st.Account(nn.CPU).Asks
					move(0, 1, nn.CPU)
					move(0, 1, spec)
					move(n-1, n, spec)
					move(n-1, n, nn.CPU)
					move(0, 1, nn.CPU)
					asked := st.Account(nn.CPU).Asks - a0
					if asked != 0 {
						t.Errorf("five moves to and from the CPU device asked it for %d forms", asked)
					}
					held("after the moves")
					got, err := st.Prefill(ids)
					if err != nil {
						t.Fatal(err)
					}
					e, _ := nmse32(want, got)
					if !(e < 1e-5) || Greedy(got) != Greedy(want) {
						t.Fatalf("block 0 moved onto the CPU's kept code: NMSE %.3e from the instance placed so, greedy %d against %d", e, Greedy(got), Greedy(want))
					}
					t.Logf("%d blocks' code on the CPU device, 5 moves asked it for %d forms; block 0 on the kept code: NMSE %.3e from the instance placed so", n, asked, e)
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no device ran")
	}
}
