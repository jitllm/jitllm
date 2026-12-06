package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestEveryListedDeviceComposesEveryBlock holds the CPU device and the card
// to the code half of weights are pages: code is composed for every block on
// every listed device when the instance is made, and stays. With the lower
// half of the blocks on a card and the upper half on the CPU device, each
// device holds every block's code after the instance is made (nn.CodeKeeper),
// a card block moved to the CPU and back and a CPU block moved to the card
// and back ask neither device for a form (Account's Asks), both still hold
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
					place := func(lo int, more ...int) *Instance {
						blocks := map[int]Place{}
						for li := lo; li < n/2; li++ {
							blocks[li] = Place{On: spec}
						}
						for _, li := range more {
							blocks[li] = Place{On: spec}
						}
						st := testInstance(t, m, len(ids)+8, WithPlacement(Placement{Blocks: blocks, Rest: &Place{On: nn.CPU}, Strict: true}))
						if err := st.SetDevice(g); err != nil {
							st.Close()
							t.Fatalf("%v (%s)", err, g.Err())
						}
						if st.GPULayers() != n/2-lo+len(more) {
							st.Close()
							t.Fatalf("%d blocks on the card, placed %d", st.GPULayers(), n/2-lo+len(more))
						}
						return st
					}
					prefill := func(st *Instance) []float32 {
						t.Helper()
						lg, err := st.Prefill(ids)
						if err != nil {
							t.Fatal(err)
						}
						return lg
					}
					ref := place(1)
					want := prefill(ref)
					ref.Close()
					// Block n-1 on the card from the placement, its code formed
					// with its weights: the one moved there runs code formed from
					// its plan alone.
					ref = place(0, n-1)
					wantLast := prefill(ref)
					ref.Close()
					st := place(0)
					defer st.Close()
					held := func(phase string) {
						t.Helper()
						for _, d := range []struct {
							name string
							dev  any
						}{{nn.CPU, st.places[routeLanes]}, {spec, st.ld}} {
							k, ok := d.dev.(nn.CodeKeeper)
							if !ok {
								t.Fatalf("%s: %s keeps no block's code (nn.CodeKeeper)", phase, d.name)
							}
							for li := range n {
								if !k.Keeps(li, st.planFor(li)) {
									at, _ := st.DeviceOf(li)
									t.Fatalf("%s: %s holds no code of block %d (on %s) %s", phase, d.name, li, at, g.CodeWhy(li))
								}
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
					a0, c0 := st.Account(nn.CPU).Asks, st.Account(spec).Asks
					move(0, 1, nn.CPU)
					move(0, 1, spec)
					move(n-1, n, spec)
					gotLast := prefill(st)
					st.Reset()
					move(n-1, n, nn.CPU)
					move(0, 1, nn.CPU)
					asked, cardAsked := st.Account(nn.CPU).Asks-a0, st.Account(spec).Asks-c0
					if asked != 0 || cardAsked != 0 {
						t.Errorf("five moves between the CPU device and %s asked the CPU for %d forms and the card for %d", spec, asked, cardAsked)
					}
					held("after the moves")
					if e, _ := nmse32(wantLast, gotLast); !(e < 1e-5) || Greedy(gotLast) != Greedy(wantLast) {
						t.Fatalf("block %d moved onto the card's code from its plan: NMSE %.3e from the instance placed so, greedy %d against %d", n-1, e, Greedy(gotLast), Greedy(wantLast))
					}
					got := prefill(st)
					e, _ := nmse32(want, got)
					if !(e < 1e-5) || Greedy(got) != Greedy(want) {
						t.Fatalf("block 0 moved onto the CPU's kept code: NMSE %.3e from the instance placed so, greedy %d against %d", e, Greedy(got), Greedy(want))
					}
					t.Logf("%d blocks' code on the CPU device and %s, 5 moves asked them for %d and %d forms; block 0 on the kept code: NMSE %.3e from the instance placed so", n, spec, asked, cardAsked, e)
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no device ran")
	}
}
