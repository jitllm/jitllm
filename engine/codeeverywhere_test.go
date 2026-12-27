package engine

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestEveryListedDeviceComposesEveryBlock holds the CPU device and the card
// to the code half of weights are pages: code is composed for every block on
// every listed device when the instance is made, and stays. On every
// relocation model:
//
//   - With the lower half of the blocks on a card and the upper half on the
//     CPU device, each device holds every block's code after the instance is
//     made (Keeps), a card block moved to the CPU and back and a CPU
//     block moved to the card and back ask neither device for a form
//     (Account's Asks), both still hold every block's code after them, and
//     the blocks moved read the logits an instance placed that way from the
//     start reads. The card's reserved width and head are the ones an
//     instance with one block fewer there has.
//   - With block 0 alone on the card, blocks 1 and n-1 (other kinds, on a
//     hybrid) moved onto it, then every block moved off the card, the head
//     on the CPU, and block 1 moved back, ask for nothing, and read the
//     logits of the instances placed so.
//   - A plan the card's code was not formed at (another history type of an
//     attending block off the card) is not one the card keeps.
//   - The code holds no buffers on a card that holds none of its blocks
//     (codekeep.go): the card's composed bytes are what the card composing
//     no code from plans holds. What composing it charged (Stats.CodeBytes)
//     is the scratch it built, a set of another geometry's.
//
// Both arms are opened at the budget the first device's card gave it: a
// default budget is a share of the card's free memory when the device opens,
// which drifts between two opens in a long run, and an optional part (the
// rows' walks) fits in the arm with the larger share and not in the other.
// codeKeeper is a device that keeps a block's code when the block leaves it,
// so a block coming back runs on what was composed at the instance: Keeps
// says the code it holds for block li is plan p's.
type codeKeeper interface {
	Keeps(li int, p *device.LayerPlan) bool
}

func TestEveryListedDeviceComposesEveryBlock(t *testing.T) {
	ran := 0
	for _, name := range append([]string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf"}, relocModels()...) {
		t.Run(name, func(t *testing.T) {
			if _, ok := existingModel(testmodels.Path(name)); !ok {
				testmodels.Missing(t, "MODEL MISSING: %s", name)
			}
			m, err := model.Open(jlmOf(t, testmodels.Path(name)))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			n := m.Cfg.NLayer
			if n < 2 {
				t.Fatalf("%d blocks: the gate moves two", n)
			}
			ids := m.Vocab.Encode("The river rose every spring until the bridges were islands, and the clerk counted", true)
			for _, spec := range stepDevices() {
				t.Run(spec, func(t *testing.T) {
					open := func(opts ...gpu.Option) *gpu.GPU {
						t.Helper()
						g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, opts...)...)
						if err != nil || g == nil {
							t.Skipf("%s: not present", spec)
						}
						return g
					}
					g := open()
					defer g.Close()
					room := gpu.WithBudget(sched.Bytes(g.Budgets()[0].Limit))
					ran++
					lower := make([]int, n/2)
					for i := range lower {
						lower[i] = i
					}
					place := func(g *gpu.GPU, headCPU bool, on ...int) *Instance {
						t.Helper()
						blocks := map[int]Place{}
						for _, li := range on {
							blocks[li] = Place{On: spec}
						}
						pl := Placement{Blocks: blocks, Rest: &Place{On: device.CPU}, Strict: true}
						if headCPU {
							pl.Head = &Place{On: device.CPU}
						}
						st := testInstance(t, m, len(ids)+8, WithPlacement(pl))
						if err := st.SetDevice(g); err != nil {
							st.Close()
							t.Fatalf("%v (%s)", err, g.Err())
						}
						if st.GPULayers() != len(blocks) {
							st.Close()
							t.Fatalf("%d blocks on the card, placed %d", st.GPULayers(), len(blocks))
						}
						return st
					}
					prefill := func(st *Instance) []float32 {
						t.Helper()
						lg, err := st.Prefill(ids)
						if err != nil {
							t.Fatal(err)
						}
						// The instance's own buffer, which its next call writes.
						return slices.Clone(lg)
					}
					same := func(what string, want, got []float32) {
						t.Helper()
						if e, _ := nmse32(want, got); !(e < 1e-5) || Greedy(got) != Greedy(want) {
							t.Fatalf("%s: NMSE %.3e from the instance placed so, greedy %d against %d", what, e, Greedy(got), Greedy(want))
						}
					}
					held := func(st *Instance, phase string) {
						t.Helper()
						for _, d := range []struct {
							name string
							dev  any
						}{{device.CPU, st.places[routeLanes]}, {spec, st.ld}} {
							k, ok := d.dev.(codeKeeper)
							if !ok {
								t.Fatalf("%s: %s keeps no block's code (Keeps)", phase, d.name)
							}
							for li := range n {
								if !k.Keeps(li, st.planFor(li)) {
									at, _ := st.DeviceOf(li)
									t.Fatalf("%s: %s holds no code of block %d (on %s) %s", phase, d.name, li, at, g.CodeWhy(li))
								}
							}
						}
					}
					move := func(st *Instance, li int, to string) {
						t.Helper()
						mv, err := st.MoveBlocks(li, li+1, to)
						if err != nil {
							t.Fatal(err)
						}
						// A block on the CPU device is held by no card.
						if at, onCard := st.DeviceOf(li); onCard == onCPU(to) || onCard && at != to {
							t.Fatalf("block %d is on %q after a move to %s (declined %v)", li, at, to, mv.Declined)
						}
					}
					asks := func(st *Instance) [2]int64 { return [2]int64{st.Account(device.CPU).Asks, st.Account(spec).Asks} }
					noAsks := func(st *Instance, from [2]int64, what string) {
						t.Helper()
						if d := asks(st); d != from {
							t.Errorf("%s asked the CPU for %d forms and %s for %d, the last %s", what, d[0]-from[0], spec, d[1]-from[1], g.Stats().AskedLast)
						}
					}
					card := func(g *gpu.GPU) gpu.Stats { return g.DevStats()[0] }
					where := func(s gpu.Stats) string {
						return fmt.Sprintf("used %d: scratch %d, composed %d (arena %d, optional %d), head %d, row logits %d, KV pool %d, rounding %d; %d allocated, %d parts refilled at the placement and %d at a step, %d formed, %d kept, %d walks withheld",
							s.BudgetUsed, s.ScratchBytes, s.ComposedBytes, s.ComposedArena, s.OptionalBytes, s.HeadBytes, s.RowLogitsBytes,
							s.KVPoolBytes, s.RoundingBytes, s.Allocated, s.PartsRefilled, s.RefilledAtStep, s.PartsFormed, s.FormsKept, s.RowWalksWithheld)
					}

					// The lower half on the card, against the card composing no
					// code from plans. Where block 0 is all of it, the moves
					// empty the card and the head, which follows the blocks
					// (MoveBlocks) and is no block, stays on the CPU.
					headCPU := len(lower) == 1
					g0 := open(room, gpu.WithConfig(func(c *gpu.Config) { c.PlacedCode = true }))
					st := place(g0, headCPU, lower...)
					bare := card(g0)
					wantRows, wantHead := bare.ReservedRows, st.HeadOnDevice()
					st.Close()
					g0.Close()
					ref := place(g, headCPU, lower[1:]...)
					want := prefill(ref)
					ref.Close()
					// Block n-1 on the card from the placement, its code formed
					// with its weights: the one moved there runs code formed from
					// its plan alone.
					ref = place(g, headCPU, append(slices.Clone(lower), n-1)...)
					wantLast := prefill(ref)
					ref.Close()
					st = place(g, headCPU, lower...)
					made := card(g)
					if made.ReservedRows != wantRows || st.HeadOnDevice() != wantHead {
						t.Errorf("the card's reserved width %d and head %v after the instance is made, where it composing no code from plans has %d and %v",
							made.ReservedRows, st.HeadOnDevice(), wantRows, wantHead)
					}
					held(st, "the instance made")
					a0 := asks(st)
					move(st, 0, device.CPU)
					move(st, 0, spec)
					move(st, n-1, spec)
					gotLast := prefill(st)
					st.Reset()
					move(st, n-1, device.CPU)
					move(st, 0, device.CPU)
					noAsks(st, a0, "five moves between the CPU device and the card")
					held(st, "after the moves")
					same("block n-1 moved onto the card's code from its plan", wantLast, gotLast)
					same("block 0 moved onto the CPU's kept code", want, prefill(st))
					code := made.CodeBytes
					t.Logf("%d blocks' code on the CPU device and %s; the card's: %d bytes for %d blocks it does not hold (%d a block); budget used %d, %d composing no code from plans",
						n, spec, code, n-len(lower), code/uint64(n-len(lower)), made.BudgetUsed, bare.BudgetUsed)
					st.Close()

					// Block 0 alone on the card, the head on the CPU.
					on := []int{0, 1, n - 1}
					on = slices.Compact(on)
					ref = place(g, true, on...)
					wantMoved := prefill(ref)
					ref.Close()
					ref = place(g, true, 1)
					wantBack := prefill(ref)
					ref.Close()
					st = place(g, true, 0)
					held(st, "block 0 alone on the card")
					// A plan at another history type is formed at another key:
					// the last block off the card with a history and no recurrent state
					// (a block placed is formed at every type its sessions hold).
					kb := -1
					for li := 1; li < n; li++ {
						if !st.planFor(li).Recurrent.Keeps() {
							kb = li
						}
					}
					if kb < 0 {
						t.Logf("no block attends without a recurrent state: no history type to change")
					} else {
						p := *st.planFor(kb)
						q := *p.Spec
						q.F32, q.KVRow, q.KVBF16 = !q.F32, 0, false
						p.Spec = &q
						if k := st.ld.(codeKeeper); k.Keeps(kb, &p) {
							t.Errorf("%s keeps block %d's code at a history type nothing formed it at", spec, kb)
						}
					}
					a0 = asks(st)
					for _, li := range on[1:] {
						move(st, li, spec)
					}
					gotMoved := prefill(st)
					st.Reset()
					for _, li := range on {
						move(st, li, device.CPU)
					}
					if st.GPULayers() != 0 {
						t.Fatalf("%d blocks on the card after every block moved off it", st.GPULayers())
					}
					held(st, "the card emptied")
					move(st, 1, spec)
					gotBack := prefill(st)
					noAsks(st, a0, "blocks moved onto a card holding another kind, off it and back")
					held(st, "a block back on the emptied card")
					same("blocks moved onto the card holding block 0", wantMoved, gotMoved)
					same("block 1 moved back onto the emptied card", wantBack, gotBack)
					if r := g.Stats().CodeReformed; r != 0 {
						for li := range n {
							if why := g.CodeWhy(li); why != "" {
								t.Logf("block %d: %s", li, why)
							}
						}
						t.Errorf("%d parts formed from plans were formed again at their blocks' placement", r)
					}
					st.Close()

					// The code formed from plans holds no buffers: the card's
					// composed bytes are the card's composing none.
					if made.ComposedBytes != bare.ComposedBytes {
						t.Errorf("%s holds %d composed bytes with code formed from plans, %d composing none (code charged %d)\n\tfrom plans:  %s\n\tcomposing none: %s",
							spec, made.ComposedBytes, bare.ComposedBytes, code, where(made), where(bare))
					}
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no device ran")
	}
}
