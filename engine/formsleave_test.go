package engine

import (
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestFormsLeaveWithTheirBlocks holds a card to keeping the code of the
// blocks that left it and none of their buffers: a card's composed parts'
// instances (Stats.ComposedBytes) exist only while it holds a block or the
// head they serve. Every block and the head placed on a card, then:
//
//   - the upper half moved to the CPU leaves the card fewer composed bytes
//     than it held whole;
//   - every block moved off it, the head following them, leaves it none,
//     while it still keeps every block's code (CodeKeeper);
//   - every block moved back compiles no form (Stats.PartsFormed), makes its
//     parts' buffers again at the move (PartsRefilled) and none at a step
//     (RefilledAtStep), holds no more composed bytes than the first
//     placement did, and reads the tokens and logits it read before.
//
// The two-card arm moves every block and the head from one card to another
// and back: the card left holds no composed bytes while the other runs them.
func TestFormsLeaveWithTheirBlocks(t *testing.T) {
	ran := 0
	for _, name := range []string{"Qwen3-0.6B-Q8_0.gguf", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"} {
		t.Run(name, func(t *testing.T) {
			if _, ok := existingModel(testmodels.Path(name)); !ok {
				testmodels.Missing(t, "MODEL MISSING: %s", name)
			}
			path := jlmOf(t, testmodels.Path(name))
			t.Run("one-card", func(t *testing.T) {
				spec := testdevices.Take(t, 1, "cuda:0")[0]
				formsLeave(t, path, spec, "")
				ran++
			})
			t.Run("two-cards", func(t *testing.T) {
				a, b := moveDevices(t)
				formsLeave(t, path, a, b)
				ran++
			})
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no arm ran")
	}
}

// formsLeave is TestFormsLeaveWithTheirBlocks on card from, its blocks moved
// to the CPU, or to card to where it is set.
func formsLeave(t *testing.T, path, from, to string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	n := m.Cfg.NLayer
	devs := from
	if to != "" {
		devs += "," + to
	}
	g, err := openGPU(t, gpu.WithDevices(devs), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		t.Fatalf("%s: %v", devs, err)
	}
	defer g.Close()
	if to != "" {
		distinctCards(t, g)
	}
	card := func(i int) gpu.Stats { return g.DevStats()[i] }
	ids := m.Vocab.Encode("The river rose every spring until the bridges were islands, and the clerk counted", true)
	const decode = 8
	blocks := map[int]Place{}
	for li := range n {
		blocks[li] = Place{On: from}
	}
	st := testInstance(t, m, len(ids)+decode+8, WithPlacement(Placement{Blocks: blocks, Rest: &Place{On: device.CPU}, Strict: true}))
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatalf("%v (%s)", err, g.Err())
	}
	if st.GPULayers() != n || !st.HeadOnDevice() {
		t.Fatalf("PRECONDITION: %d of %d blocks on %s, head there %v", st.GPULayers(), n, from, st.HeadOnDevice())
	}
	run := func() ([]int32, []float32) {
		t.Helper()
		st.Reset()
		lg, err := st.Prefill(ids)
		if err != nil {
			t.Fatal(err)
		}
		var toks []int32
		for range decode {
			tok := Greedy(lg)
			toks = append(toks, tok)
			if lg, err = st.Forward(tok); err != nil {
				t.Fatal(err)
			}
		}
		return toks, slices.Clone(lg)
	}
	move := func(lo, hi int, dev string) time.Duration {
		t.Helper()
		t0 := time.Now()
		mv, err := st.MoveBlocks(lo, hi, dev)
		took := time.Since(t0)
		if err != nil {
			t.Fatal(err)
		}
		for li := lo; li < hi; li++ {
			if at, onCard := st.DeviceOf(li); onCard == onCPU(dev) || onCard && at != dev {
				t.Fatalf("block %d is on %q after a move to %s (declined %v)", li, at, dev, mv.Declined)
			}
		}
		return took
	}
	wantToks, want := run()
	whole := card(0)
	if whole.ComposedBytes == 0 {
		t.Fatalf("PRECONDITION: %s holds no composed bytes with every block placed", from)
	}

	if to == "" {
		move(n/2, n, device.CPU)
		half := card(0)
		t.Logf("%s: composed %d MiB whole, %d MiB with the upper half on the CPU (arena %d MiB, scratch %d MiB, budget used %d MiB)",
			from, whole.ComposedBytes>>20, half.ComposedBytes>>20, half.ComposedArena>>20, half.ScratchBytes>>20, half.BudgetUsed>>20)
		if half.ComposedBytes >= whole.ComposedBytes {
			t.Errorf("%s holds %d composed bytes with half its blocks gone, %d with every block", from, half.ComposedBytes, whole.ComposedBytes)
		}
		move(n/2, n, from)
	}

	dest := device.CPU
	if to != "" {
		dest = to
	}
	formed := card(0).PartsFormed
	tookOff := move(0, n, dest)
	if st.HeadOnDevice() && to == "" {
		t.Fatalf("the head stayed on %s with every block on the CPU", from)
	}
	// A move between cards frees its source on another goroutine
	// (GPU.RetireMoved).
	gone := card(0)
	for end := time.Now().Add(20 * time.Second); gone.ComposedBytes != 0 && time.Now().Before(end); gone = card(0) {
		time.Sleep(100 * time.Millisecond)
	}
	t.Logf("%s: whole composed %d MiB (arena %d), scratch %d MiB, budget used %d MiB; every block on %s (%v): composed %d bytes (arena %d), scratch %d MiB, budget used %d MiB",
		from, whole.ComposedBytes>>20, whole.ComposedArena>>20, whole.ScratchBytes>>20, whole.BudgetUsed>>20, dest, tookOff,
		gone.ComposedBytes, gone.ComposedArena, gone.ScratchBytes>>20, gone.BudgetUsed>>20)
	if gone.ComposedBytes != 0 {
		t.Errorf("%s holds %d composed bytes (arena %d) with none of the model's blocks or its head", from, gone.ComposedBytes, gone.ComposedArena)
	}
	if to != "" {
		t.Logf("%s holds %d composed MiB running every block", to, card(1).ComposedBytes>>20)
	}
	if k, ok := st.ld.(CodeKeeper); ok {
		for li := range n {
			if !k.Keeps(li, st.planFor(li)) {
				t.Errorf("block %d's code is not kept with every block off %s: %s", li, from, g.CodeWhy(li))
				break
			}
		}
	}

	refilled := card(0).PartsRefilled
	tookBack := move(0, n, from)
	if !st.HeadOnDevice() {
		t.Fatalf("the head did not follow the blocks back to %s", from)
	}
	gotToks, got := run()
	back := card(0)
	t.Logf("%s: every block back from %s in %v: composed %d MiB (arena %d), %d parts refilled at the move, %d at a step, %d forms compiled",
		from, dest, tookBack, back.ComposedBytes>>20, back.ComposedArena>>20, back.PartsRefilled-refilled, back.RefilledAtStep, back.PartsFormed-formed)
	if back.PartsFormed != formed {
		t.Errorf("%d forms compiled again for blocks whose code %s kept", back.PartsFormed-formed, from)
	}
	if back.PartsRefilled == refilled {
		t.Errorf("no part's buffers were made again at the move back to %s", from)
	}
	if back.RefilledAtStep != 0 {
		t.Errorf("%d parts' buffers were made at a step, not at the move", back.RefilledAtStep)
	}
	if back.ComposedBytes > whole.ComposedBytes {
		t.Errorf("%s holds %d composed bytes after the blocks came back, %d before they left", from, back.ComposedBytes, whole.ComposedBytes)
	}
	if !slices.Equal(gotToks, wantToks) {
		t.Errorf("tokens %v after the blocks came back, %v before", gotToks, wantToks)
	}
	if e, _ := nmse32(want, got); !(e < 1e-5) {
		t.Errorf("NMSE %.3e after the blocks came back", e)
	}
}
