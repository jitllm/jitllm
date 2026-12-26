package engine

import (
	"fmt"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// reofferN positions run in each re-offer arm, the room coming back before
// position reofferRaise: inside the card's first page (relocPage), so no
// history growth moves a block and every block the card takes is a re-offer.
const reofferN, reofferRaise = 48, 16

// reofferRun forwards ids on st and keeps every position's logits.
func reofferRun(t *testing.T, st *Instance, ids []int32, at int, room func()) [][]float32 {
	t.Helper()
	var out [][]float32
	for i, id := range ids {
		if i == at {
			room()
		}
		lg, err := st.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, append([]float32(nil), lg...))
	}
	return out
}

// reofferCoherent holds every position of got to ref, the same ids on a card
// that took every block at its attach.
func reofferCoherent(t *testing.T, ref, got [][]float32) {
	t.Helper()
	worst := 0.0
	for i := range ref {
		d, ok := coherentWithTheHost(ref[i], got[i])
		if !ok {
			t.Fatalf("position %d: NMSE %.3e against the unsqueezed run, argmax %d against %d",
				i, d, argmaxID(got[i]), argmaxID(ref[i]))
		}
		worst = max(worst, d)
	}
	t.Logf("every position coherent with the unsqueezed run: worst NMSE %.3e", worst)
}

// TestDeclinedBlocksAreOfferedAgain attaches an instance to a card squeezed
// below the model, so the card declines blocks for room, then gives the card
// room back two ways -- its budget raised, and another model holding part of
// the card closed (one pool, gpu.WithPoolRegistry) -- and requires every
// block on the card by the end, each a re-offer (Reoffers) and none a
// relocation, with every position coherent with a run whose card took every
// block at its attach.
//
// VIOLATION SIGNATURE. Each arm's reoffer=false subtest: the blocks the
// attach declined stay on the CPU after the room comes back. Mutating
// GPU.RoomGen to leave out Pool.gen makes the card-freed reoffer=true arm
// fail the same way: another tier's bytes coming back is no report on this
// one.
func TestDeclinedBlocksAreOfferedAgain(t *testing.T) {
	m, ids, used := relocationModel(t)
	ids = ids[:reofferN]
	n := m.Cfg.NLayer
	whole := used + 8<<20
	blk, _ := m.BlockBytes(n - 1)
	inst := []Option{WithKVPrewarm(false)}

	g := relocTier(t, used)
	rs := testInstance(t, m, relocMaxSeq, inst...)
	rs.SetDevice(g)
	if rs.GPULayers() != n {
		t.Fatalf("the unsqueezed card placed %d of %d blocks: %q", rs.GPULayers(), n, g.Err())
	}
	ref := reofferRun(t, rs, ids, -1, nil)
	rs.Close()
	g.Close()

	// attach places st on g and requires the card to have left blocks on the
	// CPU for room, each owed it where re-offer is on: the configuration under
	// test.
	attach := func(t *testing.T, st *Instance, g *gpu.GPU, reoffer bool) int {
		t.Helper()
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		on := st.GPULayers()
		if on == 0 || on == n {
			t.Fatalf("the squeezed attach placed %d of %d blocks (%v, %q): the arm leaves nothing to offer again",
				on, n, st.DeviceDeclines(), g.Err())
		}
		owed := 0
		for li := range st.declinedAt {
			if st.declinedAt[li] {
				owed++
			}
		}
		if want := map[bool]int{true: n - on, false: 0}[reoffer]; owed != want {
			t.Fatalf("the attach placed %d of %d blocks and owes the card %d, not %d (%v, %q)",
				on, n, owed, want, st.DeviceDeclines(), g.Err())
		}
		t.Logf("the attach placed %d of %d blocks, %d owed: %d declined, %q", on, n, owed, len(st.DeviceDeclines()), g.Err())
		return on
	}
	// check is the end of an arm: every block back with re-offer on, the
	// attach's placement kept with it off, and coherence either way.
	check := func(t *testing.T, st *Instance, on, before int, reoffer bool, out [][]float32, g *gpu.GPU) {
		t.Helper()
		if before != on {
			t.Fatalf("%d of %d blocks placed before the room came back, %d at the attach: a block came back "+
				"with no room report", before, n, on)
		}
		if st.Relocations() != 0 {
			t.Fatalf("%d relocation(s): the arm moved a block for history, not for the room it was given", st.Relocations())
		}
		if reoffer && (st.GPULayers() != n || st.Reoffers() != n-on) {
			t.Fatalf("after the room came back: %d of %d blocks placed, %d re-offered of the %d declined (%q)",
				st.GPULayers(), n, st.Reoffers(), n-on, g.Err())
		}
		if !reoffer && (st.GPULayers() != on || st.Reoffers() != 0) {
			t.Fatalf("WithReoffer(false): %d of %d blocks placed, %d re-offered, where the attach placed %d",
				st.GPULayers(), n, st.Reoffers(), on)
		}
		t.Logf("%d of %d blocks placed at the end, %d re-offered", st.GPULayers(), n, st.Reoffers())
		reofferCoherent(t, ref, out)
	}

	for _, reoffer := range []bool{true, false} {
		t.Run(fmt.Sprintf("budget-raised/reoffer=%v", reoffer), func(t *testing.T) {
			g, err := openGPU(t, relocOpts(gpu.WithBudget(sched.Bytes(used-4*blk)))...)
			if err != nil || g == nil {
				noDevice(t, "device", err)
			}
			defer g.Close()
			st := testInstance(t, m, relocMaxSeq, append(inst, WithReoffer(reoffer))...)
			defer st.Close()
			on := attach(t, st, g, reoffer)
			before := -1
			out := reofferRun(t, st, ids, reofferRaise, func() {
				before = st.GPULayers()
				if _, err := g.SetBudget(whole); err != nil {
					t.Fatal(err)
				}
			})
			check(t, st, on, before, reoffer, out, g)
		})
	}

	for _, reoffer := range []bool{true, false} {
		t.Run(fmt.Sprintf("card-freed/reoffer=%v", reoffer), func(t *testing.T) {
			// The first tier to open the card sizes its pool: whole, which
			// holds this model and no more.
			reg := gpu.NewPoolRegistry()
			ga, err := openGPU(t, relocOpts(gpu.WithBudget(sched.Bytes(whole)), gpu.WithPoolRegistry(reg))...)
			if err != nil || ga == nil {
				noDevice(t, "device", err)
			}
			defer ga.Close()
			gb, err := openGPU(t, relocOpts(gpu.WithBudget(sched.Bytes(whole)), gpu.WithPoolRegistry(reg))...)
			if err != nil {
				t.Fatal(err)
			}
			// A second model on the card: the same container opened again,
			// four of its blocks on the card.
			mb, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")))
			if err != nil {
				t.Fatal(err)
			}
			sb := testInstance(t, mb, 64, inst...)
			freed := false
			free := func() {
				if !freed {
					freed = true
					sb.Close()
					gb.Close()
					mb.Close()
				}
			}
			defer free()
			if err := sb.SetDeviceLayers(gb, 4); err != nil {
				t.Fatal(err)
			}
			if sb.GPULayers() != 4 {
				t.Fatalf("the second model placed %d blocks, not 4: %q", sb.GPULayers(), gb.Err())
			}
			st := testInstance(t, m, relocMaxSeq, append(inst, WithReoffer(reoffer))...)
			defer st.Close()
			on := attach(t, st, ga, reoffer)
			before := -1
			out := reofferRun(t, st, ids, reofferRaise, func() {
				before = st.GPULayers()
				free()
			})
			check(t, st, on, before, reoffer, out, ga)
		})
	}
}

// TestASmallerOwedBlockTakesPartialRoom: blocks differ in size (a hybrid's
// linear blocks beside its attention blocks), and room that comes back short
// of the lowest block the card owes may still hold a smaller one above it.
// The attach is squeezed until the card owes a block smaller than the lowest
// it owes -- in its weights, which the re-offer orders by, and in what it
// takes on the card with its history, measured as it leaves an unsqueezed
// card -- the budget then rises in steps narrower than the difference, a
// token after each, until a block above the lowest owed one is placed while
// that one is still owed -- and the rest of the room then brings every block
// back, every position coherent with an unsqueezed run.
//
// VIOLATION SIGNATURE. reclaim stopping at its first refusal (break for the
// two continues): no block above the lowest owed one is placed before it, and
// the steps end with the gate's "never placed out of order".
func TestASmallerOwedBlockTakesPartialRoom(t *testing.T) {
	p, ok := existingModel(testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf"))
	if !ok {
		testmodels.Missing(t, "%s", "MODEL MISSING: "+testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")+
			" (set JITLLM_MODELS to the model directory) -- RULE 11")
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	n := m.Cfg.NLayer
	size := make([]uint64, n)
	var widest uint64
	for li := range size {
		size[li], _ = m.BlockBytes(li)
		widest = max(widest, size[li])
	}
	ids := m.Vocab.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", 200), true)[:reofferN*4]
	inst := []Option{WithKVPrewarm(false)}

	// One card at its own page: at the relocation gates' (relocPage) an
	// attention block's first pages take most of the difference in the
	// blocks' weights.
	card := func(o ...gpu.Option) []gpu.Option {
		return append([]gpu.Option{gpu.WithDevices("gpu:0"), gpu.WithDeviceTune(gpu.TuneOff)}, o...)
	}
	probe, err := openGPU(t, card()...)
	if err != nil || probe == nil {
		noDevice(t, "device", err)
	}
	rs := testInstance(t, m, relocMaxSeq, inst...)
	rs.SetDevice(probe)
	if rs.GPULayers() != n {
		t.Fatalf("the unsqueezed card placed %d of %d blocks: %q", rs.GPULayers(), n, probe.Err())
	}
	ref := reofferRun(t, rs, ids, -1, nil)
	used := placedBytes(probe)
	// What each block takes on the card, its history and state with it, as
	// it leaves and comes back: an attention block's pages beside a linear
	// block's recurrent pair can outweigh the difference in their weights.
	need := make([]uint64, n)
	on, _ := probe.DeviceOf(0)
	for li := range need {
		before := probe.Bytes()
		if _, err := rs.MoveBlocks(li, li+1, device.CPU); err != nil {
			t.Fatal(err)
		}
		need[li] = sat(before, probe.Bytes())
		if _, err := rs.MoveBlocks(li, li+1, on); err != nil {
			t.Fatal(err)
		}
	}
	rs.Close()
	probe.Close()

	// The squeeze: the first that leaves the card owing a block smaller than
	// the lowest it owes, above it.
	var g *gpu.GPU
	var st *Instance
	low, small := -1, -1
	for k := uint64(1); k <= 6 && small < 0; k++ {
		g, err = openGPU(t, card(gpu.WithBudget(sched.Bytes(used-k*widest)))...)
		if err != nil || g == nil {
			noDevice(t, "device", err)
		}
		st = testInstance(t, m, relocMaxSeq, inst...)
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		low = -1
		for li := 0; li < n; li++ {
			switch {
			case st.devAt(li):
			case low < 0:
				low = li
			case need[li] < need[low] && size[li] < size[low] && (small < 0 || need[li] < need[small]):
				small = li
			}
		}
		t.Logf("squeeze of %d blocks: %d of %d placed, lowest owed %d (%d bytes, %d on the card), smaller owed above it %d",
			k, st.GPULayers(), n, low, size[max(low, 0)], need[max(low, 0)], small)
		if small < 0 {
			st.Close()
			g.Close()
		}
	}
	if small < 0 {
		t.Fatalf("no squeeze left the card owing a block smaller than the lowest it owes: the gate tests nothing")
	}
	defer g.Close()
	defer st.Close()
	if st.Reoffers() != 0 {
		t.Fatalf("%d re-offer(s) before any room came back", st.Reoffers())
	}
	step := max(min(need[low]-need[small], size[low]-size[small])/4, 64<<10)
	// The rows' walks formed in the room the blocks left, and give it to the
	// first block that asks (Stats.OptionalBytes): the budget leaves them
	// out, so the room that comes back is the steps'.
	budget := g.Budgets()[0].Limit - g.Stats().OptionalBytes
	if _, err := g.SetBudget(budget); err != nil {
		t.Fatal(err)
	}
	if b := g.Stats().OptionalBytes; b != 0 || st.devAt(low) {
		t.Fatalf("the budget less the walks left %d bytes of them, block %d placed %v", b, low, st.devAt(low))
	}
	var out [][]float32
	ahead, why := false, ""
	for i, id := range ids {
		if !ahead && i > 0 {
			budget += step
		}
		if ahead && budget < used+8<<20 {
			budget = used + 8<<20
		}
		if _, err := g.SetBudget(budget); err != nil {
			t.Fatal(err)
		}
		lg, err := st.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, append([]float32(nil), lg...))
		if !ahead && !st.devAt(low) {
			for li := low + 1; li < n; li++ {
				if st.devAt(li) && need[li] < need[low] {
					ahead = true
					t.Logf("position %d, budget %d: block %d (%d bytes on the card) placed while block %d (%d bytes) is owed",
						i, budget, li, need[li], low, need[low])
					break
				}
			}
		}
		if ahead && st.GPULayers() == n {
			ref = ref[:len(out)]
			break
		}
		if !ahead && st.devAt(low) {
			t.Fatalf("position %d, budget %d: block %d came back before any smaller block above it: the steps "+
				"never placed out of order (step %d bytes; %d used, the last refusal %q)", i, budget, low, step, g.Bytes(), why)
		}
		why = g.Err()
	}
	if !ahead || st.GPULayers() != n {
		t.Fatalf("%d of %d blocks placed, out of order %v (%q)", st.GPULayers(), n, ahead, g.Err())
	}
	if st.Relocations() != 0 {
		t.Fatalf("%d relocation(s): a block moved for history", st.Relocations())
	}
	t.Logf("%d of %d blocks back, %d re-offered", st.GPULayers(), n, st.Reoffers())
	reofferCoherent(t, ref, out)
}

// TestAnOwedBlockIsOfferedByWhatItTakes: re-offer orders the blocks a card
// owes by what each asks of the card (gpu.GPU.RoomAsked: its weights, its
// history pages or recurrent pair, its norms), not by its weights. At a
// card page that makes an attention block's first history page outweigh the
// difference in the blocks' weights, Qwen3.5's attention block asks more
// than a linear block with heavier weights. The squeeze leaves the card
// owing such an attention block and, above it, such a linear block; room
// coming back a step at a time places the linear block while the attention
// block is still owed, and every block by the end, every position coherent
// with an unsqueezed card. Against re-offer by weights, the refused attention
// block stops every offer of a heavier block until the next report, so the
// attention block always comes back first.
func TestAnOwedBlockIsOfferedByWhatItTakes(t *testing.T) {
	p, ok := existingModel(testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf"))
	if !ok {
		testmodels.Missing(t, "%s", "MODEL MISSING: "+testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")+
			" (set JITLLM_MODELS to the model directory) -- RULE 11")
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const page = 4096
	n := m.Cfg.NLayer
	size := make([]uint64, n)
	var widest uint64
	for li := range size {
		size[li], _ = m.BlockBytes(li)
		widest = max(widest, size[li])
	}
	ids := m.Vocab.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", 200), true)[:reofferN*4]
	inst := []Option{WithKVPrewarm(false)}
	card := func(o ...gpu.Option) []gpu.Option {
		return append([]gpu.Option{gpu.WithDevices("gpu:0"), gpu.WithDeviceTune(gpu.TuneOff),
			gpu.WithConfig(func(c *gpu.Config) { c.KVPage = page })}, o...)
	}
	probe, err := openGPU(t, card()...)
	if err != nil || probe == nil {
		noDevice(t, "device", err)
	}
	rs := testInstance(t, m, page, inst...)
	rs.SetDevice(probe)
	if rs.GPULayers() != n {
		t.Fatalf("the unsqueezed card placed %d of %d blocks: %q", rs.GPULayers(), n, probe.Err())
	}
	ref := reofferRun(t, rs, ids, -1, nil)
	used := placedBytes(probe)
	rs.Close()
	probe.Close()

	var g *gpu.GPU
	var st *Instance
	ask := make([]uint64, n)
	low, heavy := -1, -1
	for k := uint64(1); k <= 8 && heavy < 0; k++ {
		g, err = openGPU(t, card(gpu.WithBudget(sched.Bytes(used-k*widest)))...)
		if err != nil || g == nil {
			noDevice(t, "device", err)
		}
		st = testInstance(t, m, page, inst...)
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		for li := range ask {
			ask[li], _ = g.RoomAsked(li)
		}
		low = -1
		for li := 0; li < n; li++ {
			switch {
			case st.devAt(li):
			case low < 0:
				low = li
			case ask[li] < ask[low] && size[li] >= size[low] && (heavy < 0 || ask[li] < ask[heavy]):
				heavy = li
			}
		}
		t.Logf("squeeze of %d blocks: %d of %d placed, lowest owed %d (%d bytes, asks %d), heavier owed above it asking less: %d",
			k, st.GPULayers(), n, low, size[max(low, 0)], ask[max(low, 0)], heavy)
		if heavy < 0 {
			st.Close()
			g.Close()
		}
	}
	if heavy < 0 {
		t.Fatalf("no squeeze left the card owing a block heavier than the lowest it owes that asks less: the gate tests nothing")
	}
	defer g.Close()
	defer st.Close()
	t.Logf("block %d: %d bytes of weights, asks %d; block %d: %d bytes, asks %d",
		low, size[low], ask[low], heavy, size[heavy], ask[heavy])
	step := max((ask[low]-ask[heavy])/4, 64<<10)
	budget := g.Budgets()[0].Limit - g.Stats().OptionalBytes
	if _, err := g.SetBudget(budget); err != nil {
		t.Fatal(err)
	}
	var out [][]float32
	ahead := false
	for i, id := range ids {
		if !ahead && i > 0 {
			budget += step
		}
		if ahead && budget < used+8<<20 {
			budget = used + 8<<20
		}
		if _, err := g.SetBudget(budget); err != nil {
			t.Fatal(err)
		}
		lg, err := st.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, append([]float32(nil), lg...))
		if !ahead && st.devAt(low) {
			t.Fatalf("position %d, budget %d: block %d (asks %d) came back before block %d (heavier, asks %d): "+
				"re-offer skipped the block by its weights", i, budget, low, ask[low], heavy, ask[heavy])
		}
		if !ahead && st.devAt(heavy) {
			ahead = true
			t.Logf("position %d, budget %d: block %d placed while block %d is owed", i, budget, heavy, low)
		}
		if ahead && st.GPULayers() == n {
			ref = ref[:len(out)]
			break
		}
	}
	if !ahead || st.GPULayers() != n {
		t.Fatalf("%d of %d blocks placed, the heavier block ahead %v (%q)", st.GPULayers(), n, ahead, g.Err())
	}
	if st.Relocations() != 0 {
		t.Fatalf("%d relocation(s): a block moved for history", st.Relocations())
	}
	reofferCoherent(t, ref, out)
}
