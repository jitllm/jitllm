package engine

import (
	"math"
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestFirstPromptDoesNotGrowTheKVPool: an instance that places every block on a
// device grows the device's KV pools ahead (PrewarmKV), so its first prompt
// of one chunk grows none of them -- Stats.KVGrows does not move across the
// Prefill -- and answers exactly as the same instance without the prewarm,
// whose first prompt does grow them (the violation arm, which must move the
// counter or the gate proves nothing). With a budget that leaves no room past
// the blocks, the prewarm takes nothing and places the same blocks as no
// prewarm: it grows into what placement left, never into a block's room.
func TestFirstPromptDoesNotGrowTheKVPool(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")
	if src := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"); fileExists(src) {
		p = jlmOf(t, src)
	}
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	ids := func(m *model.Model) []int32 {
		return m.Vocab.Encode(strings.Repeat("The river rose every spring until the bridges were islands. ", 40), true)[:400]
	}
	type arm struct {
		logits         []float32
		grows, prewarm int
		placed         int
		used           uint64 // the budget placement spent, before the prompt
		slack          uint64 // what the room keeps free beside every allocation
	}
	run := func(prewarm bool, budget uint64) arm {
		instOpts := []Option{WithKVF16(false), WithKVPrewarm(prewarm)}
		m, err := model.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		opts := []gpu.Option{gpu.WithDeviceTune(gpu.TuneOff)}
		if budget > 0 {
			opts = append(opts, gpu.WithBudget(budget))
		}
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, "device", err)
		}
		defer g.Close()
		in := ids(m)
		st := testInstance(t, m, len(in)+16, instOpts...)
		defer st.Close()
		st.SetDevice(g)
		before := g.Stats()
		used, slack := before.BudgetUsed, before.Slack
		lg, err := st.Prefill(in)
		if err != nil {
			t.Fatal(err)
		}
		after := g.Stats()
		return arm{append([]float32(nil), lg...), after.KVGrows - before.KVGrows, before.KVPrewarmPages, st.GPULayers(), used, slack}
	}
	on, off := run(true, 0), run(false, 0)
	t.Logf("prewarm: %d page(s) grown ahead, %d growth(s) in the first prompt; without: %d growth(s); %d and %d blocks placed",
		on.prewarm, on.grows, off.grows, on.placed, off.placed)
	if on.placed == 0 {
		t.Skip("CARD TOO SMALL: no block placed -- this gate proved nothing on this device")
	}
	if off.grows == 0 {
		t.Fatalf("the first prompt grew no pool without the prewarm either: the gate cannot tell the arms apart")
	}
	if on.prewarm == 0 || on.grows != 0 {
		t.Fatalf("the prewarm grew %d page(s) ahead and the first prompt still grew a pool %d time(s)", on.prewarm, on.grows)
	}
	if on.placed != off.placed {
		t.Fatalf("%d blocks placed with the prewarm, %d without", on.placed, off.placed)
	}
	for i := range on.logits {
		if on.logits[i] != off.logits[i] && !(math.IsNaN(float64(on.logits[i])) && math.IsNaN(float64(off.logits[i]))) {
			t.Fatalf("logit %d: %v with the prewarm, %v without: a pool's size changed the answer", i, on.logits[i], off.logits[i])
		}
	}
	// A budget exactly what placement spent without the prewarm, the slack
	// its room keeps beside every allocation, and a page's room more: the
	// prewarm finds no room, takes nothing, and the instance places what the
	// same budget places without it -- it grows into what placement left,
	// never into a block's room or past the budget. A budget under the slack
	// refuses placement's own last reservation (the per-row head's logits) and
	// leaves its room to the prewarm.
	tight := off.used + off.slack + 1<<16
	ton, toff := run(true, tight), run(false, tight)
	t.Logf("budget %d bytes (placement's own %d, its slack %d): %d and %d blocks placed, %d page(s) grown ahead, %d and %d bytes spent",
		tight, off.used, off.slack, ton.placed, toff.placed, ton.prewarm, ton.used, toff.used)
	if toff.used != off.used {
		t.Fatalf("at placement's own budget placement spent %d bytes, %d without a budget: the budget did not reproduce the placement", toff.used, off.used)
	}
	if ton.placed != toff.placed || ton.prewarm != 0 {
		t.Fatalf("at placement's own budget the prewarm grew %d page(s) and placed %d blocks against %d", ton.prewarm, ton.placed, toff.placed)
	}
	for i := range ton.logits {
		if ton.logits[i] != toff.logits[i] {
			t.Fatalf("logit %d at the tight budget: %v with the prewarm, %v without", i, ton.logits[i], toff.logits[i])
		}
	}
}

// TestALongPromptGrowsEachPoolOnce: a prompt of several chunks on an
// instance that places every block on a device grows each of the device's KV
// pools at most once (ExpectKV, at the prompt's start) where the room is free
// -- Stats.KVGrows across the Prefill is at most the blocks placed -- and
// answers exactly as the same instance without the prewarm, whose pools
// double chunk after chunk (the violation arm, which must grow more or the
// gate proves nothing).
func TestALongPromptGrowsEachPoolOnce(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")
	if src := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"); fileExists(src) {
		p = jlmOf(t, src)
	}
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	type arm struct {
		logits []float32
		grows  int
		placed int
	}
	run := func(prewarm bool) arm {
		m, err := model.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		g, err := openGPU(t, gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, "device", err)
		}
		defer g.Close()
		in := m.Vocab.Encode(strings.Repeat("The river rose every spring until the bridges were islands. ", 200), true)[:1800]
		st := testInstance(t, m, len(in)+16, WithKVF16(false), WithKVPrewarm(prewarm))
		defer st.Close()
		st.SetDevice(g)
		before := g.Stats()
		lg, err := st.Prefill(in)
		if err != nil {
			t.Fatal(err)
		}
		return arm{append([]float32(nil), lg...), g.Stats().KVGrows - before.KVGrows, st.GPULayers()}
	}
	on, off := run(true), run(false)
	t.Logf("a 1800-row prompt: %d growth(s) with the prewarm, %d without; %d and %d blocks placed", on.grows, off.grows, on.placed, off.placed)
	if on.placed == 0 {
		t.Skip("CARD TOO SMALL: no block placed -- this gate proved nothing on this device")
	}
	if off.grows <= on.placed {
		t.Fatalf("without the prewarm the prompt grew the pools %d time(s) over %d blocks: the gate cannot tell the arms apart", off.grows, off.placed)
	}
	if on.grows > on.placed {
		t.Fatalf("the prompt grew the pools %d time(s) over %d blocks: some grew more than once", on.grows, on.placed)
	}
	if on.placed != off.placed {
		t.Fatalf("%d blocks placed with the prewarm, %d without", on.placed, off.placed)
	}
	for i := range on.logits {
		if on.logits[i] != off.logits[i] && !(math.IsNaN(float64(on.logits[i])) && math.IsNaN(float64(off.logits[i]))) {
			t.Fatalf("logit %d: %v with the prewarm, %v without: a pool's size changed the answer", i, on.logits[i], off.logits[i])
		}
	}
}

// TestALongPromptNearTheLimitGrowsEachPoolOnce: a prompt whose history takes
// the card to within half a layer's history of its budget still grows each
// pool once, on the card, where grown a chunk at a time every layer was
// regrown, and carried through host memory, chunk after chunk: ExpectKV holds
// the room it needs to the pools grown plus the one old pair live while a
// layer's new one is filled, not a whole new layer more. The answer is the
// unbounded instance's; the prewarm-off arm at the same budget must grow more
// or the gate proves nothing.
func TestALongPromptNearTheLimitGrowsEachPoolOnce(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")
	if src := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"); fileExists(src) {
		p = jlmOf(t, src)
	}
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	type arm struct {
		logits         []float32
		grows, viaHost int
		placed         int
		before, after  gpu.Stats
	}
	run := func(prewarm bool, budget uint64) arm {
		m, err := model.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		opts := []gpu.Option{gpu.WithDeviceTune(gpu.TuneOff)}
		if budget > 0 {
			opts = append(opts, gpu.WithBudget(budget))
		}
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, "device", err)
		}
		defer g.Close()
		in := m.Vocab.Encode(strings.Repeat("The river rose every spring until the bridges were islands. ", 500), true)[:4000]
		st := testInstance(t, m, len(in)+16, WithKVF16(false), WithKVPrewarm(prewarm))
		defer st.Close()
		st.SetDevice(g)
		before := g.Stats()
		lg, err := st.Prefill(in)
		if err != nil {
			t.Fatal(err)
		}
		after := g.Stats()
		return arm{append([]float32(nil), lg...), after.KVGrows - before.KVGrows, after.KVHostCopies - before.KVHostCopies,
			st.GPULayers(), before, after}
	}
	free := run(true, 0)
	if free.placed == 0 {
		t.Skip("CARD TOO SMALL: no block placed -- this gate proved nothing on this device")
	}
	half := (free.after.BudgetUsed - free.before.BudgetUsed) / uint64(free.placed) / 2
	tight := free.after.BudgetUsed + free.after.Slack + free.after.ScratchBytes + half
	on, off := run(true, tight), run(false, tight)
	t.Logf("a 4000-row prompt at a budget of %d bytes (%d spent unbounded, half a layer's history %d): "+
		"%d growth(s), %d through the host with the prewarm; %d, %d without; %d and %d blocks placed",
		tight, free.after.BudgetUsed, half, on.grows, on.viaHost, off.grows, off.viaHost, on.placed, off.placed)
	if on.placed != free.placed || off.placed != free.placed {
		t.Fatalf("%d and %d blocks placed at the budget, %d unbounded: the budget moved the placement", on.placed, off.placed, free.placed)
	}
	if off.grows <= off.placed {
		t.Fatalf("without the prewarm the prompt grew the pools %d time(s) over %d blocks: the gate cannot tell the arms apart", off.grows, off.placed)
	}
	if on.grows > on.placed || on.viaHost != 0 {
		t.Fatalf("near the limit the prompt grew the pools %d time(s) over %d blocks, %d through the host", on.grows, on.placed, on.viaHost)
	}
	for _, a := range []arm{on, off} {
		for i := range free.logits {
			if a.logits[i] != free.logits[i] && !(math.IsNaN(float64(a.logits[i])) && math.IsNaN(float64(free.logits[i]))) {
				t.Fatalf("logit %d: %v at the budget, %v unbounded: a pool's size changed the answer", i, a.logits[i], free.logits[i])
			}
		}
	}
}
