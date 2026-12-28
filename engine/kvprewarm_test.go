package engine

import (
	"math"
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestFirstPromptDoesNotGrowTheKVPool: an instance that places every block on a
// device grows the device's KV pools ahead (PrewarmKV), so its first prompt
// of one chunk grows none of them -- Stats.KVGrows does not move across the
// Prefill -- and answers exactly as the same instance without the prewarm,
// whose first prompt does grow them (the violation arm, which must move the
// counter or the gate proves nothing). The instance is the card's second: a
// pool's first frame holds one session's first chunk (firstPages), which the
// first instance's prompt has written, so only the prewarm leaves the second
// its pages. With a budget that leaves no room past the blocks, the prewarm
// takes nothing and places the same blocks as no prewarm: it grows into what
// placement left, never into a block's room.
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
		grew           uint64 // what the prompt's growths spent
		seated         int    // blocks placed, before the prompt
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
			opts = append(opts, gpu.WithBudget(sched.Bytes(budget)))
		}
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, "device", err)
		}
		defer g.Close()
		in := ids(m)
		first := testInstance(t, m, len(in)+16, WithKVF16(false), WithKVPrewarm(false))
		defer first.Close()
		first.SetDevice(g)
		if _, err := first.Prefill(in); err != nil {
			t.Fatal(err)
		}
		ahead := g.Stats().KVPrewarmPages
		st := testInstance(t, m, len(in)+16, instOpts...)
		defer st.Close()
		st.SetDevice(g)
		before := g.Stats()
		used, slack, seated := before.BudgetUsed, before.Slack, st.GPULayers()
		lg, err := st.Prefill(in)
		if err != nil {
			t.Fatal(err)
		}
		after := g.Stats()
		return arm{append([]float32(nil), lg...), after.KVGrows - before.KVGrows, before.KVPrewarmPages - ahead, st.GPULayers(), used, slack,
			after.BudgetUsed - before.BudgetUsed, seated}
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
	// its room keeps beside every allocation, what the prompt's growths spent
	// and a little more: the room a block's placement keeps for its session's
	// first prompt (firstPages), and little more. The prewarm runs after the
	// blocks have taken their room: the instance seats what the same budget
	// seats without it, every block it seats without a budget -- it grows
	// into what placement left, never into a block's room or past the budget.
	// Without the prompt's room the second instance seats no block, and the
	// prewarm is not asked. The prompt then makes its room as it can (a block
	// may go home for it): the prewarm keeps at least the blocks the arm
	// without it keeps, and the answers are held equal where the arms end on
	// the same blocks.
	tight := off.used + off.slack + off.grew + 1<<16
	ton, toff := run(true, tight), run(false, tight)
	t.Logf("budget %d bytes (placement's own %d, its slack %d, the prompt's %d): %d and %d blocks seated, %d and %d after the prompt, %d page(s) grown ahead, %d and %d bytes spent",
		tight, off.used, off.slack, off.grew, ton.seated, toff.seated, ton.placed, toff.placed, ton.prewarm, ton.used, toff.used)
	if toff.used != off.used {
		t.Fatalf("at placement's own budget placement spent %d bytes, %d without a budget: the budget did not reproduce the placement", toff.used, off.used)
	}
	if toff.seated != off.seated || ton.seated != toff.seated {
		t.Fatalf("at placement's own budget %d and %d blocks seated with and without the prewarm, %d without a budget", ton.seated, toff.seated, off.seated)
	}
	if ton.placed < toff.placed {
		t.Fatalf("at placement's own budget %d block(s) stayed through the prompt with the prewarm, %d without: the prewarm took a block's room", ton.placed, toff.placed)
	}
	if ton.placed == toff.placed {
		for i := range ton.logits {
			if ton.logits[i] != toff.logits[i] {
				t.Fatalf("logit %d at the tight budget: %v with the prewarm, %v without", i, ton.logits[i], toff.logits[i])
			}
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

// TestANearLimitPromptCopiesEachPoolOnce: a prompt whose history is past the
// card's budget grows each KV pool to what the room holds, every layer alike,
// and then evicts, without carrying the layers through host memory for one
// another chunk after chunk: Stats.KVHostCopies across the Prefill is at most
// the blocks placed, and the answer is that of a run whose history fits. A
// budget is cut once the blocks are placed, to what they hold without their optional parts
// (which go before any history does) and five eighths of what the unbounded
// run's pools grew by, so the prompt must evict or the gate proves nothing. A
// budget stated at open is placed under instead, and narrows what it reserves.
// One card: a budget is each card's, and the counters are their sum.
func TestANearLimitPromptCopiesEachPoolOnce(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")
	if src := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"); fileExists(src) {
		p = jlmOf(t, src)
	}
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	m, err := model.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	in := m.Vocab.Encode(strings.Repeat("The river rose every spring until the bridges were islands. ", 600), true)[:4096+100]
	type arm struct {
		logits             []float32
		placed             int
		copies, grows, evs int
		after, pool, grown uint64
	}
	run := func(growth uint64) arm {
		g, err := openGPU(t, gpu.WithDevices(testdevices.One("gpu:0")), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, "device", err)
		}
		defer g.Close()
		st := testInstance(t, m, len(in)+2*device.MaxPrefillChunk, WithKVF16(false))
		defer st.Close()
		st.SetDevice(g)
		if growth > 0 {
			st := g.Stats()
			if _, err := g.SetBudget(st.BudgetUsed - st.OptionalBytes + growth); err != nil {
				t.Fatal(err)
			}
		}
		s0 := g.Stats()
		lg, err := st.Prefill(in)
		if err != nil {
			t.Fatal(err)
		}
		s1 := g.Stats()
		return arm{append([]float32(nil), lg...), st.GPULayers(), s1.KVHostCopies - s0.KVHostCopies,
			s1.KVGrows - s0.KVGrows, s1.KVEvictions - s0.KVEvictions, g.Bytes(), s1.KVPoolBytes,
			s1.KVPoolBytes - s0.KVPoolBytes}
	}
	free := run(0)
	if free.placed != m.Cfg.NLayer || free.pool == 0 {
		t.Skipf("CARD TOO SMALL: %d of %d blocks placed, pools %d bytes -- this gate proved nothing", free.placed, m.Cfg.NLayer, free.pool)
	}
	// The answer is held to a run cut the same way with room for the whole
	// history: without the optional parts a card runs other forms, whose
	// sums are another order's.
	whole := run(free.grown + free.grown/4)
	if whole.evs != 0 || whole.placed != free.placed {
		t.Fatalf("with room for the history: %d eviction(s), %d blocks placed of %d", whole.evs, whole.placed, free.placed)
	}
	tight := run(free.grown * 5 / 8)
	t.Logf("a %d-row prompt %d bytes of pool growth short of the unbounded run (pools %d): %d host copies, %d growths, %d evictions, %d blocks placed (unbounded: %d host copies, %d growths)",
		len(in), free.grown-free.grown*5/8, free.pool, tight.copies, tight.grows, tight.evs, tight.placed, free.copies, free.grows)
	if tight.placed != free.placed {
		t.Fatalf("%d blocks placed at the tight budget, %d unbounded", tight.placed, free.placed)
	}
	if tight.evs == 0 {
		t.Fatalf("no eviction at the tight budget: the gate cannot see the limit")
	}
	if tight.copies > tight.placed {
		t.Errorf("the prompt carried pools through host memory %d time(s) over %d blocks", tight.copies, tight.placed)
	}
	if a, b := argmax(tight.logits), argmax(whole.logits); a != b {
		t.Errorf("the next token is %d, %d where the history fits", a, b)
	}
	// A card reads an evicted history in another order of sums, within its
	// band; a page that came home wrong reads tenths.
	if e, worst := nmseOf(tight.logits, whole.logits); !(e < mlaDeviceNMSE) {
		t.Errorf("logits against the run whose history fits: NMSE %.2e (worst %.2e)", e, worst)
	}
}
