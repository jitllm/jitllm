package engine

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// The pass width is what streaming a history whose oldest pages are at home
// COSTS, and the eviction gates beside this one assert only that it happens.
// A pass carries the layer's free ids (streamWidth), and freeing an id by
// eviction deepens the prefix by a page, so a pool left one free id streams
// its prefix a page a pass for ever: the passes over it grow with the prefix
// and each is a Sync and a staged launch per block. This gate is the cost:
// a deep prefix, and the passes one call takes over it.

// streamWidthFirst is the prompt the arm fills its pool with before the
// squeeze, and streamWidthSecond the one it writes past it: every page of the
// second sends one page of every layer home, so the prefix is deep enough for
// a degenerate width to be visible: on a V100 it reaches 33 pages of 64
// positions, against the StreamPasses the pool holds the passes at.
const (
	streamWidthFirst  = 2048
	streamWidthSecond = 2000
)

// streamWidthArm is one arm of the gate: the device's counters at its end,
// the logits its second prompt ended on, the blocks still placed, and -- for
// the unconstrained arm -- what it allocated besides its history, which the
// squeezed arms' budget leaves room for so they bind on history alone.
type streamWidthArm struct {
	st     gpu.Stats
	logits []float32
	placed int
	rest   uint64
}

// TestStreamedPassesAreNotDegenerate is the pass width's gate: a history whose
// evicted prefix is deep is streamed in passes WIDE enough that one call does
// not make a pass a page, and the answer is the unconstrained card's.
//
// Its violation arm is the caller forcing a page a pass
// (Config.KVStreamPages), which must read the degenerate width this gate
// refuses by default -- a gate whose two arms both read a wide pass would be
// measuring nothing.
func TestStreamedPassesAreNotDegenerate(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")
	if _, ok := existingModel(p); !ok {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS to the model directory) -- this gate proved nothing", p)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	ids := m.Vocab.Encode(strings.Repeat("The clerk counted barrels of salt on the upper floor. ", 400), true)
	if len(ids) < streamWidthFirst+streamWidthSecond {
		t.Fatalf("the gate's text encodes to %d tokens, fewer than the %d its prompts need",
			len(ids), streamWidthFirst+streamWidthSecond)
	}
	first, second := ids[:streamWidthFirst], ids[streamWidthFirst:streamWidthFirst+streamWidthSecond]

	free := runStreamWidth(t, m, first, second, nil, nil)
	t.Logf("unconstrained: pool %d B, kv %d B, rest %d B", free.st.KVPoolBytes, free.st.KVBytes, free.rest)
	if free.st.KVEvictions != 0 {
		t.Fatalf("the unconstrained arm sent %d page(s) home: it is the reference and must evict nothing",
			free.st.KVEvictions)
	}
	got := runStreamWidth(t, m, first, second, &free.rest, nil)
	if got.st.KVEvictions == 0 || got.st.KVStreamPasses == 0 {
		t.Fatalf("%d eviction(s) and %d streamed pass(es): the budget never bound, so nothing streamed and this "+
			"gate proved nothing (pool %d B)", got.st.KVEvictions, got.st.KVStreamPasses, got.st.KVPoolBytes)
	}
	if got.placed != free.placed {
		t.Fatalf("%d of %d block(s) on the card after the second prompt: eviction must not move blocks home (%s)",
			got.placed, free.placed, got.st.LastErr)
	}
	if e := logitNMSE(got.logits, free.logits); !(e < evictNMSE) {
		t.Errorf("the squeezed arm's logits are %.3e from the unconstrained card's, over %.0e: widening the passes "+
			"must not change the answer", e, evictNMSE)
	}
	if got.st.KVStreamDeepest > gpu.StreamPasses {
		t.Errorf("a call streamed one sequence's evicted prefix in %d pass(es) of %d page(s): the pool reserves free "+
			"ids to hold it at %d (%d page(s) sent home, %d at home now)",
			got.st.KVStreamDeepest, got.st.KVStreamWidth, gpu.StreamPasses, got.st.KVEvictions, got.st.KVHomePages)
	}
	t.Logf("squeezed: %d page(s) home, %d at home now, %d streamed pass(es), narrowest %d page(s) a pass, "+
		"deepest prefix %d pass(es)", got.st.KVEvictions, got.st.KVHomePages, got.st.KVStreamPasses,
		got.st.KVStreamWidth, got.st.KVStreamDeepest)

	// The violation: the caller forcing one page a pass. It must reach the
	// width (Config.KVStreamPages is the floor as well as the cap) and must
	// read a prefix the default arm's reserve would not have allowed.
	narrow := runStreamWidth(t, m, first, second, &free.rest, func(c *gpu.Config) { c.KVStreamPages = 1 })
	if narrow.st.KVStreamWidth != 1 {
		t.Errorf("the forced arm's narrowest pass was %d page(s), not 1: Config.KVStreamPages reached nothing",
			narrow.st.KVStreamWidth)
	}
	if narrow.st.KVStreamDeepest <= gpu.StreamPasses {
		t.Errorf("the forced arm streamed its deepest prefix in %d pass(es), within the %d the pool holds the "+
			"default at: this gate cannot see a degenerate width on this card",
			narrow.st.KVStreamDeepest, gpu.StreamPasses)
	}
	if e := logitNMSE(narrow.logits, free.logits); !(e < evictNMSE) {
		t.Errorf("the forced arm's logits are %.3e from the unconstrained card's, over %.0e", e, evictNMSE)
	}
}

// runStreamWidth is one arm: the model placed whole, the first prompt in, then
// -- where rest is given -- the budget held at what the card spends there, past
// the slack and the room the unconstrained arm measured, so the history can
// only grow by sending its oldest pages home; then the second prompt over it.
func runStreamWidth(t *testing.T, m *model.Model, first, second []int32, rest *uint64, cfg func(*gpu.Config)) streamWidthArm {
	t.Helper()
	g, err := openGPU(t, gpu.WithDevices(testdevices.Like(t, "cuda:0")), gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) {
			c.KVPage = 64 // the smallest page: a prompt of 2000 is 31 of them
			if cfg != nil {
				cfg(c)
			}
		}))
	if err != nil || g == nil {
		noDevice(t, "device", err)
	}
	t.Cleanup(g.Close)
	// The history goes home rather than refusing: what this gate runs is the
	// streaming over it.
	st := testInstance(t, m, len(first)+len(second)+1, WithHistoryRoom(HistoryHome))
	t.Cleanup(func() { st.Close() })
	if err := st.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	placed := st.devCount()
	if placed != m.Cfg.NLayer {
		t.Skipf("CARD TOO SMALL: %d of %d blocks placed (%s) -- this gate proved nothing here",
			placed, m.Cfg.NLayer, g.Err())
	}
	if _, err := st.Prefill(first); err != nil {
		t.Fatalf("the first prompt: %v (%s)", err, g.Err())
	}
	s0 := g.Stats()
	if rest != nil {
		// As the eviction gate squeezes: a budget of what the card holds gives
		// the pool's free pages back first, so the room is counted from what is
		// left, past the slack the card keeps free beside every allocation,
		// and the rows' walks, which a squeezed card gives back first.
		if _, err := g.SetBudget(s0.BudgetUsed - s0.OptionalBytes); err != nil {
			t.Fatal(err)
		}
		s := g.Stats()
		if _, err := g.SetBudget(s.BudgetUsed - s.OptionalBytes + s.Slack + *rest); err != nil {
			t.Fatal(err)
		}
		t.Logf("squeeze: used %d B (pool %d, walks %d) -> %d B (pool %d), slack %d, rest %d",
			s0.BudgetUsed, s0.KVPoolBytes, s0.OptionalBytes, s.BudgetUsed, s.KVPoolBytes, s.Slack, *rest)
	}
	lg, err := st.Prefill(second)
	if err != nil {
		t.Fatalf("the second prompt: %v (%s)", err, g.Err())
	}
	a := streamWidthArm{st: g.Stats(), logits: append([]float32(nil), lg...), placed: st.devCount()}
	a.rest = evictRest(a.st) - min(evictRest(a.st), evictRest(s0))
	return a
}
