package engine

import (
	"context"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// turnModels are the two models TestTwoModelsTakeTurnsOnACard shares a card
// between.
func turnModels() []string {
	return []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "SmolLM2-360M-Instruct-Q8_0.gguf"}
}

// TestTwoModelsTakeTurnsOnACard is token-level sharing's gate: two models
// share one card (Turns) a token at a time -- quantum 1, an hour between
// tokens' deadlines and a lead of longer, so the other model's waiter is
// always near and always the earlier -- each driven by a Batcher of its own,
// and each decodes what it decodes alone on the card.
// The tokens' order is read: while both models decode, neither is more than
// two tokens ahead of the other (turnLeadBound), and the turns counted are at
// least the order's switches between the models. The "fits" arm's
// card holds both models, so no turn moves an instance; the "tight" arm's
// holds one, so every turn moves the other model's instance off to the CPU
// with its session's history and the turn's onto the card, and no block is
// declined. The violations: whole-phase leases (quantum 0) do not interleave,
// and a move off the card that loses the history (Turns.evictFault: the
// sessions reset) changes a model's tokens. In the tight arm the move off
// is prepared ahead of its turn (WithTurnPrefetch) and committed at it, and
// a control with prefetch off prepares none and decodes the same.
func TestTwoModelsTakeTurnsOnACard(t *testing.T) {
	var ms []*model.Model
	for _, name := range turnModels() {
		p, ok := existingModel(testmodels.Path(name))
		if !ok {
			testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS) -- this gate proved nothing", name)
		}
		m, err := model.Open(jlmOf(t, p))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		ms = append(ms, m)
	}
	dev := testdevices.Take(t, 1, "cuda:0")[0]
	prompts := [][]int32{
		ms[0].Vocab.Encode("The capital of France is a city that", true),
		ms[1].Vocab.Encode("Once upon a time, in a small village by the sea", true),
	}
	const gen = 12
	roundRobin := []TurnOption{WithTurnDeadlines(0, time.Hour), WithTurnLead(1000 * time.Hour), WithTurnMinimum(0)}
	open := func(budget uint64) *gpu.GPU {
		t.Helper()
		opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), noStepWidth()}
		if budget > 0 {
			opts = append(opts, gpu.WithBudget(sched.Bytes(budget)))
		}
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, dev, err)
		}
		return g
	}
	// Each model alone on the card, and what it charges the card.
	g := open(0)
	alone := make([][]int32, len(ms))
	charge := make([]uint64, len(ms))
	for i, m := range ms {
		before := g.Pools()[0].Used()
		out, _ := turnDecode(t, g, []string{dev}, []*model.Model{m}, prompts[i:i+1], gen, nil, func(step int, _ []*Instance) {
			if step == 0 {
				charge[i] = g.Pools()[0].Used() - before
			}
		})
		alone[i] = out[0]
	}
	g.Close()
	t.Logf("alone: %v; the card charged %d and %d bytes", alone, charge[0], charge[1])
	both := charge[0] + charge[1]
	tight := max(charge[0], charge[1]) + min(charge[0], charge[1])/2
	for _, arm := range []struct {
		name   string
		budget uint64
	}{{"fits", 0}, {"tight", tight}} {
		t.Run(arm.name, func(t *testing.T) {
			g := open(arm.budget)
			defer g.Close()
			tn := NewTurns([]string{dev}, 1, roundRobin...)
			got, order := turnDecode(t, g, []string{dev}, ms, prompts, gen, tn, nil)
			st := tn.Stats()
			lead, switches := turnRuns(order, gen)
			t.Logf("%s (budget %d of %d): %+v; tokens by model %v: %d ahead at most, %d switch(es)", arm.name, arm.budget, both, st, order, lead, switches)
			for i := range ms {
				if !equalIDs(got[i], alone[i]) {
					t.Errorf("model %d decoded %v taking turns, %v alone", i, got[i], alone[i])
				}
			}
			if lead > turnLeadBound {
				t.Errorf("a model ran %d tokens ahead of the other: the models did not interleave per token", lead)
			}
			if st.Turns < switches {
				t.Errorf("%d turns counted for %d switches between the models' tokens", st.Turns, switches)
			}
			if st.Declined > 0 {
				t.Errorf("the card declined %d block(s) with every other instance off it", st.Declined)
			}
			if st.Stranded > 0 {
				t.Errorf("%d session(s) kept history where their instance no longer ran the block", st.Stranded)
			}
			switch {
			case arm.budget == 0 && st.Evicted > 0:
				t.Errorf("the card holds both models and %d turn(s) moved an instance off it", st.Evicted)
			case arm.budget > 0 && (st.Evicted < switches || st.KVBytes == 0):
				t.Errorf("the card holds one model and %d turn(s) moved one off it, %d history bytes: the turns did not move the models", st.Evicted, st.KVBytes)
			case arm.budget > 0 && st.Prefetched < gen/2:
				t.Errorf("%d of %d move(s) off the card were prepared ahead of their turn", st.Prefetched, st.Evicted)
			}
			// Whole-phase leases: the turn passes once a model holds none.
			whole := NewTurns([]string{dev}, 0, roundRobin...)
			_, worder := turnDecode(t, g, []string{dev}, ms, prompts, gen, whole, nil)
			wlead, _ := turnRuns(worder, gen)
			t.Logf("whole-phase leases: %+v; tokens by model %v: %d ahead at most", whole.Stats(), worder, wlead)
			if wlead <= turnLeadBound {
				t.Errorf("whole-phase leases decoded %v, %d ahead at most: the order cannot tell them from token leases", worder, wlead)
			}
			if arm.budget == 0 {
				return
			}
			cold := NewTurns([]string{dev}, 1, append(roundRobin, WithTurnPrefetch(false))...)
			got, order = turnDecode(t, g, []string{dev}, ms, prompts, gen, cold, nil)
			cs := cold.Stats()
			_, switches = turnRuns(order, gen)
			t.Logf("tight, nothing prepared ahead: %+v; tokens by model %v", cs, order)
			for i := range ms {
				if !equalIDs(got[i], alone[i]) {
					t.Errorf("model %d decoded %v taking turns with nothing prepared ahead, %v alone", i, got[i], alone[i])
				}
			}
			if cs.Prefetched > 0 || cs.Evicted < switches {
				t.Errorf("with prefetch off %d of %d move(s) off the card were prepared ahead", cs.Prefetched, cs.Evicted)
			}
			bad := NewTurns([]string{dev}, 1, append(roundRobin, WithTurnPrefetch(false))...)
			bad.evictFault = func(in *Instance) error {
				in.Place(func(in *Instance) { in.MoveBlocks(in.lo, in.hi, "cpu") })
				var hist []*Session
				in.With(func(in *Instance) { hist = append(hist, in.hist...) })
				for _, o := range hist {
					in.As(o, func(in *Instance) { in.Reset() })
				}
				return nil
			}
			lost, _ := turnDecode(t, g, []string{dev}, ms, prompts, gen, bad, nil)
			if equalIDs(lost[0], alone[0]) && equalIDs(lost[1], alone[1]) {
				t.Errorf("turns that lost the history off the card decoded every model's tokens: the gate cannot see a lost history")
			}
		})
	}
}

// turnDecode runs each of ms's prompt as a Batcher's sequence on an instance
// of its own on devs of g -- one device names the placement, several leave it
// to the tier's router -- the batchers stepped in turn until every sequence
// has gen tokens; the instances take turns on tn when it is set. watch runs
// once every instance is placed (step 0) and after EVERY batcher's step: an
// instance holds the devices only while its own turn runs, so a reading taken
// once a round sees whichever model stepped last and no other.
// It returns each sequence's tokens and the order they came in, by the index
// of the model decoding each.
func turnDecode(t *testing.T, g *gpu.GPU, devs []string, ms []*model.Model, prompts [][]int32, gen int, tn *Turns, watch func(step int, insts []*Instance)) ([][]int32, []int) {
	t.Helper()
	bs := make([]*Batcher, len(ms))
	seqs := make([]*Seq, len(ms))
	insts := make([]*Instance, len(ms))
	for i, m := range ms {
		maxSeq := len(prompts[i]) + gen + 1
		io := []Option{}
		if len(devs) == 1 {
			io = append(io, WithPlacement(Placement{Rest: &Place{On: devs[0]}}))
		}
		in := testInstance(t, m, maxSeq, io...)
		insts[i] = in
		if err := in.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		defer in.Close()
		pool := NewPool()
		if tn != nil {
			pool.TakeTurns(tn)
		}
		if err := pool.Serve(in, 0); err != nil {
			t.Fatal(err)
		}
		bs[i] = NewBatcher(m, pool, 1, maxSeq)
		defer bs[i].Close()
		seqs[i] = &Seq{Prompt: prompts[i], MaxTokens: gen}
		bs[i].Submit(seqs[i])
	}
	if watch != nil {
		watch(0, insts)
	}
	deadline := time.Now().Add(10 * time.Minute)
	steps := 0
	var order []int
	for {
		left := 0
		for i, b := range bs {
			n := len(seqs[i].Out)
			if _, err := b.Step(); err != nil {
				t.Fatalf("model %d: %v", i, err)
			}
			steps++
			if watch != nil {
				watch(steps, insts)
			}
			for range len(seqs[i].Out) - n {
				order = append(order, i)
			}
			if !seqs[i].Done {
				left++
			}
		}
		if left == 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("after %d steps %d sequence(s) still run: the turns never passed", steps, left)
		}
	}
	out := make([][]int32, len(ms))
	for i, s := range seqs {
		if s.Err != nil {
			t.Fatalf("model %d: %v", i, s.Err)
		}
		out[i] = s.Out
	}
	return out, order
}

// turnLeadBound is the most tokens one model is ahead of the other under
// TestTwoModelsTakeTurnsOnACard's round robin while both decode. A
// session's deadline is its first ask plus an hour a token it has had, and
// the hour outweighs any difference of first asks or of move cost: the turn
// is granted to a model at most level with the waiting one, and its holder
// is due once a token ahead. So the deadlines hold the two within a token,
// a tie going either way by those differences; the token a prompt's lease
// samples comes before its session's deadline counts one, which at the start
// puts a model one more ahead.
const turnLeadBound = 2

// turnRuns reads order, the models' tokens as they came, until the first
// model has its gen: the most tokens one model was ahead of the other, and
// how many times the decoding model changed. Past the first to finish, the
// other decodes alone.
func turnRuns(order []int, gen int) (lead, switches int) {
	var n [2]int
	for k, i := range order {
		if k > 0 && i != order[k-1] {
			switches++
		}
		n[i]++
		lead = max(lead, n[i]-n[1-i])
		if n[i] >= gen {
			break
		}
	}
	return lead, switches
}

// turnAllocs is TestDecodeDoesNotAllocate's arm for a token under Turns: two
// sessions of one instance on g's device dev, leased by a pool that takes
// turns there, each asking for its lease again before every token
// (Session.Acquire, the turns' Due counting it) and stepping as rows of one
// step. A warm token allocates nothing.
func turnAllocs(t *testing.T, m *model.Model, g *gpu.GPU, dev string, io ...Option) {
	const warm, n = 128, 64
	prompts := []string{"The capital of France is", "Water boils at a temperature of"}
	ctx := context.Background()
	in := testInstance(t, m, 64+warm+n, io...)
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if in.GPULayers() != m.Cfg.NLayer || !in.HeadOnDevice() {
		t.Skipf("CARD TOO SMALL: %d of %d blocks, head %v -- a joint step needs them all, this arm proved nothing",
			in.GPULayers(), m.Cfg.NLayer, in.HeadOnDevice())
	}
	tn := NewTurns([]string{dev}, 1)
	pool := NewPool()
	pool.TakeTurns(tn)
	if err := pool.Serve(in, 0); err != nil {
		t.Fatal(err)
	}
	sess := make([]*Session, len(prompts))
	runs := make([]Run, len(prompts))
	toks := make([][1]int32, len(prompts))
	for i, p := range prompts {
		ids := m.Vocab.Encode(p, true)
		s, err := pool.NewSession(len(ids) + warm + n + 8)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
			_, err := in.Prefill(ids)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		sess[i] = s
	}
	step := func(at int) {
		for i, s := range sess {
			if err := s.Acquire(ctx, PhaseGenerate); err != nil {
				t.Fatal(err)
			}
			toks[i][0] = int32(3 + (at+i)%64)
			runs[i] = Run{Session: s, Tokens: toks[i][:], Logits: true}
		}
		if _, err := StepRuns(runs); err != nil {
			t.Fatal(err)
		}
	}
	for k := range warm {
		step(k)
	}
	if err := prefaultExperts(in); err != nil {
		t.Fatal(err)
	}
	c0 := g.Stats()
	r0 := m.Container.Reads()
	w := countAllocs(func() {
		for k := range n {
			step(warm + k)
		}
	})
	if got := sess[0].tw.toks; got < warm+n {
		t.Fatalf("the turns counted %d tokens of %d: the leases were not asked again before each", got, warm+n)
	}
	if st := tn.Stats(); st.Preempts != 0 || st.Turns != 0 {
		t.Fatalf("one model's turns preempted %d lease(s) and passed %d time(s)", st.Preempts, st.Turns)
	}
	allocVerdict(t, "two sessions' tokens under turns", w, n, m.Container.Reads()-r0, g.Stats().Captures-c0.Captures)
}

// TestATurnStepsItsModelsPromptsTogether: prompts of one model that queue
// while another model holds the card run as rows of one step at their
// model's turn: one pass over its weights serves every session's prompt.
// Model 0 decodes on the card, holding a generation lease; three of model
// 1's prompts are submitted meanwhile and refused; once the turn passes, model 1's first step carries
// all three. The violation: a batcher one sequence wide steps them one at a
// time, which the count sees.
func TestATurnStepsItsModelsPromptsTogether(t *testing.T) {
	var ms []*model.Model
	for _, name := range turnModels() {
		p, ok := existingModel(testmodels.Path(name))
		if !ok {
			testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS) -- this gate proved nothing", name)
		}
		m, err := model.Open(jlmOf(t, p))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		ms = append(ms, m)
	}
	dev := testdevices.Take(t, 1, "cuda:0")[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	prompts := []string{"The capital of France is", "Water boils at a temperature of", "Once upon a time, in a small village"}
	const gen, maxSeq = 8, 64
	grouped := func(width int) int {
		t.Helper()
		tn := NewTurns([]string{dev}, 1, WithTurnDeadlines(0, time.Hour), WithTurnLead(1000*time.Hour), WithTurnMinimum(0))
		bs := make([]*Batcher, len(ms))
		for i, m := range ms {
			in := testInstance(t, m, maxSeq, WithPlacement(Placement{Rest: &Place{On: dev}}))
			if err := in.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			defer in.Close()
			pool := NewPool()
			pool.TakeTurns(tn)
			if err := pool.Serve(in, 0); err != nil {
				t.Fatal(err)
			}
			w := 1
			if i == 1 {
				w = width
			}
			bs[i] = NewBatcher(m, pool, w, maxSeq)
			defer bs[i].Close()
		}
		first := &Seq{Prompt: ms[0].Vocab.Encode(prompts[0], true), MaxTokens: gen}
		bs[0].Submit(first)
		for len(first.Out) < 2 {
			if _, err := bs[0].Step(); err != nil {
				t.Fatal(err)
			}
		}
		var seqs []*Seq
		for _, p := range prompts {
			s := &Seq{Prompt: ms[1].Vocab.Encode(p, true), MaxTokens: gen}
			seqs = append(seqs, s)
			bs[1].Submit(s)
		}
		if _, err := bs[1].Step(); err != nil {
			t.Fatal(err)
		}
		if st := bs[1].Stats(); st.Steps > 0 {
			t.Fatalf("model 1 stepped %d time(s) while model 0 held the card", st.Steps)
		}
		deadline := time.Now().Add(5 * time.Minute)
		for bs[1].Stats().Steps == 0 {
			for i, b := range bs {
				if _, err := b.Step(); err != nil {
					t.Fatalf("model %d: %v", i, err)
				}
			}
			if time.Now().After(deadline) {
				t.Fatal("the turn never passed to model 1")
			}
		}
		return bs[1].Stats().MaxSeqs
	}
	if n := grouped(len(prompts)); n != len(prompts) {
		t.Errorf("model 1's first step at its turn carried %d of its %d queued prompts", n, len(prompts))
	}
	if n := grouped(1); n != 1 {
		t.Errorf("a batcher one sequence wide stepped %d sequences at once: the count cannot see grouping", n)
	}
}
