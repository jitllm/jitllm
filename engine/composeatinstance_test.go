package engine

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// cardComposed is what g's composer formed afresh and its devices compiled
// so far: counted where the composer and the driver run, whatever a caller
// marked the form as.
func cardComposed(g *gpu.GPU) [2]int {
	s := g.Stats()
	return [2]int{s.ComposerRuns, s.PartsFormed}
}

// composedNothingSince fails t where g's composer formed or its devices
// compiled anything since was: phase is what ran in between.
func composedNothingSince(t testing.TB, g *gpu.GPU, was [2]int, phase string) {
	t.Helper()
	if now := cardComposed(g); now != was {
		t.Errorf("%s: the card's composer formed %d requests and compiled %d parts, the last form asked %s (%v, %s)", phase,
			now[0]-was[0], now[1]-was[1], g.Stats().AskedLast, g.Stats().UnformedAtStepParts, g.Err())
	}
}

// TestComposesOnlyWithAnInstance is the design's composition rule on the
// CPU: once an instance is made and served, sessions opened on it, their
// prompts, their tokens alone and stepped together, and every way of drawing
// a token ask the composer for nothing (Instance.Account's Asks). Making a second
// instance in the middle must move the count: that is the gate seeing a
// composition at all.
func TestComposesOnlyWithAnInstance(t *testing.T) {
	for _, src := range []string{models()["stories260K"], testmodels.Path("SmolLM2-360M-Instruct-Q8_0.gguf"),
		models()["qwen3moe"], testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")} {
		t.Run(filepath.Base(src), func(t *testing.T) {
			path, ok := existingModel(src)
			if !ok {
				testmodels.Missing(t, "model not present: %s (nor its container)", src)
			}
			m, err := model.Open(jlmOf(t, path))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			// One CPU device for both instances below, so the second's
			// compositions are asked of the forms the count reads.
			cd, err := OpenCPU()
			if err != nil {
				t.Fatal(err)
			}
			defer cd.Close()
			ctx := context.Background()
			in := testInstance(t, m, 64, WithCPU(cd))
			defer in.Close()
			pool := NewPool()
			if err := pool.Serve(in, 0); err != nil {
				t.Fatal(err)
			}
			defer pool.Unserve(in)
			a0 := in.Account(nn.CPU)
			c0 := a0.Asks
			if a0.Composing <= 0 {
				t.Fatalf("%d forms asked in making the instance and no time counted composing them", c0)
			}
			t.Logf("making the instance asked %d forms in %v", c0, a0.Composing)
			var spent time.Duration
			names := slices.Collect(maps.Keys(a0.Passes))
			for _, n := range names {
				spent += a0.Passes[n]
			}
			// The passes and lowerings are most of what forming took, and
			// no more than it: time counted twice, or summed over walks run
			// side by side, passes the formations' time, and time left
			// uncounted falls under half of it.
			t.Logf("the passes and lowerings took %v of %v forming", spent, a0.Forming)
			if a0.Forming <= 0 || a0.Forming > a0.Composing || spent > a0.Forming || 2*spent < a0.Forming {
				t.Fatalf("the passes and lowerings took %v of %v forming, %v composing: the time is not counted where it goes",
					spent, a0.Forming, a0.Composing)
			}
			slices.SortFunc(names, func(x, y string) int { return cmp.Compare(a0.Passes[y], a0.Passes[x]) })
			for _, n := range names[:min(8, len(names))] {
				t.Logf("  %-14s %v", n, a0.Passes[n])
			}
			samplers := []*Sampler{nil, {Temp: 0.8, TopK: 40, Seed: 1}, {Temp: 0.7, TopP: 0.9, Seed: 2},
				{Temp: 1, MinP: 0.05, Seed: 3}, {Temp: 0.9, TopK: 20, RepeatPen: 1.2, Seed: 4}}
			prompts := [][]int32{{1, 45, 79, 33}, {1, 65, 108, 250, 205, 63}}
			sess := make([]*Session, len(prompts))
			last := make([][]float32, len(prompts))
			for i, p := range prompts {
				s, err := pool.NewSession(64)
				if err != nil {
					t.Fatal(err)
				}
				defer s.Close()
				sess[i] = s
				if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
					lg, err := in.Prefill(p)
					last[i] = lg
					return err
				}); err != nil {
					t.Fatal(err)
				}
			}
			for k := range 10 {
				smp := samplers[k%len(samplers)]
				runs := make([]Run, len(sess))
				for i, s := range sess {
					var tok int32
					if err := s.Run(ctx, PhaseGenerate, func(in *Instance) error {
						if tok, err = in.Sample(smp, last[i]); err != nil {
							return err
						}
						smp.Observe(tok)
						return nil
					}); err != nil {
						t.Fatal(err)
					}
					runs[i] = Run{Session: s, Tokens: []int32{tok}, Logits: true}
				}
				if k%2 == 0 {
					lg, err := StepRuns(runs)
					if err != nil {
						t.Fatal(err)
					}
					copy(last, lg)
					continue
				}
				for i, s := range sess {
					if err := s.Run(ctx, PhaseGenerate, func(in *Instance) error {
						lg, err := in.Forward(runs[i].Tokens[0])
						last[i] = lg
						return err
					}); err != nil {
						t.Fatal(err)
					}
				}
			}
			a1 := in.Account(nn.CPU)
			if n := a1.Asks - c0; n != 0 {
				t.Errorf("sessions' prompts and tokens asked the composer %d times", n)
			}
			if d := a1.Composing - a0.Composing; d != 0 {
				t.Errorf("sessions' prompts and tokens spent %v composing", d)
			}
			second := testInstance(t, m, 64, WithCPU(cd))
			second.Close()
			if a2 := in.Account(nn.CPU); a2.Asks == a1.Asks || a2.Composing == a1.Composing {
				t.Errorf("making an instance moved the count to %d and the time to %v: the account cannot see a composition", a2.Asks, a2.Composing)
			}
		})
	}
}

// TestComposesOnlyWithAnInstanceOnACard is TestComposesOnlyWithAnInstance
// with the instance on a card: sessions' prompts and tokens, alone and stepped
// together, form no part on the card at a step (gpu.Stats.UnformedAtStep) and
// ask no device -- the CPU or a card the instance runs on, by its account --
// for a form; the card formed its parts when the instance was placed. The
// mixture runs a second time with its experts streamed: a prompt through a
// streamed block is cut to the rows its pages hold (pagedCall), and those
// calls' forms are the placement's too.
//
// The mixture runs twice more on the card and the host, half its blocks on
// each and the projection on the card, told the ragged steps' width
// (gpu.Config.StepRows) so the placement forms the rows' walks, in the room
// the blocks leave. Squeezed, the card's budget is cut to what the placement
// holds: the sessions' history takes the walks' room (giveOptional). Withheld,
// the card is placed in a budget the walks do not fit (RowWalksWithheld).
// Either way each prompt after that offers the walks the room the card has
// (Instance.reclaim, gpu.GPU.FormOptional), and a session opened once the
// room is back forms them in it, with the forms the placement made.
func TestComposesOnlyWithAnInstanceOnACard(t *testing.T) {
	streamed := gpu.WithConfig(func(c *gpu.Config) { c.StreamExperts = true })
	stepRows := gpu.WithConfig(func(c *gpu.Config) { c.StepRows = MaxStepRows })
	for _, arm := range []struct {
		src     string
		stream  bool
		squeeze string
	}{
		{testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"), false, ""},
		{models()["qwen3moe"], false, ""},
		{models()["qwen3moe"], true, ""},
		{models()["qwen3moe"], false, "squeezed"},
		{models()["qwen3moe"], false, "withheld"},
	} {
		src := arm.src
		name := filepath.Base(src)
		if arm.stream {
			name += "/streamed"
		}
		if arm.squeeze != "" {
			name += "/" + arm.squeeze
		}
		t.Run(name, func(t *testing.T) {
			path, ok := existingModel(src)
			if !ok {
				testmodels.Missing(t, "model not present: %s (nor its container)", src)
			}
			m, err := model.Open(jlmOf(t, path))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			var extra []gpu.Option
			if arm.stream {
				extra = append(extra, streamed)
			}
			placed := m.Cfg.NLayer
			place := func(in *Instance, g *gpu.GPU) {
				if arm.squeeze == "" {
					in.SetDevice(g)
				} else if err := in.SetDeviceLayers(g, placed); err != nil {
					t.Fatal(err)
				}
				if in.GPULayers() != placed {
					t.Fatalf("placed %d of %d blocks: %q", in.GPULayers(), placed, g.Err())
				}
			}
			var limit, walks uint64
			if arm.squeeze != "" {
				placed /= 2
				extra = append(extra, stepRows)
				// The card unsqueezed: its budget, the walks its placement
				// forms and what it holds beside them.
				probe := swaTierWith(t, extra...)
				pin := testInstance(t, m, 128)
				place(pin, probe)
				limit, walks = probe.Budgets()[0].Limit, walksOf(probe)
				held := placedBytes(probe)
				pin.Close()
				probe.Close()
				if walks == 0 {
					t.Fatalf("the card and the host formed no rows' walks: the sessions have nothing to take")
				}
				if arm.squeeze == "withheld" {
					extra = append(extra, gpu.WithBudget(sched.Bytes(held+1<<20)))
				}
			}
			g := swaTierWith(t, extra...)
			defer g.Close()
			ctx := context.Background()
			in := testInstance(t, m, 128)
			defer in.Close()
			place(in, g)
			if sb := g.Stats().StreamBlocks; arm.stream != (sb > 0) {
				t.Fatalf("streamed arm %v placed %d streamed blocks", arm.stream, sb)
			}
			if arm.squeeze != "" && !in.HeadOnDevice() {
				t.Fatalf("the card and the host: the projection is not on the card: no rows' walk runs there")
			}
			switch arm.squeeze {
			case "squeezed":
				if w := walksOf(g); w != walks {
					t.Fatalf("the rows' walks hold %d bytes, %d on the probe", w, walks)
				}
				// Twice: the first cut gives back the history pools' free
				// pages, the second leaves the walks the only room there is.
				for range 2 {
					if _, err := g.SetBudget(g.Stats().BudgetUsed); err != nil {
						t.Fatal(err)
					}
				}
			case "withheld":
				if s := g.Stats(); s.OptionalBytes != 0 || s.RowWalksWithheld == 0 {
					t.Fatalf("placed in a budget the walks do not fit: they hold %d bytes, %d withheld", s.OptionalBytes, s.RowWalksWithheld)
				}
			}
			pool := NewPool()
			if err := pool.Serve(in, 0); err != nil {
				t.Fatal(err)
			}
			defer pool.Unserve(in)
			s0 := g.Stats()
			f0, k0 := s0.UnformedAtStep, cardComposed(g)
			// The placement composed: a count that never moves would pass
			// every step below whatever it formed.
			if k0[0] == 0 || k0[1] == 0 {
				t.Fatalf("the placement formed %d requests and compiled %d parts: the count sees no composition", k0[0], k0[1])
			}
			// Every device the instance runs on, by name, the CPU among them.
			asks := map[string]int64{nn.CPU: in.Account(nn.CPU).Asks}
			for _, at := range in.Locations() {
				if at != "" && at != nn.CPU {
					asks[at] = in.Account(at).Asks
				}
			}
			for dev, n := range asks {
				if dev != nn.CPU && n == 0 {
					t.Fatalf("placing blocks on %s asked it for no form: its count cannot see a composition", dev)
				}
			}
			prompts := [][]int32{{1, 45, 79, 33, 21, 9}, {1, 65, 108, 250, 205, 63}}
			sess := make([]*Session, len(prompts))
			last := make([][]float32, len(prompts))
			for i, p := range prompts {
				s, err := pool.NewSession(128)
				if err != nil {
					t.Fatal(err)
				}
				defer s.Close()
				sess[i] = s
				if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
					lg, err := in.Prefill(p)
					last[i] = lg
					return err
				}); err != nil {
					t.Fatal(err)
				}
			}
			runs := make([]Run, len(sess))
			for k := range 12 {
				for i, s := range sess {
					if err := s.Acquire(ctx, PhaseGenerate); err != nil {
						t.Fatal(err)
					}
					runs[i] = Run{Session: s, Tokens: []int32{int32(argmax(last[i]))}, Logits: true}
				}
				if k%2 == 0 {
					lg, err := StepRuns(runs)
					if err != nil {
						t.Fatal(err)
					}
					copy(last, lg)
					continue
				}
				for i, s := range sess {
					if err := s.Run(ctx, PhaseGenerate, func(in *Instance) error {
						lg, err := in.Forward(runs[i].Tokens[0])
						last[i] = lg
						return err
					}); err != nil {
						t.Fatal(err)
					}
				}
			}
			if arm.squeeze != "" {
				squeezedWalksComeBack(t, ctx, g, pool, in, sess, limit, walks, s0)
			}
			if n := g.Stats().UnformedAtStep - f0; n != 0 {
				t.Errorf("the card formed %d parts at a step (%v)", n, g.Stats().UnformedAtStepParts)
			}
			composedNothingSince(t, g, k0, "sessions' prompts and steps")
			for dev, a := range asks {
				if n := in.Account(dev).Asks - a; n != 0 {
					t.Errorf("sessions' prompts and tokens asked %s for %d forms (the card last: %q)", dev, n, g.Stats().AskedLast)
				}
			}
			if g.Stats().SessionRows == 0 {
				t.Errorf("no step ran the sessions' rows together on the card")
			}
		})
	}
}

// squeezedWalksComeBack is TestComposesOnlyWithAnInstanceOnACard's squeezed
// and withheld arms past their steps: the rows' walks were offered the card's
// room and found none, and once the sessions close and the card's budget is
// back at limit, a session opened and prompted forms the walks, every byte
// the unsqueezed card's placement formed. The budget raised is the tier
// tuned and may form; the session after it is counted by the caller's asks.
func squeezedWalksComeBack(t *testing.T, ctx context.Context, g *gpu.GPU, pool *Pool, in *Instance, sess []*Session, limit, walks uint64, s0 gpu.Stats) {
	t.Helper()
	if g.Stats().RowWalksWithheld == s0.RowWalksWithheld {
		t.Fatalf("no rows' walk was given back or found no room during the sessions (%d bytes held): the arm squeezes nothing", walksOf(g))
	}
	for _, s := range sess {
		s.Close()
	}
	if _, err := g.SetBudget(limit); err != nil {
		t.Fatal(err)
	}
	s, err := pool.NewSession(128)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
		_, err := in.Prefill([]int32{1, 45, 79, 33, 21, 9, 65, 108})
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if w := walksOf(g); w != walks {
		t.Fatalf("a session opened once the room was back: the rows' walks hold %d bytes, %d at placement (%q)", w, walks, g.Err())
	}
	s1 := g.Stats()
	t.Logf("the walks without room %d time(s), then formed: %d part(s) refilled, %d relocation(s)",
		s1.RowWalksWithheld-s0.RowWalksWithheld, s1.PartsRefilled-s0.PartsRefilled, in.Relocations())
}

// TestSpeculationComposesOnlyWithAnInstanceOnACard is the rule for a model
// with a prediction block on a card: the instance's placement places the
// draft beside the trunk (placeDraft), and a speculation's start, its drafts
// and its verifications of a few rows form nothing on the card. The draft
// asks one position more than the trunk's context (newDraft); a trunk that
// asked its own context had the card's scratch rebuilt and every block's
// prompt forms composed again at the draft's first step. Each round keeps
// its verified rows on the card (SpecRollbackRows), whose keep forms the
// placement formed: formed when a speculation started, they were a
// composition outside the instance's making. An instance placed with
// WithSpeculation(false) forms fewer parts, none of them a keep form, and
// its speculation rewinds by replay, forming nothing either.
func TestSpeculationComposesOnlyWithAnInstanceOnACard(t *testing.T) {
	src := testmodels.Path("qwen35/Qwen3.5-0.8B-MTP-Q8_0.gguf")
	path, ok := existingModel(src)
	if !ok {
		testmodels.Missing(t, "model not present: %s (nor its container)", src)
	}
	m, err := model.Open(jlmOf(t, path))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.Cfg.NPredict == 0 {
		t.Fatalf("%s carries no prediction block", src)
	}
	var placed [2]int
	for arm, on := range []bool{true, false} {
		want := SpecRollbackRows
		if !on {
			want = SpecRollbackReplay
		}
		g := swaTierWith(t)
		in := testInstance(t, m, 128, WithSpeculation(on))
		in.SetDevice(g)
		if in.GPULayers() != m.Cfg.NLayer {
			t.Fatalf("placed %d of %d blocks: %q", in.GPULayers(), m.Cfg.NLayer, g.Err())
		}
		if in.draft == nil || in.draftOn != in.device {
			t.Fatalf("the placement placed no draft beside the trunk: %v", in.DeviceDeclines())
		}
		f0, k0 := g.Stats().UnformedAtStep, cardComposed(g)
		if k0[0] == 0 || k0[1] == 0 {
			t.Fatalf("the placement formed %d requests and compiled %d parts: the count sees no composition", k0[0], k0[1])
		}
		placed[arm] = k0[1]
		rows0 := g.Stats().RowsSteps
		for round := range 2 {
			sp, err := in.Speculate(WithSpecDrafter(SpecDraftMTP), WithSpecDraft(3))
			if err != nil {
				t.Fatal(err)
			}
			if _, err := sp.Start([]int32{1, 45, 79, 33, 21, 9, 65, 108}, nil); err != nil {
				t.Fatal(err)
			}
			for range 12 {
				if _, err := sp.Next(nil); err != nil {
					t.Fatal(err)
				}
			}
			st := sp.Stats()
			specRan(t, fmt.Sprintf("speculation %v, round %d on the card", on, round), true, st.Drafted, st.Accepted)
			if st.Rollback != want {
				t.Fatalf("speculation %v, round %d rewinds by %v, not %v (%s)", on, round, st.Rollback, want, g.Err())
			}
			sp.Close()
			in.Reset()
		}
		if g.Stats().RowsSteps == rows0 {
			t.Fatalf("speculation %v: no step of rows ran on the card", on)
		}
		if n := g.Stats().UnformedAtStep - f0; n != 0 {
			t.Errorf("speculation %v: the card formed %d parts at a step (%v)", on, n, g.Stats().UnformedAtStepParts)
		}
		composedNothingSince(t, g, k0, fmt.Sprintf("speculation %v", on))
		in.Close()
		g.Close()
	}
	if placed[1] >= placed[0] {
		t.Errorf("placed without speculation the card compiled %d parts, with it %d: the keep forms were formed for an instance that does not speculate", placed[1], placed[0])
	}
}
