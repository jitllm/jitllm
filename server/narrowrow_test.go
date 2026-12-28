package server

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestNarrowWidthRow is the row for a reserved width that narrows past the
// step loop's, and the engine's steps kept under the width the card holds
// (AGENTS.md RULE 1, RULE 2): Qwen3-0.6B in each of three engines in one
// process, on the card JITLLM_TEST_DEVICES selects (default cuda:0), listed
// with the CPU. JITLLM_NARROWROW_MIB (MiB) gives the card that budget
// (spec=NM), where the width binds; 0, the default, leaves the card its
// room, where it does not. A and A' load on the tier and steps before the
// change (gpu.Config.KeepsStepWidth, KeepsRowWalkWidth), B on the shipping
// ones.
//
// A round runs, for each count of sessions in JITLLM_NARROWROW_SESSIONS
// ("1,4,16"), that many generates at once on each of A, A' and B, greedy,
// each a fresh prefill (NoMemCache), the three arms' order cycling through
// its six permutations over the rounds. Each arm runs each count once a
// round: A, running each count twice in a round, once in each pair, read up
// to 23% faster in its second pair than in its first, and moved the A/B
// ratio with it. TTFT is the mean of the requests' first-token times and
// tok/s every token generated over the run's wall, each the median of
// JITLLM_NARROWROW_REPS (3) runs. JITLLM_NARROWROW_PASSES (2) passes of
// JITLLM_NARROWROW_ROUNDS (20) rounds run, the A/A ratio A'/A and the A/B
// ratio B/A of each round and count. A ratio is refused past an IQR/median
// of 0.10.
// JITLLM_NARROWROW_LOCK names a lock each round holds once for all its
// samples, retaken 15 s after its release; JITLLM_NARROWROW_QUIET a command
// asked once under it, the lock given back and the command asked again a
// minute later while it fails (rowLock); JITLLM_NARROWROW_SOAK (s) a soak
// inside the lock. On a box where every process doing work on the measured
// cores must hold the lock, a round is its own process, run inside it:
// JITLLM_NARROWROW_ROUND names its round (1-based), which sets the arms'
// order and the prompts, and a runner outside gathers the rounds' ratios.
// The rate is given against the host's read wall (probe.Host) and the
// card's (probe.GPU), measured after the rounds.
func TestNarrowWidthRow(t *testing.T) {
	if os.Getenv("JITLLM_NARROWROW") == "" {
		t.Skip("JITLLM_NARROWROW is unset: this row measured nothing")
	}
	rounds := envInt("JITLLM_NARROWROW_ROUNDS", 20)
	first := envInt("JITLLM_NARROWROW_ROUND", 1) - 1
	passes := envInt("JITLLM_NARROWROW_PASSES", 2)
	promptLen := envInt("JITLLM_NARROWROW_PROMPT", 512)
	genLen := envInt("JITLLM_NARROWROW_GEN", 64)
	mib := envInt("JITLLM_NARROWROW_MIB", 0)
	soak := time.Duration(envInt("JITLLM_NARROWROW_SOAK", 0)) * time.Second
	reps := envInt("JITLLM_NARROWROW_REPS", 3)
	lockPath, quiet := os.Getenv("JITLLM_NARROWROW_LOCK"), os.Getenv("JITLLM_NARROWROW_QUIET")
	var counts []int
	for _, f := range strings.Split(cmp.Or(os.Getenv("JITLLM_NARROWROW_SESSIONS"), "1,4,16"), ",") {
		n, err := strconv.Atoi(f)
		if err != nil || n < 1 {
			t.Fatalf("JITLLM_NARROWROW_SESSIONS: %q is not a count of sessions", f)
		}
		counts = append(counts, n)
	}
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	card := spec
	if mib > 0 {
		card = fmt.Sprintf("%s=%dM", spec, mib)
	}
	devs := []string{card, nn.CPU}
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	keep := func(c *gpu.Config) { c.KeepsStepWidth, c.KeepsRowWalkWidth = true, true }
	type arm struct {
		e  *Engine
		lm *LoadedModel
	}
	// JITLLM_NARROWROW_JOINT=always or never fixes every arm's joint-step
	// choice (Config.JointSteps), which each engine otherwise measures on
	// its own.
	joint := map[string]JointSteps{"": JointMeasured, "always": JointAlways, "never": JointNever}
	js, ok := joint[os.Getenv("JITLLM_NARROWROW_JOINT")]
	if !ok {
		t.Fatalf("JITLLM_NARROWROW_JOINT=%q: always, never or unset", os.Getenv("JITLLM_NARROWROW_JOINT"))
	}
	open := func(tc func(*gpu.Config)) arm {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, JointSteps: js}))
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, Sessions: slices.Max(counts) + 1, tierConfig: tc})
		if err != nil {
			e.Close()
			t.Fatalf("loading onto %v: %v", devs, err)
		}
		return arm{e, lm}
	}
	a, c, b := open(keep), open(keep), open(func(*gpu.Config) {})
	defer a.e.Close()
	defer c.e.Close()
	defer b.e.Close()
	type place struct{ blocks, width, step int }
	placed := func(x arm) place {
		var p place
		x.lm.inst.With(func(in *engine.Instance) { p.blocks, p.step = in.GPULayers(), in.StepRows() })
		if g := x.lm.gpuTier(); g != nil {
			p.width = g.Stats().ReservedRows
		}
		return p
	}
	pa, pc, pb := placed(a), placed(c), placed(b)
	nl := a.lm.m.Cfg.NLayer
	t.Logf("%v: blocks on the card A %d, A' %d, B %d of %d; reserved width A %d, A' %d, B %d; steps of A %d, A' %d, B %d rows",
		devs, pa.blocks, pc.blocks, pb.blocks, nl, pa.width, pc.width, pb.width, pa.step, pc.step, pb.step)
	if pa != pc {
		t.Fatalf("A and A' placed differently: the A/A is no control, and the row is refused")
	}

	words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", promptLen)
	ids := a.lm.m.Vocab.Encode(words, true)[:promptLen]
	type sample struct{ ttft, tps float64 }
	gen := func(x arm, n, r int) sample {
		var wg sync.WaitGroup
		ttft := make([]float64, n)
		errs := make([]error, n)
		start := time.Now()
		var mu sync.Mutex
		var last time.Time
		for i := range n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				p := slices.Clone(ids)
				p[1], p[2] = int32(1000+r), int32(2000+i)
				got := 0
				errs[i] = x.e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
					MaxTokens: genLen, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
					if ev.Kind == EventToken && ev.Token.ID >= 0 {
						now := time.Now()
						if got == 0 {
							ttft[i] = now.Sub(start).Seconds()
						}
						got++
						mu.Lock()
						if now.After(last) {
							last = now
						}
						mu.Unlock()
					}
					return nil
				})
				if errs[i] == nil && got != genLen {
					errs[i] = fmt.Errorf("%d of %d tokens", got, genLen)
				}
			}()
		}
		wg.Wait()
		for i, err := range errs {
			if err != nil {
				t.Fatalf("generate %d of %d: %v", i, n, err)
			}
		}
		var sum float64
		for _, v := range ttft {
			sum += v
		}
		return sample{sum / float64(n), float64(n*genLen) / last.Sub(start).Seconds()}
	}
	// A round's sample is the median of reps runs: how concurrent requests'
	// arrivals fall against the step loop's steps moves one run's TTFT by up
	// to a step, and a run now and then reads twice the others.
	// Each run's figures are kept for the round's log, so a cell's spread
	// can be read run by run.
	runs := func(x arm, n, r int) (sample, string) {
		var tt, tp []float64
		var each strings.Builder
		for k := range reps {
			s := gen(x, n, r*reps+k)
			tt, tp = append(tt, s.ttft), append(tp, s.tps)
			fmt.Fprintf(&each, " %.1fms/%.1f", s.ttft*1e3, s.tps)
		}
		slices.Sort(tt)
		slices.Sort(tp)
		return sample{tt[len(tt)/2], tp[len(tp)/2]}, each.String()
	}

	lk := &rowLock{path: lockPath, quiet: quiet}
	round := func(body func(waited time.Duration)) {
		waited, release := lk.take(t)
		defer release()
		for start := time.Now(); time.Since(start) < soak; {
			gen(a, 1, -3)
			gen(c, 1, -3)
			gen(b, 1, -3)
		}
		body(waited)
	}

	type series struct {
		label  string
		n      int
		ab     bool
		x, y   arm
		px, py place
		sx, sy []sample
		ttft   []float64
		tps    []float64
	}
	report := func(s *series) {
		row := func(what string, r []float64, f func(sample) float64, unit string) bool {
			med, q1, q3 := ratioMedian(r)
			ok := med != 0 && (q3-q1)/med <= 0.10
			t.Logf("%s, %d session(s): %s second/first %.4f IQR %.4f (IQR/median %.4f%s); first %.4g %s, second %.4g %s; %d rounds, %d prompt tokens, %d generated each; blocks on the card %d and %d of %d, widths %d and %d",
				s.label, s.n, what, med, q3-q1, (q3-q1)/med, map[bool]string{true: "", false: ", REFUSED"}[ok],
				medianOf(s.sx, f), unit, medianOf(s.sy, f), unit, rounds, promptLen, genLen, s.px.blocks, s.py.blocks, nl, s.px.width, s.py.width)
			return ok
		}
		ok := row("TTFT", s.ttft, func(v sample) float64 { return v.ttft * 1000 }, "ms")
		ok = row("tok/s", s.tps, func(v sample) float64 { return v.tps }, "tok/s") && ok
		if !ok {
			t.Errorf("%s, %d session(s): a ratio's IQR/median is over 0.10: the row is refused", s.label, s.n)
		}
	}
	type rates struct {
		n    int
		a, b float64
	}
	var got []rates
	orders := [6][3]int{{0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {2, 0, 1}, {1, 0, 2}}
	// Each arm runs as it ships, its placement included: where history
	// sends blocks home and room brings them back, those moves are part of
	// what its rate costs, and the row measures them rather than refusing
	// them. Each arm's moves in its runs at each count, and the placements
	// they leave, are tallied over the pass and logged beside its ratios.
	names := [3]string{"A", "A'", "B"}
	loadPlace := [3]place{pa, pc, pb}
	movesOf := func(x arm) (moved, back int) {
		x.lm.inst.With(func(in *engine.Instance) { moved, back = in.Relocations(), in.Reclaims()+in.Reoffers() })
		return
	}
	type churn struct {
		off, back int
		left      map[place]int
	}
	for pass := 1; pass <= passes; pass++ {
		var ss []*series
		for _, n := range counts {
			ss = append(ss,
				&series{label: fmt.Sprintf("pass %d A/A", pass), n: n, x: a, y: c},
				&series{label: fmt.Sprintf("pass %d A/B", pass), n: n, ab: true, x: a, y: b})
		}
		for _, n := range counts {
			for _, x := range []arm{a, c, b} {
				gen(x, n, -2)
			}
		}
		for j, x := range []arm{a, c, b} {
			if now := placed(x); now != loadPlace[j] {
				moved, back := movesOf(x)
				t.Logf("pass %d: %s's warm-ups moved its placement from %+v at the load to %+v (%d blocks moved off the card, %d brought back so far)",
					pass, names[j], loadPlace[j], now, moved, back)
			}
		}
		moves := make([][3]churn, len(counts))
		for i := range moves {
			for j := range moves[i] {
				moves[i][j].left = map[place]int{}
			}
		}
		for _, s := range ss {
			s.px, s.py = placed(s.x), placed(s.y)
		}
		for r := first; r < first+rounds; r++ {
			round(func(waited time.Duration) {
				held := time.Now()
				for i, n := range counts {
					var got [3]sample
					var each [3]string
					for _, j := range orders[r%len(orders)] {
						x := []arm{a, c, b}[j]
						off0, back0 := movesOf(x)
						got[j], each[j] = runs(x, n, r)
						off1, back1 := movesOf(x)
						m := &moves[i][j]
						m.off, m.back = m.off+off1-off0, m.back+back1-back0
						m.left[placed(x)]++
					}
					t.Logf("pass %d round %d, %d session(s), TTFT/tok/s of each run: A%s; A'%s; B%s", pass, r+1, n, each[0], each[1], each[2])
					for k, s := range ss[2*i : 2*i+2] {
						u, v := got[0], got[1+k]
						s.sx, s.sy = append(s.sx, u), append(s.sy, v)
						s.ttft = append(s.ttft, v.ttft/u.ttft)
						s.tps = append(s.tps, v.tps/u.tps)
					}
				}
				t.Logf("pass %d round %d of %d: %s waiting for the lock and the quiet cores, %s of samples", pass, r+1, first+rounds, waited.Round(time.Second), time.Since(held).Round(time.Second))
			})
		}
		for j, x := range []arm{a, c, b} {
			st := x.lm.loop.pb()
			var ch strings.Builder
			for _, c := range st.Choices {
				fmt.Fprintf(&ch, " %d rows: settled %v joint %v, %d probes, joint %.2f ms, separate %.2f ms;", c.Rows, c.Settled, c.Joint, c.Probes, c.JointStepMillis, c.SeparateStepMillis)
			}
			t.Logf("pass %d, %s's step loop: %d steps, %d joint, %d separate;%s", pass, names[j], st.Steps, st.JointSteps, st.SeparateSteps, ch.String())
		}
		for i, n := range counts {
			for j := range names {
				m := moves[i][j]
				t.Logf("pass %d, %d session(s), %s: %d blocks moved off the card and %d brought back in its runs; the placements its rounds left, with how many rounds left each: %v",
					pass, n, names[j], m.off, m.back, m.left)
			}
		}
		for _, s := range ss {
			report(s)
			if s.ab {
				got = append(got, rates{s.n, medianOf(s.sx, func(v sample) float64 { return v.tps }), medianOf(s.sy, func(v sample) float64 { return v.tps })})
			}
		}
	}

	hd, err := probe.Host()
	if err != nil {
		t.Fatalf("the host's read wall: %v", err)
	}
	a.e.Close()
	c.e.Close()
	b.e.Close()
	other := otherProgram(t, spec)
	gd, err := probe.GPU(other)
	other.Close()
	if err != nil {
		t.Fatalf("the card's read wall: %v", err)
	}
	perTok := float64(a.lm.m.BytesPerToken())
	for _, r := range got {
		for j, name := range []string{"A", "B"} {
			rate := []float64{r.a, r.b}[j]
			gbs := perTok * rate / float64(r.n) / 1e9
			t.Logf("%d session(s) %s: %.4f GB of weights a step x %.2f steps/s (%.2f tok/s) = %.2f GB/s = %.1f%% of the card's %.2f GB/s read wall (probe.GPU), %.1f%% of the host's %.2f (probe.Host); %d of %d blocks on the card",
				r.n, name, perTok/1e9, rate/float64(r.n), rate, gbs, 100*gbs/(gd.Bandwidth/1e9), gd.Bandwidth/1e9, 100*gbs/(hd.Bandwidth/1e9), hd.Bandwidth/1e9,
				[]int{pa.blocks, pb.blocks}[j], nl)
		}
	}
}
