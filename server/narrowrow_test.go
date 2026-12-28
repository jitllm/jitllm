package server

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/filelock"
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
// ("1,4,16"), that many generates at once on each arm of a pair, the order
// alternating, greedy, each a fresh prefill (NoMemCache): TTFT is the mean
// of the requests' first-token times and tok/s every token generated over
// the round's wall, each the mean of JITLLM_NARROWROW_REPS (3) runs. The A/A
// pair runs first, and JITLLM_NARROWROW_PASSES (2) passes of
// JITLLM_NARROWROW_ROUNDS (20) rounds run, each count its own ratios. A ratio is refused past an IQR/median of 0.10. JITLLM_NARROWROW_LOCK
// names a lock each round holds, retaken 15 s after its release;
// JITLLM_NARROWROW_QUIET a command each round waits to succeed;
// JITLLM_NARROWROW_SOAK (s) a soak inside the lock. The rate is given against
// the host's read wall (probe.Host) and the card's (probe.GPU), measured
// after the rounds.
func TestNarrowWidthRow(t *testing.T) {
	if os.Getenv("JITLLM_NARROWROW") == "" {
		t.Skip("JITLLM_NARROWROW is unset: this row measured nothing")
	}
	rounds := envInt("JITLLM_NARROWROW_ROUNDS", 20)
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
	open := func(tc func(*gpu.Config)) arm {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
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
	// A round's sample is the mean of reps runs: how concurrent requests'
	// arrivals fall against the step loop's steps moves one run's TTFT by up
	// to a step.
	runs := func(x arm, n, r int) sample {
		var m sample
		for k := range reps {
			s := gen(x, n, r*reps+k)
			m.ttft += s.ttft / float64(reps)
			m.tps += s.tps / float64(reps)
		}
		return m
	}

	const relock = 15 * time.Second
	var released time.Time
	round := func(x, y arm, n int, body func()) {
		if lockPath != "" {
			f, err := os.OpenFile(lockPath, os.O_RDWR|os.O_CREATE, 0o644)
			if err != nil {
				t.Fatalf("the measurement lock: %v", err)
			}
			defer f.Close()
			if !released.IsZero() {
				time.Sleep(relock - time.Since(released))
			}
			if err := filelock.Lock(f); err != nil {
				t.Fatalf("the measurement lock: %v", err)
			}
			defer func() { released = time.Now() }()
			defer filelock.Unlock(f)
		}
		for quiet != "" && exec.Command("sh", "-c", quiet).Run() != nil {
			time.Sleep(5 * time.Second)
		}
		for start := time.Now(); time.Since(start) < soak; {
			gen(x, n, -3)
			gen(y, n, -3)
		}
		body()
	}

	pair := func(label string, x, y arm, n int) (rateX, rateY float64) {
		px, py := placed(x), placed(y)
		gen(x, n, -2)
		gen(y, n, -2)
		var ttft, tps []float64
		var sx, sy []sample
		for r := range rounds {
			var u, v sample
			round(x, y, n, func() {
				if r%2 == 0 {
					u = runs(x, n, r)
					v = runs(y, n, r)
				} else {
					v = runs(y, n, r)
					u = runs(x, n, r)
				}
			})
			sx, sy = append(sx, u), append(sy, v)
			ttft = append(ttft, v.ttft/u.ttft)
			tps = append(tps, v.tps/u.tps)
		}
		if placed(x) != px || placed(y) != py {
			t.Fatalf("%s: the placements moved during the row: %+v -> %+v, %+v -> %+v", label, px, placed(x), py, placed(y))
		}
		row := func(what string, r []float64, f func(sample) float64, unit string) bool {
			med, q1, q3 := ratioMedian(r)
			ok := med != 0 && (q3-q1)/med <= 0.10
			t.Logf("%s, %d session(s): %s second/first %.4f IQR %.4f (IQR/median %.4f%s); first %.4g %s, second %.4g %s; %d rounds, %d prompt tokens, %d generated each; blocks on the card %d and %d of %d, widths %d and %d",
				label, n, what, med, q3-q1, (q3-q1)/med, map[bool]string{true: "", false: ", REFUSED"}[ok],
				medianOf(sx, f), unit, medianOf(sy, f), unit, rounds, promptLen, genLen, px.blocks, py.blocks, nl, px.width, py.width)
			return ok
		}
		ok := row("TTFT", ttft, func(s sample) float64 { return s.ttft * 1000 }, "ms")
		ok = row("tok/s", tps, func(s sample) float64 { return s.tps }, "tok/s") && ok
		if !ok {
			t.Errorf("%s, %d session(s): a ratio's IQR/median is over 0.10: the row is refused", label, n)
		}
		return medianOf(sx, func(s sample) float64 { return s.tps }), medianOf(sy, func(s sample) float64 { return s.tps })
	}
	type rates struct {
		n    int
		a, b float64
	}
	var got []rates
	for pass := 1; pass <= passes; pass++ {
		for _, n := range counts {
			pair(fmt.Sprintf("pass %d A/A", pass), a, c, n)
			ra, rb := pair(fmt.Sprintf("pass %d A/B", pass), a, b, n)
			got = append(got, rates{n, ra, rb})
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
