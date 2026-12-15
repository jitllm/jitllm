package bench

import (
	"context"
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestSampledRowsStep times a decode step of R sessions leasing one
// instance on one card, every block and the head placed, as the server's
// step loop takes it: the rows sampled at temperature 0.8 (top-k 40, top-p
// 0.95, a seed each) against the same rows greedy, and the sampled rows'
// two ways to their tokens -- drawn in the step (engine.Run.Draw) and their
// logits read back and drawn on the host one row after another, each row
// holding the instance for its draw. Paired and interleaved (RULE 2): the
// arms take turns round by round, their order alternating, and each ratio
// is the median of the rounds' with its IQR. The card's read bytes per
// step are counted, not timed.
func TestSampledRowsStep(t *testing.T) {
	path := testmodels.Path("Meta-Llama-3.1-8B-Instruct-Q4_K_M.jlm")
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS) -- this measurement proved nothing", err)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	g, err := gpu.OpenWith(gpu.WithAdmit(testdevices.Admit()), gpu.WithDevices(testdevices.Like(t, "cuda:0")))
	if err != nil || g == nil {
		t.Skipf("NO DEVICE (%v): this measurement proved nothing", err)
	}
	defer g.Close()
	for _, R := range []int{8, 32} {
		t.Run(fmt.Sprint("R", R), func(t *testing.T) { sampledRows(t, m, g, R) })
	}
}

func sampledRows(t *testing.T, m *model.Model, g *gpu.GPU, R int) {
	const rounds, iters, capacity = 24, 16, 96
	ctx := context.Background()
	in := testInstance(t, m, capacity)
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if in.GPULayers() != m.Cfg.NLayer || !in.HeadOnDevice() {
		t.Fatalf("%d of %d blocks on the card, head there %v: %s", in.GPULayers(), m.Cfg.NLayer, in.HeadOnDevice(), g.Err())
	}
	pool := engine.NewPool()
	if err := pool.Serve(in, R); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := pool.Unserve(in); err != nil {
			t.Error(err)
		}
	}()
	texts := []string{"Once upon a time", "The capital of France is", "def fibonacci(n):", "In 1905, Albert Einstein",
		"The best way to learn a language", "Q: What is the boiling point of water?\nA:"}
	prompts := make([][]int32, R)
	sess := make([]*engine.Session, R)
	smp := make([]engine.Sampler, R)
	for i := range R {
		prompts[i] = m.Vocab.Encode(fmt.Sprintf("%s (%d)", texts[i%len(texts)], i), true)
		s, err := pool.NewSession(capacity)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		sess[i] = s
	}
	next := make([]int32, R)
	runs := make([]engine.Run, R)
	vocab := uint64(m.Cfg.NVocab)
	type arm struct {
		name       string
		draw, host bool
		read       uint64
		steps      int
	}
	arms := []*arm{{name: "greedy"}, {name: "sampled, drawn in the step", draw: true}, {name: "sampled, read back", host: true}}
	// start puts every session back at its prompt, untimed.
	start := func(a *arm) {
		for i, s := range sess {
			smp[i] = engine.Sampler{Temp: 0.8, TopK: 40, TopP: 0.95, Seed: int64(1 + i)}
			smp[i].Prime(prompts[i])
			if err := s.Run(ctx, engine.PhasePrefill, func(in *engine.Instance) error {
				in.Reset()
				lg, err := in.Prefill(prompts[i])
				if err != nil {
					return err
				}
				next[i], err = in.Sample(nil, lg)
				return err
			}); err != nil {
				t.Fatal(err)
			}
		}
	}
	step := func(a *arm) {
		for i, s := range sess {
			if err := s.Acquire(ctx, engine.PhaseGenerate); err != nil {
				t.Fatal(err)
			}
			runs[i] = engine.Run{Session: s, Tokens: next[i : i+1], Logits: true, Argmax: !a.draw && !a.host}
			if a.draw {
				runs[i].Draw = &smp[i]
			}
		}
		_, b0 := g.Counters().HostReads()
		out, err := engine.StepRuns(runs)
		if err != nil {
			t.Fatal(err)
		}
		_, b1 := g.Counters().HostReads()
		a.read += b1 - b0
		a.steps++
		for i, s := range sess {
			if out[i] == nil {
				tok, ok := s.StepArgmax()
				if !ok {
					t.Fatalf("%s: row %d has neither logits nor a token", a.name, i)
				}
				next[i] = tok
			} else {
				in, err := s.Hold(ctx, engine.PhaseGenerate)
				if err != nil {
					t.Fatal(err)
				}
				var sm *engine.Sampler
				if a.draw || a.host {
					sm = &smp[i]
				}
				next[i], err = in.Sample(sm, out[i])
				s.Unhold(in)
				if err != nil {
					t.Fatal(err)
				}
			}
			if a.draw || a.host {
				smp[i].Observe(next[i])
			}
		}
	}
	timed := func(a *arm) time.Duration {
		start(a)
		t0 := time.Now()
		for range iters {
			step(a)
		}
		return time.Since(t0)
	}
	for _, a := range arms {
		timed(a)
		a.read, a.steps = 0, 0
	}
	per := make([][]time.Duration, len(arms))
	for r := range rounds {
		order := slices.Clone(arms)
		if r%2 == 1 {
			slices.Reverse(order)
		}
		for _, a := range order {
			d := timed(a)
			k := slices.Index(arms, a)
			per[k] = append(per[k], d)
		}
	}
	for k, a := range arms {
		t.Logf("%s, R=%d: median %.3f ms a step, %.1f KB read back a step (a row of logits is %.1f KB)",
			a.name, R, float64(medianD(per[k]))/1e6/iters, float64(a.read)/float64(a.steps)/1e3, float64(4*vocab)/1e3)
	}
	ratio := func(b, a int) {
		rs := make([]float64, rounds)
		for r := range rounds {
			rs[r] = float64(per[b][r]) / float64(per[a][r])
		}
		med, q1, q3 := ratioMedian(rs)
		verdict := ""
		if (q3-q1)/med > 0.10 {
			verdict = "  UNSTABLE -- do not quote this"
		}
		t.Logf("%s against %s, R=%d: median %.4fx of its step time (IQR %.4f-%.4f, IQR/median %.1f%%, n=%d)%s",
			arms[b].name, arms[a].name, R, med, q1, q3, 100*(q3-q1)/med, rounds, verdict)
	}
	ratio(1, 0)
	ratio(2, 0)
	ratio(1, 2)
}
