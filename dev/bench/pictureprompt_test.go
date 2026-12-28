package bench

import (
	"context"
	"fmt"
	"os"
	"sort"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestPicturePromptRow is one sample of the placement row, a process each:
// the instance made once with every block offered to the card (paged where
// the card does not hold the model), one unmeasured prompt, then k prompts,
// each on a fresh session with a picture of its own, timed to the
// prompt's logits (TTFT) and then over n decoded tokens. It prints one ROW
// line with the k prompts' median TTFT and median tok/s: a warm instance's
// fresh-session figures, not a cold first run. A script alternates two
// binaries' processes ABBA and takes the per-pair ratios (RULE 2).
//
// JITLLM_ROW_PICTUREPROMPT=1 runs it; JITLLM_ROW_MODEL, JITLLM_ROW_W and
// JITLLM_ROW_H as TestTwoSessionRow's; JITLLM_ROW_K the prompts (default
// 5), JITLLM_ROW_N the decoded tokens (default 32). JITLLM_ROW_TEXT=1 runs
// a text prompt of as many positions in place of the picture's.
func TestPicturePromptRow(t *testing.T) {
	if os.Getenv("JITLLM_ROW_PICTUREPROMPT") != "1" {
		t.Skip("a row: JITLLM_ROW_PICTUREPROMPT=1 runs it")
	}
	name := envOr("JITLLM_ROW_MODEL", "Qwen2.5-VL-3B-Instruct-Q4_K_M-vlm.jlm")
	w, h := envInt("JITLLM_ROW_W", 640), envInt("JITLLM_ROW_H", 480)
	k, n := envInt("JITLLM_ROW_K", 5), envInt("JITLLM_ROW_N", 32)
	text := os.Getenv("JITLLM_ROW_TEXT") == "1"
	path := testmodels.Path(name)
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS) -- this row proved nothing", err)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	spec := testdevices.Like(t, "cuda:0")
	g, err := gpu.OpenWith(gpu.WithAdmit(testdevices.Admit()), gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.Sessions, c.StepRows = 2, engine.MaxStepRows }))
	if err != nil || g == nil {
		t.Fatalf("NO CARD (%v): this row proved nothing", err)
	}
	defer g.Close()
	const maxSeq = 2048
	t0 := time.Now()
	in := testInstance(t, m, maxSeq, engine.WithDevices(spec))
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mk := ms(time.Since(t0))
	if in.GPULayers() == 0 {
		t.Fatalf("no block on the card: %s", g.Err())
	}
	pool := engine.NewPool()
	if err := pool.Serve(in, 0); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := pool.Unserve(in); err != nil {
			t.Error(err)
		}
	}()
	r := &twoSessionRig{t: t, m: m, pool: pool, maxSeq: maxSeq, w: w, h: h}
	pos := r.picturePositions(0)
	if text {
		r.text = r.textOf(pos)
	}
	prompt := func(round int) (ttft, rate float64) {
		spans := []model.Span{{Tokens: r.text}}
		if !text {
			spans = r.pictureSpans(round)
		}
		ctx := context.Background()
		s := r.session()
		defer s.Close()
		var tok int32
		t0 := time.Now()
		if err := s.Run(ctx, engine.PhasePrefill, func(in *engine.Instance) error {
			lg, err := in.PrefillMixed(spans...)
			tok = argmaxOf(lg)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		ttft = ms(time.Since(t0))
		if err := s.Acquire(ctx, engine.PhaseGenerate); err != nil {
			t.Fatal(err)
		}
		t1 := time.Now()
		for range n {
			out, err := engine.StepRuns([]engine.Run{{Session: s, Tokens: []int32{tok}, Logits: true}})
			if err != nil {
				t.Fatal(err)
			}
			tok = argmaxOf(out[0])
		}
		return ttft, float64(n) / time.Since(t1).Seconds()
	}
	prompt(-1)
	ttfts, rates := make([]float64, k), make([]float64, k)
	for i := range k {
		ttfts[i], rates[i] = prompt(i)
	}
	med := func(v []float64) float64 {
		c := append([]float64(nil), v...)
		sort.Float64s(c)
		return c[len(c)/2]
	}
	fmt.Printf("ROW make %.1f ttft %.1f tok/s %.2f k %d positions %d text %v blocks %d of %d head %v placed %v ttfts %.0f\n",
		mk, med(ttfts), med(rates), k, pos, text, in.GPULayers(), m.Cfg.NLayer, in.HeadOnDevice(), g.Placed(), ttfts)
}
