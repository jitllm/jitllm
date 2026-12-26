package bench

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"os"
	"sort"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestTwoSessionRow is a row, not a floor: one session decodes on a card, a
// step a token, while a second session leasing the same instance prefills a
// prompt with a picture in one call (Session.Run, PrefillMixed), against a control whose second session prefills a
// text prompt of as many positions. Per arm it logs the second session's
// TTFT, the decoder's worst gap between tokens across that prefill and its
// rate over it. The arms alternate ABBA round by round (RULE 2); A/A runs
// the picture arm on both sides.
//
// JITLLM_ROW_TWOSESSION=1 runs it; JITLLM_ROW_MODEL names the container
// (default Qwen2.5-VL-3B-Instruct-Q4_K_M-vlm.jlm), JITLLM_ROW_ROUNDS the
// rounds (default 24), JITLLM_ROW_AA=1 the A/A control, JITLLM_ROW_W and
// JITLLM_ROW_H the picture's size (default 640x480).
func TestTwoSessionRow(t *testing.T) {
	if os.Getenv("JITLLM_ROW_TWOSESSION") != "1" {
		t.Skip("a row: JITLLM_ROW_TWOSESSION=1 runs it")
	}
	name := envOr("JITLLM_ROW_MODEL", "Qwen2.5-VL-3B-Instruct-Q4_K_M-vlm.jlm")
	rounds := envInt("JITLLM_ROW_ROUNDS", 24)
	w, h := envInt("JITLLM_ROW_W", 640), envInt("JITLLM_ROW_H", 480)
	aa := os.Getenv("JITLLM_ROW_AA") == "1"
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
		// As the server opens a card: two sessions, and steps' scratch
		// reserved at placement.
		gpu.WithConfig(func(c *gpu.Config) { c.Sessions, c.StepRows = 2, engine.MaxStepRows }))
	if err != nil || g == nil {
		t.Fatalf("NO CARD (%v): this row proved nothing", err)
	}
	defer g.Close()
	const maxSeq = 2048
	in := testInstance(t, m, maxSeq, engine.WithDevices(spec))
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if in.GPULayers() != m.Cfg.NLayer || !in.HeadOnDevice() {
		t.Fatalf("%d of %d blocks on the card, head there %v: %s", in.GPULayers(), m.Cfg.NLayer, in.HeadOnDevice(), g.Err())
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
	n := r.picturePositions(0)
	r.text = r.textOf(n)
	t.Logf("%s on %s: picture %dx%d, prompt %d positions; text control %d tokens", name, g.Name(), w, h, n, len(r.text))
	// Two untimed rounds of each arm: the picture's blocks are placed at its
	// first encode, and every form at its first step.
	for i := range 2 {
		r.round(true, -1-i)
		r.round(false, -1-i)
	}
	t.Logf("after the warm rounds the card holds %v of the model's %d blocks (%d of them the text's)", g.Placed(), len(m.Layers), m.Cfg.NLayer)
	arms := [2]bool{true, false}
	label := [2]string{"P", "T"}
	if aa {
		arms[1] = true
		label[1] = "P'"
	}
	var ttft, stall, rate [][2]float64
	for k := range rounds {
		var got [2]twoSessionSample
		order := [2]int{0, 1}
		if k%4 == 1 || k%4 == 2 {
			order = [2]int{1, 0}
		}
		for _, a := range order {
			got[a] = r.round(arms[a], k)
			t.Logf("round %d arm %s: ttft %.1f ms, worst gap %.1f ms, %.1f tok/s over the prefill (%d tokens), %.1f tok/s alone",
				k, label[a], got[a].ttft, got[a].stall, got[a].rate, got[a].inWin, got[a].alone)
		}
		ttft = append(ttft, [2]float64{got[0].ttft, got[1].ttft})
		stall = append(stall, [2]float64{got[0].stall, got[1].stall})
		rate = append(rate, [2]float64{got[0].rate, got[1].rate})
	}
	for _, q := range []struct {
		name string
		v    [][2]float64
	}{{"ttft", ttft}, {"worst gap", stall}, {"tok/s over the prefill", rate}} {
		t.Logf("%s %s/%s: %s", q.name, label[0], label[1], ratioLine(q.v))
	}
}

type twoSessionRig struct {
	t      *testing.T
	m      *model.Model
	pool   *engine.Pool
	maxSeq int
	w, h   int
	text   []int32
}

type twoSessionSample struct {
	ttft, stall, rate, alone float64
	inWin                    int
}

// picture is a w x h picture that differs per round, so nothing restores
// or reuses another round's rows.
func (r *twoSessionRig) picture(round int) image.Image {
	img := image.NewNRGBA(image.Rect(0, 0, r.w, r.h))
	for y := range r.h {
		for x := range r.w {
			img.SetNRGBA(x, y, color.NRGBA{uint8(x * 255 / r.w), uint8(y * 255 / r.h), uint8((x + y + 7*round) & 255), 255})
		}
	}
	return img
}

func (r *twoSessionRig) pictureSpans(round int) []model.Span {
	r.t.Helper()
	sp, err := r.m.PictureSpan(r.picture(round))
	if err != nil {
		r.t.Fatal(err)
	}
	msgs := []model.ChatMessage{{Role: "user", Content: "Describe this picture in detail.", Images: 1}}
	spans, err := r.m.ChatSpans(msgs, []model.Span{sp}, nil, model.ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		r.t.Fatal(err)
	}
	return spans
}

func (r *twoSessionRig) picturePositions(round int) int {
	return model.SpanPositions(r.pictureSpans(round), r.m.Cfg.NEmbd)
}

// textOf is n tokens of plain prose.
func (r *twoSessionRig) textOf(n int) []int32 {
	var toks []int32
	for len(toks) < n {
		toks = append(toks, r.m.Vocab.Encode(fmt.Sprintf("Paragraph %d. The harbour was quiet in the early morning, and the boats rocked slowly against the stone wall while the gulls circled overhead. ", len(toks)), len(toks) == 0)...)
	}
	return toks[:n]
}

func (r *twoSessionRig) session() *engine.Session {
	r.t.Helper()
	s, err := r.pool.NewSession(r.maxSeq)
	if err != nil {
		r.t.Fatal(err)
	}
	if err := s.Acquire(context.Background(), engine.PhasePrefill); err != nil {
		r.t.Fatal(err)
	}
	return s
}

func argmaxOf(lg []float32) int32 {
	best := 0
	for i, v := range lg {
		if v > lg[best] {
			best = i
		}
	}
	return int32(best)
}

// round runs one sample: the decoder steps while the second session's
// prompt -- the picture's when pic, the text control's otherwise -- runs as
// one step.
func (r *twoSessionRig) round(pic bool, k int) twoSessionSample {
	t := r.t
	ctx := context.Background()
	d := r.session()
	defer d.Close()
	var tok int32
	if err := d.Run(ctx, engine.PhasePrefill, func(in *engine.Instance) error {
		lg, err := in.Prefill(r.m.Vocab.Encode("Once upon a time, in a small village by the sea,", true))
		tok = argmaxOf(lg)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if err := d.Acquire(ctx, engine.PhaseGenerate); err != nil {
		t.Fatal(err)
	}
	var spans []model.Span
	if pic {
		spans = r.pictureSpans(k + 1000)
	} else {
		spans = []model.Span{{Tokens: r.text}}
	}
	p := r.session()
	defer p.Close()
	var (
		stamps []time.Time
		end    atomic.Int64
		warm   = make(chan struct{})
		done   = make(chan error, 1)
	)
	const warmTokens, most = 16, 1500
	go func() {
		after := 0
		for len(stamps) < most {
			out, err := engine.StepRuns([]engine.Run{{Session: d, Tokens: []int32{tok}, Logits: true}})
			if err != nil {
				if len(stamps) < warmTokens {
					close(warm)
				}
				done <- err
				return
			}
			now := time.Now()
			stamps = append(stamps, now)
			tok = argmaxOf(out[0])
			if len(stamps) == warmTokens {
				close(warm)
			}
			// Two of the decoder's tokens after the prefill ends, so the gap
			// that straddles its end closes.
			if e := end.Load(); e != 0 && now.UnixNano() > e {
				if after++; after == 2 {
					done <- nil
					return
				}
			}
		}
		done <- fmt.Errorf("the decoder reached %d tokens before the prefill ended", most)
	}()
	<-warm
	t0 := time.Now()
	if err := p.Run(ctx, engine.PhasePrefill, func(in *engine.Instance) error {
		_, err := in.PrefillMixed(spans...)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	t1 := time.Now()
	end.Store(t1.UnixNano())
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	var s twoSessionSample
	s.ttft = ms(t1.Sub(t0))
	var gaps []float64
	prev := time.Time{}
	for _, st := range stamps {
		if !prev.IsZero() {
			if st.After(t0) && prev.Before(t1) {
				s.stall = max(s.stall, ms(st.Sub(prev)))
			}
			if st.Before(t0) {
				gaps = append(gaps, ms(st.Sub(prev)))
			}
		}
		if st.After(t0) && !st.After(t1) {
			s.inWin++
		}
		prev = st
	}
	s.rate = float64(s.inWin) / t1.Sub(t0).Seconds()
	sort.Float64s(gaps)
	if len(gaps) > 0 {
		s.alone = 1000 / gaps[len(gaps)/2]
	}
	return s
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

// ratioLine is the median of per-round ratios a/b with its IQR, and each
// arm's median.
func ratioLine(v [][2]float64) string {
	var rs, as, bs []float64
	for _, p := range v {
		as, bs = append(as, p[0]), append(bs, p[1])
		if p[1] != 0 {
			rs = append(rs, p[0]/p[1])
		}
	}
	if len(rs) == 0 {
		return "no ratios"
	}
	med, q1, q3 := ratioMedian(rs)
	sort.Float64s(as)
	sort.Float64s(bs)
	return fmt.Sprintf("median ratio %.4f, IQR %.4f-%.4f (IQR/median %.3f), n=%d; arm medians %.2f and %.2f",
		med, q1, q3, (q3-q1)/med, len(rs), as[len(as)/2], bs[len(bs)/2])
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func envInt(k string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(k)); err == nil && v > 0 {
		return v
	}
	return def
}
