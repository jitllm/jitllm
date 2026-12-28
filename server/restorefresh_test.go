package server

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestARestoredPromptAnswersAsTheComputedOne: a chat prompt run on an engine
// with the memory cache, the same prompt again (every position and its logits
// restored), the chat with a turn appended (its first message's positions
// restored, the rest computed), that turn's ids with one more token (restored
// to a restore point, the rest computed), and its ids to one row past that
// point (all but the last two rows restored, which run as the chunk they
// were) each answer as an engine with no
// cache: the same
// token ids, and every step's logits bit for bit -- on the host and with the
// model on a card in its float forms. The card as shipped is held to the bits
// where nothing is computed after a restore (the first request and the
// repeated one); a restored tail runs as other rows than the whole prompt did,
// and a card with a matrix unit forms a count of rows its own way (RULE 8),
// each rounding its activations to int8 where its sums leave them, so those
// requests are held to the float forms' distributions on the same request: no
// further from them than maxSampledTV, or than the computed run itself stands
// where that is further. On the host, Qwen3-0.6B's greedy answer to this prompt has
// a near tie at its 26th token (" the" over " you" by 0.005 nats), so a
// restore that is merely close parts there. Against a step loop that runs a
// restored prompt's last position again as a row of one, or runs a restored
// prompt's one remaining row as a decode step -- another form than the
// prefill that computed it -- the logits part at the prompt's end.
func TestARestoredPromptAnswersAsTheComputedOne(t *testing.T) {
	for _, arm := range []string{"host", "card", "card-float"} {
		t.Run(arm, func(t *testing.T) {
			devs := []string{"cpu"}
			if arm != "host" {
				devs = testdevices.Take(t, 1, "cuda:0")
			}
			lo := LoadOptions{DeviceIDs: devs}
			if arm == "card-float" {
				lo.tierConfig = func(c *gpu.Config) { c.ComposedFloat = true }
			}
			restoredAnswers(t, lo, arm == "host", arm == "card")
		})
	}
}

func restoredAnswers(t *testing.T, where LoadOptions, host, shipped bool) {
	const name, gen = "Qwen3-0.6B-Q8_0.jlm", 40
	open := func(cfg Config) (*Engine, *LoadedModel) {
		path := modelPath(t, name)
		cfg.ModelDir, cfg.Version, cfg.DefaultMaxSeq = filepath.Dir(path), "test", 512
		e := New(admitConfig(cfg))
		t.Cleanup(e.Close)
		o := where
		o.Path, o.ModelID = path, "m"
		lm, err := e.LoadModel(o)
		if err != nil {
			testmodels.Missing(t, "loading %s onto %v: %v", name, where.DeviceIDs, err)
		}
		if !host && instBlocks(lm) != lm.m.Cfg.NLayer {
			t.Fatalf("the card holds %d of %d blocks", instBlocks(lm), lm.m.Cfg.NLayer)
		}
		return e, lm
	}
	cold, clm := open(Config{NoMemCache: true})
	warm, wlm := open(Config{MemCacheBytes: 256 << 20})
	if wlm.ttft.store == nil || clm.ttft.store != nil {
		t.Fatal("NoMemCache did not select the arms: the store is on in both or neither")
	}
	if wlm.loop == nil || clm.loop == nil {
		t.Fatal("the model has no step loop: this gate would not run the batched restore")
	}
	ask := "What colors do you get when you mix paint? Answer briefly."
	chat := func(msgs ...model.ChatMessage) GenerateOptions {
		return GenerateOptions{ModelID: "m", MaxTokens: gen, Sampling: &engine.Sampler{},
			Prompt: Prompt{Kind: PromptChat, Chat: &ChatInput{AddGenerationPrompt: true, Messages: msgs}}}
	}
	first := chat(model.ChatMessage{Role: "user", Content: ask})
	turn := chat(model.ChatMessage{Role: "user", Content: ask},
		model.ChatMessage{Role: "assistant", Content: "Sure, here is a short answer about that."},
		model.ChatMessage{Role: "user", Content: "Now say it again, but spell every word the British way."})
	turnIDs, err := warm.encode(wlm, turn.Prompt, "")
	if err != nil {
		t.Fatal(err)
	}
	run := func(e *Engine, lm *LoadedModel, o GenerateOptions) (answer, [][]float32) {
		var lgs [][]float32
		lm.loop.sampleTap = func(_ float64, lg []float32, _ int32) { lgs = append(lgs, slices.Clone(lg)) }
		defer func() { lm.loop.sampleTap = nil }()
		return generate(t, e, o), lgs
	}
	var flt *Engine
	var flm *LoadedModel
	if shipped {
		fw := where
		where.tierConfig = func(c *gpu.Config) { c.ComposedFloat = true }
		flt, flm = open(Config{NoMemCache: true})
		where = fw
	}
	var turnAnswer []int32
	point := 0
	for i, o := range []GenerateOptions{first, first, turn, {}, {}} {
		ids := func(p []int32) GenerateOptions {
			return GenerateOptions{ModelID: "m", MaxTokens: gen, Sampling: &engine.Sampler{}, Prompt: idsPrompt(p)}
		}
		switch i {
		case 3:
			o = ids(append(slices.Clone(turnIDs), turnAnswer[0]))
		case 4:
			o = ids(slices.Clone(turnIDs[:point+1]))
		}
		want, wantLg := run(cold, clm, o)
		got, gotLg := run(warm, wlm, o)
		switch i {
		case 2:
			turnAnswer = want.ids
		case 3:
			point = got.started
		}
		if !want.batched || !got.batched {
			t.Fatalf("request %d did not run as a row of the step loop (cold %v, warm %v)", i, want.batched, got.batched)
		}
		if len(gotLg) < len(got.ids) || len(wantLg) < len(want.ids) {
			t.Fatalf("request %d: the tap saw %d and %d steps for %d and %d tokens", i, len(gotLg), len(wantLg), len(got.ids), len(want.ids))
		}
		tie := float32(1)
		banded := shipped && i > 1
		if banded {
			ref, refLg := run(flt, flm, o)
			cf := parting(refLg, wantLg, ref.ids, want.ids)
			wf := parting(refLg, gotLg, ref.ids, got.ids)
			t.Logf("request %d: total variation from the float forms: computed %.4f, restored %.4f", i, cf, wf)
			if wf > max(maxSampledTV, cf) {
				t.Fatalf("request %d (%d of %d positions restored): the restored run is %.4f from the float forms, the computed one %.4f",
					i, got.started, got.promptTokens, wf, cf)
			}
			wantLg, gotLg = nil, nil
		}
		for k := range min(len(wantLg), len(gotLg)) {
			if !slices.Equal(wantLg[k], gotLg[k]) {
				worst := float32(0)
				for j, v := range wantLg[k] {
					worst = max(worst, abs32(gotLg[k][j]-v))
				}
				t.Fatalf("request %d (%d of %d positions restored): token %d's logits are up to %g from the computed run's",
					i, got.started, got.promptTokens, k, worst)
			}
			tie = min(tie, margin(wantLg[k]))
		}
		if !banded && !slices.Equal(want.ids, got.ids) {
			t.Fatalf("request %d (%d of %d positions restored): with the cache %v, without %v",
				i, got.started, got.promptTokens, got.ids, want.ids)
		}
		if host && i == 0 && tie >= 0.01 {
			t.Fatalf("the answer's nearest tie is %g logits apart: the prompt no longer has the near tie this gate needs", tie)
		}
		switch {
		case i == 0 && got.started != 0:
			t.Fatalf("the first request restored %d positions from an empty store", got.started)
		case i == 1 && got.started != got.promptTokens:
			t.Fatalf("the repeated prompt restored %d of its %d positions, want all", got.started, got.promptTokens)
		case i == 2 && (got.started == 0 || got.started >= got.promptTokens):
			t.Fatalf("the appended turn restored %d of its %d positions, want its first message's", got.started, got.promptTokens)
		case i == 3 && (got.started == 0 || got.started >= got.promptTokens-1):
			t.Fatalf("the turn with one more token restored %d of its %d positions, want a restore point short of it", got.started, got.promptTokens)
		case i == 4 && got.started != got.promptTokens-2:
			t.Fatalf("the prompt one row past its restore point restored %d of its %d positions, want all but the last two", got.started, got.promptTokens)
		}
		held := "tokens and their logits identical"
		if banded {
			held = "tokens, held to the float forms"
		}
		t.Logf("request %d: %d of %d positions restored; %d %s", i, got.started, got.promptTokens, len(got.ids), held)
	}
}

// parting is the most the distributions of two replies' steps part by, in
// total variation, up to the first step their tokens part.
func parting(a, b [][]float32, ai, bi []int32) (worst float64) {
	var x, y sampleTrace
	for s := range min(len(a), len(b), len(ai), len(bi)) {
		x.add(0, a[s], 0)
		y.add(0, b[s], 0)
		tv := 0.0
		for i := range x.probs[s] {
			tv += math.Abs(x.probs[s][i] - y.probs[s][i])
		}
		worst = max(worst, tv/2)
		if ai[s] != bi[s] {
			break
		}
	}
	return worst
}

func abs32(v float32) float32 { return max(v, -v) }

// margin is how far the largest logit stands above the next.
func margin(lg []float32) float32 {
	a, b := lg[0], lg[1]
	if b > a {
		a, b = b, a
	}
	for _, v := range lg[2:] {
		switch {
		case v > a:
			a, b = v, a
		case v > b:
			b = v
		}
	}
	return a - b
}
