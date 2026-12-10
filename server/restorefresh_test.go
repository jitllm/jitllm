package server

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/model"
)

// TestARestoredPromptAnswersAsTheComputedOne: on the host, a chat prompt run
// on an engine with the memory cache, the same prompt again (every position
// and its logits restored), and the chat with a turn appended (its first
// message's positions restored, the rest computed) each answer as an engine
// with no cache: the same token ids, and every step's logits bit for bit.
// Qwen3-0.6B's greedy answer to this prompt has a near tie at its 26th token
// (" the" over " you" by 0.005 nats), so a restore that is merely close parts
// there. Against a step loop that runs a restored prompt's last position again
// as a row of one -- another form than the prefill that stored it -- the
// repeat's logits part from its first token and its ids at the tie.
func TestARestoredPromptAnswersAsTheComputedOne(t *testing.T) {
	const name, gen = "Qwen3-0.6B-Q8_0.jlm", 40
	host := LoadOptions{DeviceIDs: []string{"cpu"}}
	cold, clm := ttftEngine(t, name, Config{NoMemCache: true}, host)
	warm, wlm := ttftEngine(t, name, Config{MemCacheBytes: 256 << 20}, host)
	if wlm.ttft.store == nil || clm.ttft.store != nil {
		t.Fatal("NoMemCache did not select the arms: the store is on in both or neither")
	}
	if wlm.loop == nil || clm.loop == nil {
		t.Fatal("a host model has no step loop: this gate would not run the batched restore")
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
	run := func(e *Engine, lm *LoadedModel, o GenerateOptions) (answer, [][]float32) {
		var lgs [][]float32
		lm.loop.sampleTap = func(_ float64, lg []float32, _ int32) { lgs = append(lgs, slices.Clone(lg)) }
		defer func() { lm.loop.sampleTap = nil }()
		return generate(t, e, o), lgs
	}
	for i, o := range []GenerateOptions{first, first, turn} {
		want, wantLg := run(cold, clm, o)
		got, gotLg := run(warm, wlm, o)
		if !want.batched || !got.batched {
			t.Fatalf("request %d did not run as a row of the step loop (cold %v, warm %v)", i, want.batched, got.batched)
		}
		if len(gotLg) < len(got.ids) || len(wantLg) < len(want.ids) {
			t.Fatalf("request %d: the tap saw %d and %d steps for %d and %d tokens", i, len(gotLg), len(wantLg), len(got.ids), len(want.ids))
		}
		tie := float32(1)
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
		if !slices.Equal(want.ids, got.ids) {
			t.Fatalf("request %d (%d of %d positions restored): with the cache %v, without %v",
				i, got.started, got.promptTokens, got.ids, want.ids)
		}
		if i == 0 && tie >= 0.01 {
			t.Fatalf("the answer's nearest tie is %g logits apart: the prompt no longer has the near tie this gate needs", tie)
		}
		switch {
		case i == 0 && got.started != 0:
			t.Fatalf("the first request restored %d positions from an empty store", got.started)
		case i == 1 && got.started != got.promptTokens:
			t.Fatalf("the repeated prompt restored %d of its %d positions, want all", got.started, got.promptTokens)
		case i == 2 && (got.started == 0 || got.started >= got.promptTokens):
			t.Fatalf("the appended turn restored %d of its %d positions, want its first message's", got.started, got.promptTokens)
		}
		t.Logf("request %d: %d of %d positions restored; %d tokens and their logits identical",
			i, got.started, got.promptTokens, len(got.ids))
	}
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
