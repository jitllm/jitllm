package server

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
)

// TestAMaxTokensEndLeavesItsLastTokenUnrun: a generate that ends at its
// max_tokens keeps its last token and does not run it -- the engine's history
// is a position short of the Position it reports -- and a continue runs it
// first, so the continued reply and its log-probabilities are a fresh
// session's over the whole history, on the CPU and a card, through the step
// loop and the one-at-a-time path (an engine with no step loop,
// MaxBatchRows 1; a prompt of spans is a row of the loop too). A history that
// lost the token continues differently, or the gate could not see it lost.
//
// The CPU, and the card in its float forms, are held to the fresh session's
// tokens. The card as shipped is held to them within cardLogprobBand: the
// continue runs its prompt as a few rows and the fresh session inside one
// wide prefill, other forms summing in other orders (RULE 8), each rounding
// its activations to int8 where its sums leave them.
func TestAMaxTokensEndLeavesItsLastTokenUnrun(t *testing.T) {
	const gen = 6
	for _, arm := range []string{"cpu/loop", "cpu/alone", "card/loop", "card/alone", "card-float/loop", "card-float/alone"} {
		t.Run(arm, func(t *testing.T) {
			card, loop := strings.HasPrefix(arm, "card"), strings.HasSuffix(arm, "loop")
			float := strings.HasPrefix(arm, "card-float")
			shipped := card && !float
			devs := []string{"cpu"}
			if card {
				if !testdevices.Selected() {
					t.Skip("JITLLM_TEST_DEVICES selects no card: the card arm runs where one is given")
				}
				devs = testdevices.Take(t, 1, "cuda:0")
			}
			lo := LoadOptions{DeviceIDs: devs}
			if float {
				lo.tierConfig = func(c *gpu.Config) { c.ComposedFloat = true }
			}
			var cfg Config
			if !loop {
				cfg.MaxBatchRows = 1
			}
			e, lm, _ := loadedEngineWith(t, deviceModel, "m", lo, cfg)
			if (lm.loop != nil) != loop {
				t.Fatalf("%s: the model has a step loop %v", arm, lm.loop != nil)
			}
			steps := func() int64 {
				if lm.loop == nil {
					return 0
				}
				return lm.loop.stats.steps.Load()
			}
			run := func(o GenerateOptions) reply {
				var r reply
				o.Sampling, o.MaxTokens, o.Logprobs, o.TopLogprobs = &engine.Sampler{Temp: 0}, gen, true, 2
				if err := e.Generate(context.Background(), o, func(ev Event) error {
					switch {
					case ev.Kind == EventToken && ev.Token.ID >= 0:
						r.ids = append(r.ids, ev.Token.ID)
						r.lps = append(r.lps, ev.Token.Logprob.Logprob)
						r.top = append(r.top, ev.Token.Logprob.Top)
					case ev.Kind == EventFinished:
						r.fin = ev.Finished
					}
					return nil
				}); err != nil {
					t.Fatal(err)
				}
				if len(r.ids) != gen || r.fin == nil || r.fin.Reason != FinishMaxTokens {
					t.Fatalf("%d tokens, finished %+v: want %d ending at max_tokens", len(r.ids), r.fin, gen)
				}
				return r
			}
			session := func() *Session {
				s, err := e.CreateSession(SessionOptions{ModelID: "m"})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { e.CloseSession(s.id) })
				return s
			}
			prompt := func(ids []int32) Prompt {
				if loop {
					return Prompt{Kind: PromptIDs, IDs: ids}
				}
				return Prompt{Kind: PromptSpans, Spans: []model.Span{{Tokens: ids}}}
			}
			p, c := lm.m.Vocab.EncodeSpecial("Once upon a time", true), lm.m.Vocab.EncodeSpecial(" and then", true)

			s := session()
			s0 := steps()
			first := run(GenerateOptions{SessionID: s.id, Prompt: prompt(p)})
			if want := len(p) + gen; first.fin.Position != want || s.ms.Pos() != want-1 || int(s.snapPos.Load()) != want {
				t.Fatalf("after %d prompt tokens and %d generated: Position %d, the engine's %d, the session's %d; want %d, %d, %d",
					len(p), gen, first.fin.Position, s.ms.Pos(), s.snapPos.Load(), want, want-1, want)
			}
			if ran := steps() != s0; ran != loop {
				t.Fatalf("%s: the generate stepped the loop %v", arm, ran)
			}
			cont := run(GenerateOptions{SessionID: s.id, Prompt: prompt(c), Continue: true})
			if cont.fin.PromptTokens != len(c) {
				t.Fatalf("the continue reports %d prompt tokens, its prompt is %d", cont.fin.PromptTokens, len(c))
			}

			whole := slices.Concat(p, first.ids, c)
			fresh := run(GenerateOptions{SessionID: session().id, Prompt: prompt(whole)})
			band := 0.05
			if shipped {
				band = cardLogprobBand
			}
			worst, err := cont.alike(fresh, band, shipped)
			if err != nil || cont.fin.Position != fresh.fin.Position {
				t.Fatalf("continued: %v at %d; the whole history fresh: %v at %d: %v", cont.ids, cont.fin.Position,
					fresh.ids, fresh.fin.Position, err)
			}
			lost := slices.Concat(p, first.ids[:gen-1], c)
			l := run(GenerateOptions{SessionID: session().id, Prompt: prompt(lost)})
			if _, err := l.alike(cont, band, shipped); err == nil {
				t.Fatalf("a history without its last token continues to %v, alike: the gate cannot see the token lost", l.ids)
			}
			t.Logf("%s: %v then %v, the whole history fresh alike (log-probabilities %.2g apart)", arm, first.ids, cont.ids, worst)
		})
	}
}

// cardLogprobBand is how far a card's log-probabilities, as shipped, may part
// between a reply continued over a held history and the same history run
// fresh: its few-row and wide-prefill forms round their activations to int8
// apart. stories15M on a V100 reads 0.078 (0.037 over a float32 history; in
// the float forms 5.1e-05, and 2.3e-06 over a float32 history).
const cardLogprobBand = 0.2

type reply struct {
	ids []int32
	lps []float32
	top [][]TopToken
	fin *Finished
}

// alike holds r to ref, returning the worst log-probability gap: the same
// tokens, each step's log-probability within band. With ties, the replies may
// part at a step where ref's own pick and r's sit within band of each other
// in ref's alternatives; later steps condition on different tokens.
func (r reply) alike(ref reply, band float64, ties bool) (float64, error) {
	if len(r.ids) != len(ref.ids) {
		return 0, fmt.Errorf("%d tokens against %d", len(r.ids), len(ref.ids))
	}
	worst := 0.0
	for i := range r.ids {
		d := math.Abs(float64(r.lps[i] - ref.lps[i]))
		worst = max(worst, d)
		if d > band {
			return worst, fmt.Errorf("step %d: log-probability %.4f against %.4f", i, r.lps[i], ref.lps[i])
		}
		if r.ids[i] == ref.ids[i] {
			continue
		}
		if !ties {
			return worst, fmt.Errorf("step %d: token %d against %d", i, r.ids[i], ref.ids[i])
		}
		for _, a := range ref.top[i] {
			if a.ID == r.ids[i] && float64(ref.lps[i]-a.Logprob) <= band {
				return worst, nil
			}
		}
		return worst, fmt.Errorf("step %d: token %d against %d, not within %v of it (%v)", i, r.ids[i], ref.ids[i], band, ref.top[i])
	}
	return worst, nil
}
