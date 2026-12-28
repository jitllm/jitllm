package server

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// turnText is a long prompt of varied sentences, so its tokens do not repeat
// in a pattern a model locks onto.
func turnText(n int) string {
	var b strings.Builder
	for i := 0; b.Len() < n*6; i++ {
		fmt.Fprintf(&b, "Note %d: the courier left crate %d at dock %d before the %s shift, and the ledger read %d. ",
			i, i*7%113, i*3%17, []string{"morning", "late", "night", "early"}[i%4], i*i%997)
	}
	return b.String()
}

// turn is one generate of the gate: its tokens, each token's log-probability
// and the margin over the runner-up, how it ended, and how much of its prompt
// came from the store.
type turn struct {
	ids              []int32
	lp, margin       []float64
	reason           FinishReason
	restored, prompt int
}

// takeTurn generates o, cancelling it once it has produced cancelAt tokens
// when cancelAt is positive.
func takeTurn(t *testing.T, e *Engine, o GenerateOptions, cancelAt int) turn {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var r turn
	err := e.Generate(ctx, o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			r.restored, r.prompt = ev.Started.Restored, ev.Started.PromptTokens
		case EventToken:
			if ev.Token.ID < 0 {
				return nil
			}
			r.ids = append(r.ids, ev.Token.ID)
			if l := ev.Token.Logprob; l != nil {
				r.lp = append(r.lp, float64(l.Logprob))
				m := math.Inf(1)
				if len(l.Top) > 1 {
					m = float64(l.Top[0].Logprob - l.Top[1].Logprob)
				}
				r.margin = append(r.margin, m)
			}
			if cancelAt > 0 && len(r.ids) == cancelAt {
				cancel()
			}
		case EventFinished:
			r.reason = ev.Finished.Reason
		}
		return nil
	})
	if err != nil && ctx.Err() == nil {
		t.Fatalf("generate: %v", err)
	}
	if cancelAt > 0 && err == nil && r.reason != FinishCancelled {
		t.Fatalf("the turn cancelled at token %d ended %v", cancelAt, r.reason)
	}
	return r
}

// TestACancelledTurnsPrefixIsRestoredByTheNext is an embedder's conversation:
// a long turn, cancelled while it generates, then the conversation again with
// its last few dozen tokens changed. The second turn restores the first
// one's prompt up to where the two part, less at most one prefill chunk (a
// hybrid resumes only at a restore point, kept a page apart on the host and
// at a chunk's end on a card); as much as it does when the first turn was
// not cancelled, and with the same tokens; and it answers as the turn
// computed whole on an engine with no store: the same tokens on the host,
// and on a card the same tokens up to a near-tie, each token's
// log-probability within the card's band. A dense model and a hybrid, each
// on the CPU, wholly on a card, split between a card and the CPU, and on a
// card squeezed to about the model's weights, where blocks go to the card
// and back as the history grows and an offer of one may back out after its
// history went up.
//
// VIOLATION SIGNATURE: a card short of room that reclaims a named page the
// store let go when the card took it (homeReclaimed not called), or that
// cannot name a page room sent to host memory before its prompt named it
// (homeUnnamed), leaves that page in no store: the squeezed arm's second
// turn restores 0 of its prompt on both models. So does a block whose offer
// backs out, or that relocation takes home, released without its pages
// going home (ReleaseLayers in place of Instance.releaseHome), or a page
// the store holds left marked as the card's when the card gives it up
// (kvHome not clearing it).
func TestACancelledTurnsPrefixIsRestoredByTheNext(t *testing.T) {
	const (
		L, diverge = 1200, 40
		// chunk bounds what a hybrid on a card gives back past where the
		// prompts part: its restore points are kept at a chunk's end.
		chunk = 512
		// band is how far apart a token's log-probability may be on a card
		// between a prompt partly restored and the same prompt computed
		// whole: two forms of the remainder, summed in other orders (RULE
		// 11c).
		band = 1.0
	)
	for _, name := range []string{"Qwen3-0.6B-Q8_0.jlm", "qwen35/Qwen3.5-0.8B-Q4_K_M.jlm"} {
		for _, where := range []string{"cpu", "card", "split", "squeezed"} {
			t.Run(name+"/"+where, func(t *testing.T) {
				path := modelPath(t, name)
				c, err := jlm.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				nl := int(c.Config().NLayer)
				c.Close()
				load := LoadOptions{Path: path, ModelID: "m", DeviceIDs: []string{nn.CPU}}
				if where != "cpu" {
					load.DeviceIDs = []string{testdevices.Take(t, 1, "cuda:0")[0], nn.CPU}
					load.MaxDeviceBlocks = -1
					if where == "split" {
						load.MaxDeviceBlocks = nl / 2
					}
					if where == "squeezed" {
						// Room for about the model's weights on the card and
						// little more: blocks go to it and back as the history
						// grows, and offers of them back out.
						load.DeviceIDs[0] += "=600M"
					}
				}
				open := func(cfg Config) *Engine {
					cfg.DefaultMaxSeq, cfg.Version = L+256, "test"
					e := New(admitConfig(cfg))
					t.Cleanup(e.Close)
					if _, err := e.LoadModel(load); err != nil {
						t.Fatal(err)
					}
					return e
				}
				warm := open(Config{MemCacheBytes: 4 << 30})
				lm, err := warm.resolveModel("m")
				if err != nil {
					t.Fatal(err)
				}
				p1 := lm.m.Vocab.Encode(turnText(L), true)[:L]
				p2 := append(slices.Clone(p1[:L-diverge]),
					lm.m.Vocab.Encode(" Then the inspector asked which crate had gone missing.", false)...)
				second := func(sid string) GenerateOptions {
					return GenerateOptions{SessionID: sid, Prompt: idsPrompt(p2), MaxTokens: 8,
						Sampling: &engine.Sampler{}, Logprobs: true, TopLogprobs: 2}
				}
				conversation := func(e *Engine, cancelAt int) turn {
					s, err := e.CreateSession(SessionOptions{ModelID: "m", MaxSeq: L + 256})
					if err != nil {
						t.Fatal(err)
					}
					first := takeTurn(t, e, GenerateOptions{SessionID: s.id, Prompt: idsPrompt(p1), MaxTokens: 16,
						Sampling: &engine.Sampler{}}, cancelAt)
					if first.restored != 0 {
						t.Fatalf("the first turn restored %d positions from an empty store", first.restored)
					}
					placed := s.in().GPULayers()
					switch {
					case where == "squeezed" && placed == nl:
						t.Fatalf("PRECONDITION: the squeezed card holds all %d blocks", nl)
					case where == "cpu" && placed != 0, where == "card" && placed != nl:
						t.Fatalf("PRECONDITION: %d of %d blocks on the card, the arm wants %s", placed, nl, where)
					case where == "split" && (placed == 0 || placed == nl):
						t.Fatalf("PRECONDITION: %d of %d blocks on the card: the arm wants them split", placed, nl)
					}
					got := takeTurn(t, e, second(s.id), 0)
					if err := e.CloseSession(s.id); err != nil {
						t.Fatal(err)
					}
					return got
				}
				cancelled := conversation(warm, 3)
				whole := conversation(open(Config{MemCacheBytes: 4 << 30}), 0)
				cold := open(Config{NoMemCache: true})
				s, err := cold.CreateSession(SessionOptions{ModelID: "m", MaxSeq: L + 256})
				if err != nil {
					t.Fatal(err)
				}
				want := takeTurn(t, cold, second(s.id), 0)
				t.Logf("%s on %s: the second turn restored %d of %d after a cancelled turn, %d after a whole one, %d with no store; tokens %v, computed whole %v",
					name, where, cancelled.restored, cancelled.prompt, whole.restored, want.restored, cancelled.ids, want.ids)

				if lo := L - diverge - chunk; cancelled.restored < lo || cancelled.restored > L-diverge {
					t.Fatalf("the second turn restored %d of its prompt's %d positions, which part from the "+
						"cancelled turn's at %d: want at least %d", cancelled.restored, cancelled.prompt, L-diverge, lo)
				}
				// On a squeezed card how much is restored follows where the
				// blocks were when each page was named: the bounds above and
				// the band below hold it there.
				if where != "squeezed" && (cancelled.restored != whole.restored || !slices.Equal(cancelled.ids, whole.ids)) {
					t.Fatalf("after a cancelled turn the second restored %d and answered %v; after a whole one %d and %v",
						cancelled.restored, cancelled.ids, whole.restored, whole.ids)
				}
				if want.restored != 0 || len(cancelled.lp) != len(cancelled.ids) || len(want.lp) != len(want.ids) {
					t.Fatalf("the cold engine restored %d; log-probabilities for %d of %d and %d of %d tokens",
						want.restored, len(cancelled.lp), len(cancelled.ids), len(want.lp), len(want.ids))
				}
				if where == "cpu" {
					if !slices.Equal(cancelled.ids, want.ids) {
						t.Fatalf("restored the second turn answered %v, computed whole %v", cancelled.ids, want.ids)
					}
					return
				}
				for i := range min(len(cancelled.ids), len(want.ids)) {
					if d := math.Abs(cancelled.lp[i] - want.lp[i]); cancelled.ids[i] == want.ids[i] && d > band {
						t.Fatalf("token %d: log-probability %.3f restored, %.3f computed whole: %.3f apart, the band is %.1f",
							i, cancelled.lp[i], want.lp[i], d, band)
					}
					if cancelled.ids[i] != want.ids[i] {
						if m := min(cancelled.margin[i], want.margin[i]); m > band {
							t.Fatalf("token %d: restored %d, computed whole %d, with a margin of %.3f over the runner-up",
								i, cancelled.ids[i], want.ids[i], m)
						}
						break
					}
				}
			})
		}
	}
}
