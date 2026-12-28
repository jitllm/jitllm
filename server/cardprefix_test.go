package server

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
	"github.com/jitllm/jitllm/model"
)

// embedderFolder is a models folder holding a chat model, a decision model
// and an embedding model, each a link to the test models' container.
func embedderFolder(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	for _, rel := range []string{
		"Qwen3-0.6B-Q8_0.jlm",
		filepath.Join("openjev", "tinyopenjev-for-testing-Q8_0.jlm"),
		filepath.Join("embed", "qwen3-embedding-0.6b.jlm"),
	} {
		p := testmodels.Path(rel)
		fresh.Must(t, p)
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
		}
		if err := os.Symlink(p, filepath.Join(dir, filepath.Base(p))); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// TestACardReusesAConversationsPrefixBesideOtherModels is an in-process
// embedder's day: a chat model's first turn, a decision model's question and
// an embedding on the same capped card, each model loaded on demand, then the
// chat's second turn -- once with no session, once in a session held across
// the turns -- and the second turn again; and the same with the chat model
// sent home between the turns as the orchestrator demotes it (detach, demote)
// and brought back to the card by its next generate (promote). Every second
// turn restores from the first what the same turns restore on the CPU alone
// (Finished.Restored), the repeat restores at least as much, and the second
// turn after a demotion answers with the same tokens as without one.
//
// VIOLATION SIGNATURE: a demotion or promotion that drops the card's named
// prefix pages instead of moving them, or a session re-placed that no longer
// finds the cache, restores 0 on the card while the CPU restores its prefix.
func TestACardReusesAConversationsPrefixBesideOtherModels(t *testing.T) {
	dir := embedderFolder(t)
	devs := testdevices.Take(t, 1, "cuda:0")
	body, err := os.ReadFile(filepath.Join("..", "engine", "testdata", "decision", "support.json"))
	if err != nil {
		t.Fatal(err)
	}
	_, state, qs, err := engine.ParseDecisionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	user1 := []model.ChatMessage{
		{Role: "system", Content: "You are a terse assistant. Answer in one short sentence."},
		{Role: "user", Content: "Name one planet of the solar system."},
	}
	type turns struct {
		first, second, again int
		ids                  []int32
	}
	run := func(t *testing.T, ids []string, held, moved bool) turns {
		e := New(admitConfig(Config{ModelDir: dir, Version: "test",
			OnDemand: LoadOptions{DeviceIDs: ids}}))
		t.Cleanup(e.Close)
		ctx := context.Background()
		var sid string
		if held {
			lm, err := e.resolveModel("Qwen3-0.6B-Q8_0")
			if err != nil {
				t.Fatal(err)
			}
			s, err := e.CreateSession(SessionOptions{ModelID: lm.id, MaxSeq: 512})
			if err != nil {
				t.Fatal(err)
			}
			sid = s.id
		}
		chat := func(msgs []model.ChatMessage) (answer, string) {
			t.Helper()
			var o GenerateOptions
			if err := e.BindTarget(&o, sid, "Qwen3-0.6B-Q8_0"); err != nil {
				t.Fatal(err)
			}
			o.Prompt = Prompt{Kind: PromptChat, Chat: &ChatInput{Messages: msgs, AddGenerationPrompt: true}}
			o.MaxTokens = 12
			o.Sampling = &engine.Sampler{}
			a := generate(t, e, o)
			lm, err := e.resolveModel("Qwen3-0.6B-Q8_0")
			if err != nil {
				t.Fatal(err)
			}
			return a, lm.m.Vocab.Decode(a.ids)
		}
		a1, reply := chat(user1)
		if len(ids) > 1 {
			lm, err := e.resolveModel("Qwen3-0.6B-Q8_0")
			if err != nil {
				t.Fatal(err)
			}
			if instBlocks(lm) == 0 {
				t.Fatalf("turn 1 ran with no block of the chat model on the card: the gate has no prefix there")
			}
		}
		if _, err := e.Decide(ctx, DecideOptions{Model: "tinyopenjev-for-testing-Q8_0", State: state, Questions: qs}); err != nil {
			t.Fatal(err)
		}
		if _, err := e.Embed(ctx, EmbedOptions{Model: "qwen3-embedding-0.6b",
			Inputs: []Prompt{{Kind: PromptText, Text: "a planet of the solar system"}}}); err != nil {
			t.Fatal(err)
		}
		if moved {
			lm, err := e.resolveModel("Qwen3-0.6B-Q8_0")
			if err != nil {
				t.Fatal(err)
			}
			moves := len(e.OrchMoves())
			// Room for the model itself: every card it holds is excluded as
			// a destination (demoteDests), so it goes home. The orchestrator
			// may have sent it home already, for another model's history.
			if s, err := e.Session(sid); held && err == nil {
				e.demote(s, lm, "test")
			} else {
				e.demoteIdle(lm, lm, "test")
			}
			if len(e.OrchMoves()) == moves && instBlocks(lm) > 0 {
				t.Fatalf("the chat model's demotion moved nothing")
			}
		}
		msgs2 := append(append([]model.ChatMessage(nil), user1...),
			model.ChatMessage{Role: "assistant", Content: reply},
			model.ChatMessage{Role: "user", Content: "And one moon of it?"})
		a2, _ := chat(msgs2)
		a3, _ := chat(msgs2)
		pro, dem, up, home := e.OrchCounts()
		t.Logf("%v held=%v moved=%v: turn 1 restored %d of %d, turn 2 %d of %d, again %d of %d; orchestrator %d promotions, %d demotions, %d up, %d home",
			ids, held, moved, a1.finished, a1.promptTokens, a2.finished, a2.promptTokens, a3.finished, a3.promptTokens, pro, dem, up, home)
		unloadDemoted(t, e, sid, moved)
		return turns{a1.finished, a2.finished, a3.finished, a2.ids}
	}
	for _, held := range []bool{false, true} {
		name := "fresh"
		if held {
			name = "held"
		}
		t.Run(name, func(t *testing.T) {
			host := run(t, []string{device.CPU}, held, false)
			if host.second == 0 {
				t.Fatalf("the CPU restored nothing of turn 1 at turn 2: the gate has nothing to compare")
			}
			var stayed []int32
			for _, moved := range []bool{false, true} {
				card := run(t, []string{devs[0] + "=1200M", device.CPU}, held, moved)
				if !moved {
					stayed = card.ids
				} else if !slices.Equal(card.ids, stayed) {
					t.Errorf("turn 2 after the demotion answered %v, %v without it", card.ids, stayed)
				}
				// Held to the CPU's answer and not only to the other card
				// arm's: both may restore the same way, a demotion having
				// come before either.
				if !slices.Equal(card.ids, host.ids) {
					t.Errorf("moved=%v: turn 2 on the card answered %v, the CPU %v", moved, card.ids, host.ids)
				}
				if card.second < host.second {
					t.Errorf("moved=%v: turn 2 on the card restored %d positions, the CPU %d", moved, card.second, host.second)
				}
				if card.again < card.second {
					t.Errorf("moved=%v: turn 2 again on the card restored %d positions, %d the first time", moved, card.again, card.second)
				}
			}
		})
	}
}

// unloadDemoted demotes the chat model again when moved -- a model sent home
// for another and never promoted after -- and unloads it, its session
// closed first. Its card must hold nothing of it afterwards, by the backend's
// count, and the pages the card still named for its prefix must have gone
// home first: a demoted instance's close gives back what the named pages kept on
// the card though it no longer holds it (gpu.GPU.ForgetModel).
func unloadDemoted(t *testing.T, e *Engine, sid string, moved bool) {
	t.Helper()
	lm, err := e.resolveModel("Qwen3-0.6B-Q8_0")
	if err != nil {
		t.Fatal(err)
	}
	g := lm.gpuTier()
	if g == nil {
		return
	}
	if moved {
		moves := len(e.OrchMoves())
		if s, err := e.Session(sid); err == nil {
			e.demote(s, lm, "test")
		} else {
			e.demoteIdle(lm, lm, "test")
		}
		mv := e.OrchMoves()
		if len(mv) == moves && instBlocks(lm) > 0 {
			t.Fatalf("the chat model's second demotion moved nothing")
		}
		if err := mv[len(mv)-1].Err; err != nil {
			t.Errorf("the chat model's second demotion: %v", err)
		}
	}
	held := g.Stats()
	if sid != "" {
		if err := e.CloseSession(sid); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := e.UnloadModel(lm.id, true); err != nil {
		t.Fatal(err)
	}
	st := g.Stats()
	if st.Allocated != 0 || held.Allocated != 0 && st.KVPagesHomed == held.KVPagesHomed {
		t.Errorf("moved=%v: unloading the chat model left %d bytes on its card by the backend's count (%d before) "+
			"and homed %d of the pages the card named", moved, st.Allocated, held.Allocated, st.KVPagesHomed-held.KVPagesHomed)
	}
	t.Logf("moved=%v: unloaded, %d bytes left on the card of %d, %d named pages homed",
		moved, st.Allocated, held.Allocated, st.KVPagesHomed-held.KVPagesHomed)
}
