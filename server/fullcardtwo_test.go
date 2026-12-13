package server

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestAConversationGrowsBesideAnotherModel: two models share one card's
// pool, the first model's blocks kept on the card (KeepOffCpu) and the
// second's left where they are (no orchestrator). Once its history has
// begun to go home, the pool is held at what its devices hold before each
// of the first model's turns, as a card filled by others is: its
// conversation grows by sending its oldest history home, one page a pass,
// and the second model is asked a short prompt between its turns. Every request is answered, and
// the history that went home streamed back. A call over a history at home
// once made its passes' descriptors at first use, which a pool full beside
// another model refused for 16 bytes, and every request after it the same.
func TestAConversationGrowsBesideAnotherModel(t *testing.T) {
	devs := testdevices.Take(t, 1, "cuda:0")
	for _, budget := range []string{"4000M"} {
		t.Run(budget, func(t *testing.T) {
			e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoOrchestrate: true}))
			t.Cleanup(e.Close)
			spec := devs[0] + "=" + budget
			for _, m := range []struct{ id, file string }{
				{"a", "Qwen3-4B-Q4_K_M.jlm"},
				{"b", "Llama-3.2-3B-Instruct-Q4_K_M.jlm"},
			} {
				if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, m.file), ModelID: m.id, DeviceIDs: []string{spec, nn.CPU}}); err != nil {
					t.Fatal(err)
				}
				if _, err := e.CreateSession(SessionOptions{ModelID: m.id, SessionID: m.id, MaxSeq: 8192, KeepOffCpu: m.id == "a"}); err != nil {
					t.Fatal(err)
				}
			}
			f := &orchFixture{e: e, c: serveEngine(t, e), ctx: context.Background(), t: t}
			ask := func(id, prompt string, n int, more bool) error {
				_, err := f.c.inference.Complete(f.ctx, req(&v1.GenerateRequest{SessionId: id, Prompt: text(prompt), MaxTokens: int32(n),
					ContinueSession: more}))
				return err
			}
			words := strings.Fields(strings.Repeat("the clerk counted barrels of salt on the upper floor while rain fell on the harbour ", 40))
			ga := e.mustModel(t, "a").gpu
			// One page a pass: every page sent home adds a pass.
			ga.SetKVStreamPages(1)
			for turn := range 12 {
				prompt := fmt.Sprintf(" Turn %d. ", turn) + strings.Join(words[turn*30:turn*30+150], " ")
				if ga.Stats().KVEvictions > 0 {
					for _, p := range e.pools.Pools() {
						p.SetLimit(p.Used())
					}
				}
				if err := ask("a", prompt, 48, turn > 0); err != nil {
					s := ga.Stats()
					t.Fatalf("turn %d: a refused: %v (%d page(s) sent home, %d streamed passes)", turn, err, s.KVEvictions, s.KVStreamPasses)
				}
				s := ga.Stats()
				t.Logf("turn %d: a has %d blocks on the card, %d MiB there, %d MiB of history; %d page(s) sent home, %d streamed passes",
					turn, f.dev("a"), s.BudgetUsed>>20, s.KVBytes>>20, s.KVEvictions, s.KVStreamPasses)
				if err := ask("b", " and then", 4, false); err != nil {
					t.Fatalf("turn %d: b refused: %v", turn, err)
				}
			}
			if s := ga.Stats(); s.KVEvictions == 0 || s.KVStreamPasses == 0 {
				t.Fatalf("%d page(s) sent home and %d streamed passes: the budget never bound and the gate proved nothing",
					s.KVEvictions, s.KVStreamPasses)
			}
		})
	}
}
