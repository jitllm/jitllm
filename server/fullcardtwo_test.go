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
// pool under a budget that the first model's conversation fills, and the
// second is asked a short prompt between its turns. Every request is
// answered, and the first model's oldest history went home and streamed
// back. A call over a history at home once made its passes' descriptors at
// first use, which a pool full beside another model refused for 16 bytes,
// and every request after it the same.
func TestAConversationGrowsBesideAnotherModel(t *testing.T) {
	devs := testdevices.Take(t, 1, "cuda:0")
	for _, budget := range []string{"3500M", "4000M", "4500M"} {
		t.Run(budget, func(t *testing.T) {
			e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
			t.Cleanup(e.Close)
			spec := devs[0] + "=" + budget
			for _, m := range []struct{ id, file string }{
				{"a", "Qwen3-4B-Q4_K_M.jlm"},
				{"b", "Llama-3.2-3B-Instruct-Q4_K_M.jlm"},
			} {
				if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, m.file), ModelID: m.id, DeviceIDs: []string{spec, nn.CPU}}); err != nil {
					t.Fatal(err)
				}
				if _, err := e.CreateSession(SessionOptions{ModelID: m.id, SessionID: m.id, MaxSeq: 8192}); err != nil {
					t.Fatal(err)
				}
			}
			c, ctx := serveEngine(t, e), context.Background()
			ask := func(id, prompt string, n int) error {
				_, err := c.inference.Complete(ctx, req(&v1.GenerateRequest{SessionId: id, Prompt: text(prompt), MaxTokens: int32(n)}))
				return err
			}
			words := strings.Fields(strings.Repeat("the clerk counted barrels of salt on the upper floor while rain fell on the harbour ", 40))
			ga := e.mustModel(t, "a").gpu
			for turn := range 12 {
				prompt := fmt.Sprintf(" Turn %d. ", turn) + strings.Join(words[turn*30:turn*30+150], " ")
				if err := ask("a", prompt, 48); err != nil {
					s := ga.Stats()
					t.Fatalf("turn %d: a refused: %v (%d page(s) sent home, %d streamed passes)", turn, err, s.KVEvictions, s.KVStreamPasses)
				}
				if err := ask("b", " and then", 4); err != nil {
					t.Fatalf("turn %d: b refused: %v", turn, err)
				}
				s := ga.Stats()
				t.Logf("turn %d: a holds %d MiB, its history %d MiB, %d page(s) sent home, %d streamed passes", turn,
					s.BudgetUsed>>20, s.KVBytes>>20, s.KVEvictions, s.KVStreamPasses)
			}
			if s := ga.Stats(); s.KVEvictions == 0 || s.KVStreamPasses == 0 {
				t.Fatalf("%d page(s) sent home and %d streamed passes: the budget never bound and the gate proved nothing",
					s.KVEvictions, s.KVStreamPasses)
			}
		})
	}
}
