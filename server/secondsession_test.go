package server

import (
	"context"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestASecondSessionRunsOnAFullCard: a hybrid loaded onto a card and the CPU,
// LoadOptions.Sessions unset, answers a first session; the card is then
// squeezed to what it holds, as memory another program takes after the load,
// and a second session's turn runs, its answer the one it gives on a card
// with room, up to a near tie. The first session answers again after it.
// The card is squeezed by its budget, or by its pool's limit, as
// gpu.WithKeepFree lowers it when another program takes memory.
func TestASecondSessionRunsOnAFullCard(t *testing.T) {
	for _, arm := range []string{"/budget", "/pool"} {
		for _, dev := range testdevices.Specs("cuda:0", "vulkan:0") {
			t.Run(dev+arm, func(t *testing.T) {
				path := modelPath(t, "qwen35/Qwen3.5-0.8B-Q4_K_M.jlm")
				prompts := []string{"The capital of France is Paris. The capital of Italy is", "Once upon a time, in a small village by the sea,"}
				const n = 12
				answer := func(squeeze bool) [][]int32 {
					t.Helper()
					e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
					defer e.Close()
					lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: []string{dev, "cpu"}})
					if err != nil {
						t.Fatal(err)
					}
					g := lm.gpuTier()
					if g == nil {
						t.Fatalf("%s opened no card", dev)
					}
					gen := func(sid, prompt string) []int32 {
						t.Helper()
						var got []int32
						if err := e.Generate(context.Background(), GenerateOptions{
							SessionID: sid, Prompt: Prompt{Kind: PromptText, Text: prompt}, MaxTokens: n, IgnoreEOS: true,
						}, func(ev Event) error {
							if ev.Kind == EventToken && ev.Token.ID >= 0 {
								got = append(got, ev.Token.ID)
							}
							return nil
						}); err != nil {
							t.Fatalf("session %s: %v (%s)", sid, err, g.Err())
						}
						return got
					}
					for _, sid := range []string{"a", "b"} {
						if _, err := e.CreateSession(SessionOptions{ModelID: "m", SessionID: sid, MaxSeq: 256}); err != nil {
							t.Fatal(err)
						}
					}
					out := [][]int32{gen("a", prompts[0])}
					if squeeze {
						st := g.Stats()
						if _, err := g.SetBudget(st.BudgetUsed - st.OptionalBytes + st.Slack - 1); err != nil {
							t.Fatal(err)
						}
						shrunk := g.Stats()
						if _, err := g.SetBudget(shrunk.BudgetUsed - shrunk.OptionalBytes + shrunk.Slack); err != nil {
							t.Fatal(err)
						}
						if arm == "/pool" {
							if _, err := g.SetBudget(st.BudgetUsed + 1<<30); err != nil {
								t.Fatal(err)
							}
							for _, p := range g.Pools() {
								p.SetLimit(p.Used())
							}
						}
					}
					before := g.Stats()
					out = append(out, gen("b", prompts[1]))
					after := g.Stats()
					t.Logf("squeezed %t: %d seat(s) declined, %d page-out(s)", squeeze, after.SessionDeclines-before.SessionDeclines, after.PageOuts-before.PageOuts)
					if squeeze && after.SessionDeclines == before.SessionDeclines {
						t.Fatal("the card seated the second session on a budget holding only the first's: the squeeze left it room")
					}
					gen("a", prompts[0])
					return out
				}
				want := answer(false)
				got := answer(true)
				for i := range want {
					// Twelve tokens, held to the first eight: the twelfth of the
					// second prompt is a near tie the reduction order flips.
					if !slices.Equal(got[i][:8], want[i][:8]) {
						t.Errorf("session %d answered %v on the full card, %v on a card with room", i, got[i], want[i])
					}
				}
			})
		}
	}
}
