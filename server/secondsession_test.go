package server

import (
	"context"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine"
)

// TestASecondSessionOnACardTheLoadFilled is the report's load: Qwen3.5-4B
// onto "auto" with a card budget of the 2,144,993,280 bytes another
// program's 2 GiB left free on a 4 GiB card, LoadOptions.Sessions unset, so
// the load fills the card itself and puts the rest on the CPU. A first
// session answers and stays open, its state on the card; a second session's
// prompt and generate run after it, and again while the first is
// mid-generate. Each answers as it does alone, up to a near tie.
func TestASecondSessionOnACardTheLoadFilled(t *testing.T) {
	path := modelPath(t, "qwen35/Qwen3.5-4B-Q4_K_M.jlm")
	prompts := []string{"The capital of France is Paris. The capital of Italy is", "Once upon a time, in a small village by the sea,"}
	const n = 16
	load := func(t *testing.T) *Engine {
		t.Helper()
		e := New(admitConfig(Config{Version: "test"}))
		t.Cleanup(e.Close)
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: []string{"auto=2144993280"}})
		if err != nil {
			t.Fatal(err)
		}
		g := lm.gpuTier()
		if g == nil {
			t.Fatal("auto opened no card")
		}
		var placed int
		lm.inst.With(func(in *engine.Instance) { placed = in.GPULayers() })
		st := g.Stats()
		t.Logf("the load placed %d of %d blocks, %d bytes of the budget used", placed, lm.m.Cfg.NLayer, st.BudgetUsed)
		if placed == 0 || placed == lm.m.Cfg.NLayer {
			t.Fatalf("the load placed %d of %d blocks: not the report's card", placed, lm.m.Cfg.NLayer)
		}
		return e
	}
	gen := func(e *Engine, sid, prompt string, first func() error) ([]int32, error) {
		var got []int32
		err := e.Generate(context.Background(), GenerateOptions{
			SessionID: sid, Prompt: Prompt{Kind: PromptText, Text: prompt}, MaxTokens: n, IgnoreEOS: true,
		}, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				got = append(got, ev.Token.ID)
				if len(got) == 1 && first != nil {
					return first()
				}
			}
			return nil
		})
		return got, err
	}
	open := func(t *testing.T, e *Engine, sid string) {
		t.Helper()
		if _, err := e.CreateSession(SessionOptions{ModelID: "m", SessionID: sid}); err != nil {
			t.Fatal(err)
		}
	}
	alone := make([][]int32, len(prompts))
	for i, p := range prompts {
		e := load(t)
		open(t, e, "x")
		got, err := gen(e, "x", p, nil)
		if err != nil {
			t.Fatalf("prompt %d alone: %v", i, err)
		}
		alone[i] = got
	}
	same := func(t *testing.T, i int, got []int32) {
		t.Helper()
		// Held to the first eight: a token past them may be a near tie the
		// reduction order flips.
		if !slices.Equal(got[:8], alone[i][:8]) {
			t.Errorf("session %d answered %v, %v alone", i, got, alone[i])
		}
	}
	t.Run("after", func(t *testing.T) {
		e := load(t)
		open(t, e, "a")
		open(t, e, "b")
		a, err := gen(e, "a", prompts[0], nil)
		if err != nil {
			t.Fatalf("the first session: %v", err)
		}
		same(t, 0, a)
		b, err := gen(e, "b", prompts[1], nil)
		if err != nil {
			t.Fatalf("the second session, the first open beside it: %v", err)
		}
		same(t, 1, b)
		if _, err := gen(e, "a", prompts[0], nil); err != nil {
			t.Fatalf("the first session after the second: %v", err)
		}
	})
	t.Run("beside", func(t *testing.T) {
		e := load(t)
		open(t, e, "a")
		open(t, e, "b")
		var b []int32
		var berr error
		done := make(chan struct{})
		started := false
		a, err := gen(e, "a", prompts[0], func() error {
			started = true
			go func() {
				defer close(done)
				b, berr = gen(e, "b", prompts[1], nil)
			}()
			return nil
		})
		if !started {
			t.Fatalf("the first session gave no token: %v", err)
		}
		<-done
		if err != nil {
			t.Fatalf("the first session: %v", err)
		}
		if berr != nil {
			t.Fatalf("the second session, while the first generates: %v", berr)
		}
		same(t, 0, a)
		same(t, 1, b)
	})
}
