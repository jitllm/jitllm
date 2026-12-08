package server

import (
	"context"
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestModelsTakeTurnsOnTheCard: two models loaded on a card that holds one,
// the server sharing it a token at a time (Config.TurnLeases 1). The first
// model's generate decodes as a row of its step loop; the second's is asked
// once the first has a token, and its first token's deadline is already past
// (TurnTTFT a nanosecond), so the first is preempted between tokens, moved off
// the card with its history, and resumes when the second is done. Each reply
// is its model's alone on the card, token for token; the turns preempted a
// lease and passed the card both ways. The violation: whole-phase leases
// (TurnLeases -1) preempt nothing, and the replies are the same.
func TestModelsTakeTurnsOnTheCard(t *testing.T) {
	devs := testdevices.Take(t, 1, "cuda:0")
	files := []string{"Qwen3-0.6B-Q8_0.jlm", "Llama-3.2-1B-Instruct-Q4_K_M.jlm"}
	const n = 24
	gen := func(e *Engine, id string, started chan<- struct{}) []int32 {
		t.Helper()
		var out []int32
		err := e.Generate(context.Background(), GenerateOptions{SessionID: id, Prompt: Prompt{Kind: PromptText, Text: story}, MaxTokens: n},
			func(ev Event) error {
				if ev.Kind == EventToken {
					out = append(out, ev.Token.ID)
					if len(out) == 1 && started != nil {
						close(started)
					}
				}
				return nil
			})
		if err != nil {
			t.Error(err)
		}
		return out
	}
	// Each model alone on the card.
	alone := make([][]int32, len(files))
	{
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoOrchestrate: true}))
		for i, f := range files {
			id := string(rune('a' + i))
			if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, f), ModelID: id, DeviceIDs: []string{devs[0]}}); err != nil {
				t.Fatal(err)
			}
			if _, err := e.CreateSession(SessionOptions{ModelID: id, SessionID: id, MaxSeq: 160}); err != nil {
				t.Fatal(err)
			}
			alone[i] = gen(e, id, nil)
			if _, err := e.UnloadModel(id, true); err != nil {
				t.Fatal(err)
			}
		}
		e.Close()
	}
	shared := func(leases int) ([][]int32, engine.TurnStats) {
		t.Helper()
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, TurnLeases: leases,
			TurnTTFT: time.Nanosecond, TurnTBT: time.Hour}))
		defer e.Close()
		for i, f := range files {
			id := string(rune('a' + i))
			// 1200 MiB of the card: one model fits, not both. The CPU is
			// listed: it is where a turn moves the other model's blocks.
			if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, f), ModelID: id, DeviceIDs: []string{devs[0] + "=1200M", nn.CPU}}); err != nil {
				t.Fatal(err)
			}
			if _, err := e.CreateSession(SessionOptions{ModelID: id, SessionID: id, MaxSeq: 160}); err != nil {
				t.Fatal(err)
			}
		}
		got := make([][]int32, len(files))
		started := make(chan struct{})
		done := make(chan struct{})
		go func() {
			defer close(done)
			got[0] = gen(e, "a", started)
		}()
		select {
		case <-started:
		case <-done:
		}
		got[1] = gen(e, "b", nil)
		<-done
		st, ok := e.TurnStats(devs[0])
		if !ok {
			t.Fatalf("%s takes no turns: the load named one card and TurnLeases %d", devs[0], leases)
		}
		return got, st
	}
	got, st := shared(1)
	t.Logf("token leases: %+v", st)
	for i := range files {
		if !slices.Equal(got[i], alone[i]) {
			t.Errorf("%s replied %v taking turns, %v alone on the card", files[i], got[i], alone[i])
		}
	}
	if st.Preempts == 0 || st.Turns < 2 || st.Evicted == 0 {
		t.Errorf("the turns preempted %d lease(s), passed %d time(s) and moved %d instance(s) off the card: "+
			"no generate gave the card up between tokens", st.Preempts, st.Turns, st.Evicted)
	}
	if st.Declined > 0 || st.Stranded > 0 {
		t.Errorf("%d block(s) declined with the other model off the card, %d session(s) stranded", st.Declined, st.Stranded)
	}
	whole, ws := shared(-1)
	t.Logf("whole-phase leases: %+v", ws)
	if ws.Preempts != 0 {
		t.Errorf("whole-phase leases preempted %d lease(s)", ws.Preempts)
	}
	for i := range files {
		if !slices.Equal(whole[i], alone[i]) {
			t.Errorf("%s replied %v under whole-phase turns, %v alone on the card", files[i], whole[i], alone[i])
		}
	}
}
