package server

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/engine"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// ran is one generate's Started event and the tokens it sent.
type ran struct {
	started *Started
	ids     []int32
	err     error
}

func generateOn(e *Engine, o GenerateOptions) ran {
	var r ran
	r.err = e.Generate(context.Background(), o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			r.started = ev.Started
		case EventToken:
			if ev.Token.ID >= 0 {
				r.ids = append(r.ids, ev.Token.ID)
			}
		}
		return nil
	})
	return r
}

// storeSession opens a session with a prompt store of its own, and a key
// no other session shares.
func storeSession(t *testing.T, e *Engine, name string) *Session {
	t.Helper()
	s, err := e.CreateSession(SessionOptions{ModelID: "dev", KVStore: engine.NewMemStore(), CacheKey: "store-" + name})
	if err != nil {
		t.Fatal(err)
	}
	if !s.cached {
		t.Fatalf("session %s has no prompt store", name)
	}
	return s
}

// TestASessionWithAStoreJoinsTheBatch: sessions that each carry a prompt
// store of their own, admitted together, restore what their stores hold and
// run the rest as rows of shared host passes, and each comes out as the same
// prompt does alone on a session with no store. The seeding generate of each
// is itself a row of the loop, and seals into its store as a row does.
//
// Against a step loop that leaves a session with a store out of the batch,
// no generate here is Batched and no row shares a pass.
func TestASessionWithAStoreJoinsTheBatch(t *testing.T) {
	const n, gen = 4, 12
	e, lm, c := hostBatchEngine(t, deviceModel, Config{JointSteps: JointAlways, NoMemCache: true})
	const filler = " the old man and the little dog went on and on, and then they sat down by the tree to rest and"
	prompts := make([]string, n)
	longer := make([]string, n)
	for i, p := range hostPrompts()[:n] {
		prompts[i] = p + filler
		longer[i] = prompts[i] + " saw a big red ball by the river and ran to it"
	}

	alone := make([]completion, n)
	for i := range n {
		if alone[i] = complete(c, &v1.GenerateRequest{ModelId: "dev", Prompt: text(longer[i]), MaxTokens: gen}); alone[i].err != nil {
			t.Fatalf("alone %d: %v", i, alone[i].err)
		}
	}

	sess := make([]*Session, n)
	seals0 := lm.loop.stats.seals.Load()
	for i := range n {
		sess[i] = storeSession(t, e, fmt.Sprint(i))
		r := generateOn(e, GenerateOptions{SessionID: sess[i].ID(), Prompt: Prompt{Kind: PromptText, Text: prompts[i]}, MaxTokens: 2})
		if r.err != nil {
			t.Fatalf("seed %d: %v", i, r.err)
		}
		if !r.started.Batched {
			t.Fatalf("the seeding generate of a session with a store did not run as a row of the step loop")
		}
	}
	if sealed := lm.loop.stats.seals.Load() - seals0; sealed != n {
		t.Fatalf("the loop sealed %d prompts into the sessions' stores, want %d", sealed, n)
	}

	before, h0 := batchStats(t, c), lm.inst.RoutedStepRows()
	release := holdGates(t, e, lm)
	got := make([]ran, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = generateOn(e, GenerateOptions{SessionID: sess[i].ID(),
				Prompt: Prompt{Kind: PromptText, Text: longer[i]}, MaxTokens: gen})
		}()
	}
	waitFor(t, "every request to wait for a row", func() bool { return waitingFor(lm.loop) == n })
	release()
	wg.Wait()

	exact := 0
	for i := range n {
		if got[i].err != nil {
			t.Fatalf("session %d: %v", i, got[i].err)
		}
		if !got[i].started.Batched {
			t.Fatalf("session %d, which has a prompt store, did not run as a row of the step loop", i)
		}
		if got[i].started.Restored == 0 {
			t.Fatalf("session %d restored nothing from its store: this gate cannot see the restore", i)
		}
		if j := parted(t, lm, longer[i], got[i].ids, alone[i].ids); j >= 0 {
			t.Fatalf("session %d parts from the same prompt alone at token %d\nbatched %v\nalone   %v",
				i, j, got[i].ids, alone[i].ids)
		}
		if slices.Equal(got[i].ids, alone[i].ids) {
			exact++
		}
		t.Logf("session %d: restored %d of the prompt, %d tokens", i, got[i].started.Restored, len(got[i].ids))
	}
	after := batchStats(t, c)
	rows := lm.inst.RoutedStepRows() - h0
	if rows == 0 || after.GetJointRows()-before.GetJointRows() != rows {
		t.Fatalf("no rows shared a host pass: the model ran %d routed step row(s), stats %+v", rows, after)
	}
	if after.GetMaxSessionsPerStep() < int32(n) {
		t.Fatalf("at most %d sessions a step, want %d", after.GetMaxSessionsPerStep(), n)
	}
	t.Logf("%d of %d sessions token-identical to alone; %d routed step rows, %d joint steps",
		exact, n, rows, after.GetJointSteps()-before.GetJointSteps())
}

// TestChoicesOfOneRequestAreRows: the choices of an n request after the first
// run on sessions that restore the first's prompt from a store; each is a row
// of the step loop, as the first is.
func TestChoicesOfOneRequestAreRows(t *testing.T) {
	e, _, _ := hostBatchEngine(t, deviceModel, Config{JointSteps: JointAlways, NoMemCache: true})
	started := 0
	err := e.Generate(context.Background(), GenerateOptions{ModelID: "dev",
		Prompt:    Prompt{Kind: PromptText, Text: hostPrompts()[0]},
		MaxTokens: 4, Seeds: []int64{1, 2, 3}, Sampling: &engine.Sampler{Temp: 0.8, TopK: 40, TopP: 0.95}},
		func(ev Event) error {
			if ev.Kind != EventStarted {
				return nil
			}
			started++
			if !ev.Started.Batched {
				t.Errorf("choice %d did not run as a row of the step loop", ev.Choice)
			}
			if ev.Choice > 0 && ev.Started.Restored == 0 {
				t.Errorf("choice %d restored nothing of the prompt the first sealed", ev.Choice)
			}
			return nil
		})
	if err != nil {
		t.Fatal(err)
	}
	if started != 3 {
		t.Fatalf("%d choices started, want 3", started)
	}
}
