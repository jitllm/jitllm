package server

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
)

// A choice of a named session's n-choice request rebuilds the session's
// history ahead of the request's own prompt (generateN); the counts it reports
// -- the prompt, what was restored, the echo -- start after that history. The
// choice is a row of the step loop all the same.

type choiceRun struct {
	started  *Started
	finished *Finished
	ids      []int32
	echo     string
}

// choicesOf runs o and returns what each choice sent.
func choicesOf(t *testing.T, e *Engine, o GenerateOptions) map[int]*choiceRun {
	t.Helper()
	got := map[int]*choiceRun{}
	err := e.Generate(context.Background(), o, func(ev Event) error {
		r := got[ev.Choice]
		if r == nil {
			r = &choiceRun{}
			got[ev.Choice] = r
		}
		switch ev.Kind {
		case EventStarted:
			r.started = ev.Started
		case EventToken:
			if ev.Token.ID >= 0 {
				r.ids = append(r.ids, ev.Token.ID)
			} else {
				r.echo += ev.Token.Text
			}
		case EventFinished:
			r.finished = ev.Finished
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// TestChoicesOfAContinuedSessionAreRows: n choices continuing a named session
// each run as a row of the step loop, and report what the same request
// reports on a model with no step loop: the request's own prompt as the
// prompt, the positions restored past the history, the echo of the request's
// text alone, and the same tokens.
//
// Against a step loop that leaves a choice that rebuilds a history out of the
// batch, choices 1 and 2 are not Batched and the loop admits one request.
func TestChoicesOfAContinuedSessionAreRows(t *testing.T) {
	sm := structuredModels()[0]
	e, lm, _ := hostBatchEngine(t, sm.file, Config{JointSteps: JointAlways, NoMemCache: true})
	alone, _ := fromAloneEngine(t, sm.file)
	open := func(e *Engine) string {
		s, err := e.CreateSession(SessionOptions{ModelID: "dev"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { e.CloseSession(s.id) })
		return s.id
	}
	text := func(s string) Prompt { return Prompt{Kind: PromptText, Text: s} }
	run := func(e *Engine) map[int]*choiceRun {
		sid := open(e)
		choicesOf(t, e, GenerateOptions{SessionID: sid, Prompt: text(sm.prompt), MaxTokens: 6})
		return choicesOf(t, e, GenerateOptions{SessionID: sid, Prompt: text(" and then the little dog"), Continue: true, MaxTokens: 6,
			Echo: true, Seeds: []int64{3, 4, 5}, Sampling: &engine.Sampler{Temp: 0}})
	}
	want := run(alone)
	adm0 := lm.loop.stats.admissions.Load()
	got := run(e)
	if len(got) != 3 || len(want) != 3 {
		t.Fatalf("%d choices batched, %d alone, want 3", len(got), len(want))
	}
	for i := range 3 {
		g, w := got[i], want[i]
		if !g.started.Batched {
			t.Fatalf("choice %d, which rebuilds the session's history, did not run as a row of the step loop", i)
		}
		if g.started.PromptTokens != w.started.PromptTokens || g.finished.PromptTokens != w.finished.PromptTokens {
			t.Fatalf("choice %d: prompt %d (finished %d), alone %d (%d)", i, g.started.PromptTokens, g.finished.PromptTokens,
				w.started.PromptTokens, w.finished.PromptTokens)
		}
		if g.started.Restored != w.started.Restored || g.finished.Restored != w.finished.Restored {
			t.Fatalf("choice %d: restored %d (finished %d), alone %d (%d)", i, g.started.Restored, g.finished.Restored,
				w.started.Restored, w.finished.Restored)
		}
		if g.echo != w.echo || g.echo == "" || strings.Contains(g.echo, sm.prompt) {
			t.Fatalf("choice %d echoed %q, alone %q: the echo is the request's text alone", i, g.echo, w.echo)
		}
		if !slices.Equal(g.ids, w.ids) || len(g.ids) == 0 {
			t.Fatalf("choice %d: %v, alone %v", i, g.ids, w.ids)
		}
	}
	if got[2].started.Restored == 0 || got[2].finished.Restored == 0 {
		t.Fatalf("choice 2 restored nothing of what choice 1 sealed: this gate cannot see the restored count")
	}
	if n := lm.loop.stats.admissions.Load() - adm0; n != 4 {
		t.Fatalf("the loop admitted %d rows for the seeding generate and the 3 choices", n)
	}
}

// fromAloneEngine loads name on the host with no step loop.
func fromAloneEngine(t *testing.T, name string) (*Engine, *LoadedModel) {
	t.Helper()
	e := New(admitConfig(Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 512, MaxBatchRows: 1, NoMemCache: true}))
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, name), ModelID: "dev", DeviceIDs: []string{CPUGateID}})
	if err != nil {
		t.Fatalf("loading %s on the host: %v", name, err)
	}
	if lm.loop != nil {
		t.Fatal("MaxBatchRows 1 still built a step loop")
	}
	return e, lm
}
