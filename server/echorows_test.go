package server

import (
	"context"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
)

// A request that echoes its prompt with log-probabilities needs the logits of
// every prompt row. Its prompt runs as chunks that write every row's logits
// (engine.Run.RowLogits), beside the decoding rows of the step loop.

type echoRun struct {
	started *Started
	ids     []int32
	echo    string
	lps     []*TokenLogprob
	err     error
}

func echoOn(e *Engine, o GenerateOptions) echoRun {
	var r echoRun
	r.err = e.Generate(context.Background(), o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			r.started = ev.Started
		case EventToken:
			switch {
			case ev.Token.ID >= 0:
				r.ids = append(r.ids, ev.Token.ID)
			case ev.Token.Logprob != nil:
				r.lps = append(r.lps, ev.Token.Logprob)
			default:
				r.echo += ev.Token.Text
			}
		}
		return nil
	})
	return r
}

// TestEchoWithLogprobsIsARow: requests that echo their prompts with
// log-probabilities, their prompts longer than a chunk of rows, admitted
// together with rows that do not, each run as a row of the step loop and come
// out as the same request does on a model with no step loop: the echo, a
// log-probability for each prompt token (the first null) with its top
// alternatives, and the reply.
//
// Against a step loop that leaves such a request out of the batch, none of
// them is Batched.
func TestEchoWithLogprobsIsARow(t *testing.T) {
	alone, _ := echoAloneEngine(t, deviceModel)
	e, lm, c := hostBatchEngine(t, deviceModel, Config{JointSteps: JointAlways, NoMemCache: true})
	echoRowsAreRows(t, alone, e, lm, c, echoLogprobBand)
}

// TestEchoWithLogprobsIsARowOnACard is the same on a model whose every block
// and head are on a card, against the same request alone on the card: the
// prompt's rows' logits come back from the card a chunk at a time, and the
// log-probabilities stand within the device's band.
func TestEchoWithLogprobsIsARowOnACard(t *testing.T) {
	alone, _, _ := batchEngineNoLoop(t, deviceModel)
	e, lm, c := batchEngine(t, deviceModel, Config{JointSteps: JointAlways}, 5, nil)
	echoRowsAreRows(t, alone, e, lm, c, 1.0)
}

func echoRowsAreRows(t *testing.T, alone, e *Engine, lm *LoadedModel, c clients, band float64) {
	t.Helper()
	const filler = " the old man and the little dog went on and on, and then they sat down by the tree to rest and"
	prompts := []string{
		hostPrompts()[0] + strings.Repeat(filler, 4),
		hostPrompts()[1] + strings.Repeat(filler, 3),
		hostPrompts()[2] + filler,
	}
	mk := func(i int) GenerateOptions {
		return GenerateOptions{ModelID: "dev", Prompt: Prompt{Kind: PromptText, Text: prompts[i%len(prompts)]}, MaxTokens: 8,
			Sampling: &engine.Sampler{}, Echo: i < len(prompts), Logprobs: i < len(prompts), TopLogprobs: 2}
	}
	const rows = 5
	want := make([]echoRun, rows)
	for i := range rows {
		if want[i] = echoOn(alone, mk(i)); want[i].err != nil {
			t.Fatalf("request %d alone: %v", i, want[i].err)
		}
	}
	if n := len(want[0].lps); n <= promptRowsChunk+8 {
		t.Fatalf("the first prompt has %d log-probabilities, too short to cross the chunk of %d rows", n, promptRowsChunk)
	}

	var echoRows atomic.Int64
	lm.loop.onStarted = func(r *row) {
		if r.promptLP != nil {
			echoRows.Add(1)
		}
	}
	before := batchStats(t, c)
	release := holdGates(t, e, lm)
	got := make([]echoRun, rows)
	var wg sync.WaitGroup
	for i := range rows {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = echoOn(e, mk(i))
		}()
	}
	deadline := time.Now().Add(15 * time.Second)
	for waitingFor(lm.loop) != rows {
		if time.Now().After(deadline) {
			t.Fatalf("%d of %d requests are waiting for a row of the step loop: the other %d did not become rows",
				waitingFor(lm.loop), rows, rows-waitingFor(lm.loop))
		}
		time.Sleep(time.Millisecond)
	}
	release()
	wg.Wait()
	for i := range rows {
		g, w := got[i], want[i]
		if g.err != nil {
			t.Fatalf("request %d: %v", i, g.err)
		}
		if !g.started.Batched {
			t.Fatalf("request %d (echo with logprobs %v) did not run as a row of the step loop", i, i < len(prompts))
		}
		if g.echo != w.echo || (g.echo != "") != (i < len(prompts)) {
			t.Fatalf("request %d echoed %q, alone %q", i, g.echo, w.echo)
		}
		if len(g.lps) != len(w.lps) {
			t.Fatalf("request %d: %d prompt log-probabilities, alone %d", i, len(g.lps), len(w.lps))
		}
		for j := range g.lps {
			a, b := g.lps[j], w.lps[j]
			if a.Null != b.Null || a.Text != b.Text || len(a.Top) != len(b.Top) {
				t.Fatalf("request %d prompt token %d: %+v, alone %+v", i, j, a, b)
			}
			if d := math.Abs(float64(a.Logprob - b.Logprob)); d > band {
				t.Fatalf("request %d prompt token %d: log-probability %v, alone %v", i, j, a.Logprob, b.Logprob)
			}
		}
		if len(g.lps) > 0 && (!g.lps[0].Null || g.lps[1].Null) {
			t.Fatalf("request %d: the first prompt token is null and no other is", i)
		}
		if len(g.ids) == 0 {
			t.Fatalf("request %d: no tokens", i)
		}
		if band > 0.5 {
			// A card's reduction order differs from the same request alone by
			// up to the tie margin: the reply may part at a tie.
			if j := parted(t, lm, prompts[i%len(prompts)], g.ids, w.ids); j >= 0 {
				t.Fatalf("request %d parts from alone at token %d: %v, alone %v", i, j, g.ids, w.ids)
			}
		} else if !slices.Equal(g.ids, w.ids) {
			t.Fatalf("request %d: %v, alone %v", i, g.ids, w.ids)
		}
	}
	if n := echoRows.Load(); n != int64(len(prompts)) {
		t.Fatalf("%d rows read their prompts' logits, want %d", n, len(prompts))
	}
	if after := batchStats(t, c); after.GetJointRows() == before.GetJointRows() {
		t.Fatalf("no rows shared a host pass: %+v", after)
	}
}

// echoLogprobBand is how far a log-probability may stand from the same request's
// alone: a joint step folds a row's activations in another order than a row
// alone does.
const echoLogprobBand = 0.1

// echoAloneEngine loads name on the host with no step loop.
func echoAloneEngine(t *testing.T, name string) (*Engine, *LoadedModel) {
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
