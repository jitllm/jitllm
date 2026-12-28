package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/grammar"
	"github.com/jitllm/jitllm/internal/schemacheck"
)

// A constrained generate -- a grammar, a forced tool call, a logit bias -- is
// a row of the step loop like any other: its logits come home with the step,
// its own mask and its own place in its grammar are taken on them, and it
// samples beside rows that carry no constraint. These gates hold it to what
// the same request produces alone on a model with no step loop.

// cReply is one generate's tokens, finish and the log-probability of each.
type cReply struct {
	started *Started
	ids     []int32
	text    string
	reason  FinishReason
	lps     []float32
	err     error
}

func cReplyOf(e *Engine, o GenerateOptions) cReply {
	var r cReply
	r.err = e.Generate(context.Background(), o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			r.started = ev.Started
		case EventToken:
			if ev.Token.ID < 0 {
				return nil
			}
			r.ids = append(r.ids, ev.Token.ID)
			r.text += ev.Token.Text
			if ev.Token.Logprob != nil {
				r.lps = append(r.lps, ev.Token.Logprob.Logprob)
			}
		case EventFinished:
			r.reason = ev.Finished.Reason
		}
		return nil
	})
	return r
}

// hostEngineAlone loads name on the host with no step loop: the path a
// constrained generate took before it could be a row.
func hostEngineAlone(t *testing.T, name string) (*Engine, *LoadedModel) {
	t.Helper()
	cfg := admitConfig(Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 512, MaxBatchRows: 1, NoMemCache: true})
	e := New(cfg)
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

// waitForRows waits for n requests to be queued for a row of lm's step loop,
// and names the ones that are not: a request that runs outside the loop never
// queues.
func waitForRows(t *testing.T, lm *LoadedModel, n int) {
	t.Helper()
	deadline := time.Now().Add(15 * time.Second)
	for waitingFor(lm.loop) != n {
		if time.Now().After(deadline) {
			t.Fatalf("%d of %d requests are waiting for a row of the step loop: the other %d did not become rows",
				waitingFor(lm.loop), n, n-waitingFor(lm.loop))
		}
		time.Sleep(time.Millisecond)
	}
}

// together sends every request to a held loop at once and returns the replies.
func together(t *testing.T, e *Engine, lm *LoadedModel, opts []GenerateOptions) []cReply {
	t.Helper()
	release := holdGates(t, e, lm)
	got := make([]cReply, len(opts))
	var wg sync.WaitGroup
	for i, o := range opts {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = cReplyOf(e, o)
		}()
	}
	waitForRows(t, lm, len(opts))
	release()
	wg.Wait()
	return got
}

// constrainedKind is one request of the gate's step: its constraint, and what
// the row is held to against the same request alone.
type constrainedKind struct {
	name string
	// constrained says the row holds a grammar or a bias.
	constrained bool
	// exact says the row is greedy, so its tokens are the ones it produces
	// alone. A sampled row's draw reads logits that a joint step folds in
	// another order than a row alone does (an unconstrained sampled row parts
	// from itself alone at its first near-tie), so it is held to its grammar
	// instead, and to its twin: the same request in the same step.
	exact bool
	// schema is the index of the schema the reply must validate against, -1
	// for none.
	schema int
	o      func(prompt, g0, g1 string, banned int32) GenerateOptions
}

func constrainedKinds() []constrainedKind {
	text := func(p string) Prompt { return Prompt{Kind: PromptText, Text: p} }
	return []constrainedKind{
		{"grammar sampled", true, false, 0, func(p, g0, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g0, Sampling: &engine.Sampler{Temp: 1, Seed: 1}}
		}},
		{"grammar sampled, again", true, false, 0, func(p, g0, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g0, Sampling: &engine.Sampler{Temp: 1, Seed: 1}}
		}},
		{"same grammar, another seed", true, false, 0, func(p, g0, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g0, Sampling: &engine.Sampler{Temp: 1, Seed: 2}}
		}},
		{"another grammar sampled", true, false, 1, func(p, _, g1 string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g1, Sampling: &engine.Sampler{Temp: 1, Seed: 3}}
		}},
		{"grammar greedy", true, true, 0, func(p, g0, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g0}
		}},
		{"another grammar greedy", true, true, 1, func(p, _, g1 string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g1}
		}},
		{"logit bias alone", true, true, -1, func(p, _, _ string, banned int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), LogitBias: []TokenBias{{ID: banned, Bias: -100}}}
		}},
		{"grammar and bias", true, false, 0, func(p, g0, _ string, banned int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g0, LogitBias: []TokenBias{{ID: banned, Bias: -100}},
				Sampling: &engine.Sampler{Temp: 1, Seed: 4}}
		}},
		{"grammar with logprobs", true, true, 0, func(p, g0, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g0, Logprobs: true, TopLogprobs: 2}
		}},
		{"grammar with post-sampling probabilities", true, true, 0, func(p, g0, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Grammar: g0, Logprobs: true, PostSampling: true}
		}},
		{"plain greedy", false, true, -1, func(p, _, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p)}
		}},
		{"plain sampled", false, false, -1, func(p, _, _ string, _ int32) GenerateOptions {
			return GenerateOptions{Prompt: text(p), Sampling: &engine.Sampler{Temp: 1, Seed: 6}}
		}},
	}
}

// logprobBand is how far a row's log-probability may stand from the same
// request's alone: a joint step folds a row's activations in another order
// than a row alone, which moves a logit by a few hundredths of a nat on the
// host.
const logprobBand = 0.1

// validAgainst demands text parse and validate against schemaText.
func validAgainst(t *testing.T, what, text, schemaText string) {
	t.Helper()
	var schema, doc any
	if err := json.Unmarshal([]byte(schemaText), &schema); err != nil {
		t.Fatal(err)
	}
	if err := schemacheck.Parse(text, &doc); err != nil {
		t.Fatalf("%s: %q does not parse: %v", what, text, err)
	}
	if err := schemacheck.Validate(schema, schema, doc); err != nil {
		t.Fatalf("%s: %s does not validate: %v", what, text, err)
	}
}

// TestConstrainedRowsShareTheStep: grammars, a logit bias and rows that carry
// neither, admitted together, run as rows of the same host passes. A greedy
// row comes out as the same request does alone on a model with no step loop:
// the same tokens, the same finish, the same log-probabilities. A sampled
// row's reply validates against its own schema -- two schemas side by side in
// the step -- and equals its twin's, the same request beside it; a bias
// keeps its banned token out of every row it is on. The bias row's banned
// token is the one the model writes first, so a row whose bias was not
// applied differs from alone at its first token.
//
// Against a step loop that leaves a constrained generate out of the batch, no
// such generate is Batched and no constrained row is counted; and with a
// grammar's mask left off a step of its row (maskSkip), a reply that no
// longer validates turns up among the seeds, which the gate must see.
func TestConstrainedRowsShareTheStep(t *testing.T) {
	for _, sm := range structuredModels() {
		t.Run(sm.id, func(t *testing.T) {
			g := make([]string, 2)
			for i := range g {
				src, err := grammar.FromJSONSchema([]byte(sm.schemas[i]))
				if err != nil {
					t.Fatal(err)
				}
				g[i] = src
			}
			alone, _ := hostEngineAlone(t, sm.file)
			plain := cReplyOf(alone, GenerateOptions{ModelID: "dev", Prompt: Prompt{Kind: PromptText, Text: sm.prompt},
				MaxTokens: int(sm.maxTok)})
			if plain.err != nil || len(plain.ids) == 0 {
				t.Fatalf("the unconstrained reply: %v, %d tokens", plain.err, len(plain.ids))
			}
			banned := plain.ids[0]

			kinds := constrainedKinds()
			opts := make([]GenerateOptions, len(kinds))
			want := make([]cReply, len(kinds))
			for i, k := range kinds {
				o := k.o(sm.prompt, g[0], g[1], banned)
				o.ModelID, o.MaxTokens = "dev", int(sm.maxTok)
				opts[i] = o
				if want[i] = cReplyOf(alone, o); want[i].err != nil {
					t.Fatalf("%s alone: %v", k.name, want[i].err)
				}
				if want[i].started.Batched {
					t.Fatalf("%s: the model with no step loop ran a batched row", k.name)
				}
			}
			if bias := want[6]; len(bias.ids) == 0 || bias.ids[0] == banned {
				t.Fatalf("the bias row's alone reply %v starts with the banned token %d: the gate cannot see the bias", bias.ids, banned)
			}

			e, lm, c := hostBatchEngine(t, sm.file, Config{JointSteps: JointAlways, NoMemCache: true})
			var constrained atomic.Int64
			lm.loop.onStarted = func(r *row) {
				if r.con != nil {
					constrained.Add(1)
				}
			}
			before, h0 := batchStats(t, c), lm.inst.RoutedStepRows()
			got := together(t, e, lm, opts)
			nCon := 0
			for _, k := range kinds {
				if k.constrained {
					nCon++
				}
			}
			for i, k := range kinds {
				r := got[i]
				if r.err != nil {
					t.Fatalf("%s: %v", k.name, r.err)
				}
				if !r.started.Batched {
					t.Fatalf("%s did not run as a row of the step loop", k.name)
				}
				if len(r.ids) < 4 {
					t.Fatalf("%s: %d tokens, too short to show anything", k.name, len(r.ids))
				}
				if k.constrained && k.schema >= 0 {
					if r.reason != FinishEOS {
						t.Fatalf("%s: finished %v, not on the grammar's end", k.name, r.reason)
					}
					validAgainst(t, k.name, r.text, sm.schemas[k.schema])
				}
				if slices.Contains(opts[i].LogitBias, TokenBias{ID: banned, Bias: -100}) && slices.Contains(r.ids, banned) {
					t.Fatalf("%s: the reply holds the banned token %d", k.name, banned)
				}
				if !k.exact {
					continue
				}
				if j := parted(t, lm, sm.prompt, r.ids, want[i].ids); j >= 0 {
					t.Fatalf("%s parts from the same request alone at token %d\nbatched %v (%v)\nalone   %v (%v)", k.name, j,
						r.ids, r.reason, want[i].ids, want[i].reason)
				}
				if !slices.Equal(r.ids, want[i].ids) {
					// A tie the joint step broke the other way: nothing past it is comparable.
					continue
				}
				if r.reason != want[i].reason {
					t.Fatalf("%s finished %v, alone %v", k.name, r.reason, want[i].reason)
				}
				if len(r.lps) != len(want[i].lps) {
					t.Fatalf("%s: %d log-probabilities, alone %d", k.name, len(r.lps), len(want[i].lps))
				}
				for j := range r.lps {
					if math.Abs(float64(r.lps[j]-want[i].lps[j])) > logprobBand {
						t.Fatalf("%s: token %d log-probability %v, alone %v", k.name, j, r.lps[j], want[i].lps[j])
					}
				}
			}
			if !slices.Equal(got[0].ids, got[1].ids) {
				t.Fatalf("two rows of one request in one step part\n%v\n%v", got[0].ids, got[1].ids)
			}
			if n := constrained.Load(); n != int64(nCon) {
				t.Fatalf("%d rows carried a constraint, want %d", n, nCon)
			}
			after := batchStats(t, c)
			rows := lm.inst.RoutedStepRows() - h0
			if rows == 0 || after.GetJointRows()-before.GetJointRows() != rows {
				t.Fatalf("no rows shared a host pass: the model ran %d routed step row(s), stats %+v", rows, after)
			}
			if after.GetMaxSessionsPerStep() < int32(len(kinds)) {
				t.Fatalf("at most %d sessions a step, want %d", after.GetMaxSessionsPerStep(), len(kinds))
			}
			t.Logf("%d constrained of %d rows, %d routed step rows, %d joint steps", nCon, len(kinds), rows,
				after.GetJointSteps()-before.GetJointSteps())

			// The violation: a grammar's mask off at a step of its row.
			seen := false
			for seed := range int64(structuredSeeds) {
				o := opts[0]
				o.Sampling = &engine.Sampler{Temp: 1, Seed: seed + 1}
				o.maskSkip = 3
				bad := together(t, e, lm, []GenerateOptions{o})[0]
				if bad.err != nil {
					t.Fatal(bad.err)
				}
				var doc, schema any
				if schemacheck.Parse(bad.text, &doc) != nil || json.Unmarshal([]byte(sm.schemas[0]), &schema) != nil ||
					schemacheck.Validate(schema, schema, doc) != nil {
					seen = true
					break
				}
			}
			if !seen {
				t.Fatal("every reply with a step unmasked still validated: the gate cannot see the mask")
			}
		})
	}
}

// TestAForcedToolCallIsARow: a chat whose tool_choice forces a call runs as a
// row beside rows that force a different tool and rows that force none, each
// holding to its own tool's grammar and coming out as it does alone: the same
// reply, or one that first parts from it at a tie within tieMargin. A joint
// step folds a row's activations in another order than a row alone, and one of
// these calls has its zone's first token 0.09 nats ahead of the next.
func TestAForcedToolCallIsARow(t *testing.T) {
	for _, file := range forcedToolModels() {
		t.Run(file, func(t *testing.T) {
			bodies := []string{
				`,"tool_choice":{"type":"function","function":{"name":"get_time"}}`,
				`,"tool_choice":{"type":"function","function":{"name":"get_stock_price"}}`,
				`,"tool_choice":"required"`,
				`,"tool_choice":"auto"`,
			}
			post := func(c clients, extra string) forcedReply {
				status, b := postRaw(t, c.url+"/v1/chat/completions", fmt.Sprintf(`{"model":"dev","messages":%s,"tools":%s,`+
					`"max_tokens":256,"temperature":0,"logprobs":true,"top_logprobs":4%s}`, forcedPrompt, forcedTools, extra))
				var out oaChatResponse
				if status != 200 || json.Unmarshal([]byte(b), &out) != nil || len(out.Choices) != 1 || out.Choices[0].Logprobs == nil {
					t.Errorf("%d %s", status, b)
					return forcedReply{}
				}
				m := out.Choices[0].Message
				r := forcedReply{finish: *out.Choices[0].FinishReason, tokens: out.Choices[0].Logprobs.Content}
				text := fmt.Sprintf("%q ", m.Content)
				for _, tc := range m.ToolCalls {
					r.names += tc.Function.Name + ";"
					text += tc.Function.Name + tc.Function.Arguments + ";"
				}
				r.text = text + " " + r.finish
				return r
			}
			ae, _ := hostEngineAlone(t, file)
			want := make([]forcedReply, len(bodies))
			ac := serveEngine(t, ae)
			for i, b := range bodies {
				want[i] = post(ac, b)
			}
			e, lm, c := hostBatchEngine(t, file, Config{JointSteps: JointAlways, NoMemCache: true})
			var forced atomic.Int64
			lm.loop.onStarted = func(r *row) {
				if r.con != nil {
					forced.Add(1)
				}
			}
			f0 := lm.grammars.toolForced.Load()
			release := holdGates(t, e, lm)
			got := make([]forcedReply, len(bodies))
			var wg sync.WaitGroup
			for i, b := range bodies {
				wg.Add(1)
				go func() {
					defer wg.Done()
					got[i] = post(c, b)
				}()
			}
			waitForRows(t, lm, len(bodies))
			release()
			wg.Wait()
			for i := range bodies {
				if err := got[i].alike(want[i]); err != nil {
					t.Fatalf("%s: %v\nbatched %s\nalone   %s", bodies[i], err, got[i].text, want[i].text)
				}
			}
			// The three forcing choices are rows with a grammar, the fourth
			// has none: a call that did not become a row is not counted.
			if n := forced.Load(); n != 3 {
				t.Fatalf("%d rows carried a forced call's grammar, want 3", n)
			}
			if n := lm.grammars.toolForced.Load() - f0; n != 3 {
				t.Fatalf("%d generates counted as forced, want 3", n)
			}
			if st := lm.loop.stats.maxSessions.Load(); st < int32(len(bodies)) {
				t.Fatalf("at most %d sessions a step, want %d", st, len(bodies))
			}
		})
	}
}

// TestConstrainedRowsShareTheStepOnACard is TestConstrainedRowsShareTheStep on a
// model whose every block and head are on a card: the constrained rows' logits
// come home with the joint step, their masks are taken there, and the plain
// rows beside them leave their tokens on the card (the loop's token steps).
// Greedy rows are held to the same request alone on the card within the
// device's tie margin, sampled rows to their schema.
func TestConstrainedRowsShareTheStepOnACard(t *testing.T) {
	sm := structuredModels()[0]
	if sm.file != deviceModel {
		t.Fatalf("the first structured model is %s, not the device model %s", sm.file, deviceModel)
	}
	g := make([]string, 2)
	for i := range g {
		src, err := grammar.FromJSONSchema([]byte(sm.schemas[i]))
		if err != nil {
			t.Fatal(err)
		}
		g[i] = src
	}
	alone, _, _ := batchEngineNoLoop(t, deviceModel)
	plain := cReplyOf(alone, GenerateOptions{ModelID: "dev", Prompt: Prompt{Kind: PromptText, Text: sm.prompt}, MaxTokens: int(sm.maxTok)})
	if plain.err != nil || len(plain.ids) == 0 {
		t.Fatalf("the unconstrained reply: %v, %d tokens", plain.err, len(plain.ids))
	}
	banned := plain.ids[0]
	kinds := constrainedKinds()
	opts := make([]GenerateOptions, len(kinds))
	want := make([]cReply, len(kinds))
	for i, k := range kinds {
		o := k.o(sm.prompt, g[0], g[1], banned)
		o.ModelID, o.MaxTokens = "dev", int(sm.maxTok)
		opts[i] = o
		if want[i] = cReplyOf(alone, o); want[i].err != nil {
			t.Fatalf("%s alone: %v", k.name, want[i].err)
		}
	}
	e, lm, c := batchEngine(t, deviceModel, Config{JointSteps: JointAlways}, len(kinds), nil)
	var constrained atomic.Int64
	lm.loop.onStarted = func(r *row) {
		if r.con != nil {
			constrained.Add(1)
		}
	}
	before := batchStats(t, c)
	steps0 := lm.loop.stats.tokenSteps.Load()
	got := together(t, e, lm, opts)
	nCon := 0
	for i, k := range kinds {
		r := got[i]
		if r.err != nil {
			t.Fatalf("%s: %v", k.name, r.err)
		}
		if !r.started.Batched {
			t.Fatalf("%s did not run as a row of the step loop", k.name)
		}
		if k.constrained {
			nCon++
		}
		if k.constrained && k.schema >= 0 {
			if r.reason != FinishEOS {
				t.Fatalf("%s: finished %v, not on the grammar's end", k.name, r.reason)
			}
			validAgainst(t, k.name, r.text, sm.schemas[k.schema])
		}
		if slices.Contains(opts[i].LogitBias, TokenBias{ID: banned, Bias: -100}) && slices.Contains(r.ids, banned) {
			t.Fatalf("%s: the reply holds the banned token %d", k.name, banned)
		}
		if k.exact {
			if j := parted(t, lm, sm.prompt, r.ids, want[i].ids); j >= 0 {
				t.Fatalf("%s parts from the same request alone at token %d\nbatched %v\nalone   %v", k.name, j, r.ids, want[i].ids)
			}
		}
	}
	if n := constrained.Load(); n != int64(nCon) {
		t.Fatalf("%d rows carried a constraint, want %d", n, nCon)
	}
	after := batchStats(t, c)
	if after.GetJointRows() == before.GetJointRows() || after.GetMaxSessionsPerStep() < int32(len(kinds)) {
		t.Fatalf("the rows did not share a card step: %+v", after)
	}
	if lm.loop.stats.tokenSteps.Load() == steps0 {
		t.Fatalf("no plain row left its token on the card: the constrained rows pulled the whole step's logits home")
	}
	t.Logf("%d constrained of %d rows; %d joint rows, %d tokens left on the card", nCon, len(kinds),
		after.GetJointRows()-before.GetJointRows(), lm.loop.stats.tokenSteps.Load()-steps0)
}

// forcedReply is a chat reply as TestAForcedToolCallIsARow holds it.
type forcedReply struct {
	text, names, finish string
	tokens              []oaLogprobContent
}

// alike holds r to the same request alone: the same reply, or the same calls
// finished the same way from tokens that first part at a tie, past which
// nothing is comparable.
func (r forcedReply) alike(alone forcedReply) error {
	if r.text == alone.text {
		return nil
	}
	if r.names != alone.names || r.finish != alone.finish {
		return fmt.Errorf("calls %q finished %s, alone %q finished %s", r.names, r.finish, alone.names, alone.finish)
	}
	for i := range min(len(r.tokens), len(alone.tokens)) {
		got, want := r.tokens[i].Token, alone.tokens[i]
		if got == want.Token {
			continue
		}
		for _, a := range want.TopLogprobs {
			if a.Token == got && want.Logprob-a.Logprob <= tieMargin {
				return nil
			}
		}
		return fmt.Errorf("token %d is %q, alone %q by more than a tie (%v)", i, got, want.Token, want.TopLogprobs)
	}
	return errors.New("the replies differ where their tokens do not")
}
