package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// reasoningModel is a reasoning model whose template reads a turn's
// reasoning back.
const reasoningModel = "qwen35/Qwen3.5-0.8B-Q4_K_M.jlm"

const weatherTools = `[{"type":"function","function":{"name":"get_weather","description":"The weather in a city.",` +
	`"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`

// TestAnAgentStepRestoresPastTheReply is an agent loop's step: a reply that
// thinks and calls a tool, then the conversation sent back with the reply's
// reasoning, content and calls and the tool's result. The history renders the
// tokens the reply was, and the prefix cache restores the whole previous
// prompt and the reply, to the chunk the history is named at.
//
// The restored step answers as the same history kept: a named session that
// ran the step and is continued with the tool turn, reading the reply's
// positions as the step's decode wrote them. Bit for bit on the host, in the
// card's float forms and with the matrix unit off. As shipped on a card,
// within the sampled band (maxSampledTV): the restored prompt's rows run in
// the form of the chunk the whole prompt gave them (the engine's
// Session.restoredTail), the continuation's in its own chunk's, and on the
// matrix unit the two forms round apart (an Apple M4: 0.041 of a logit at the
// first draw, a total variation of at most 0.023 over eight draws; nothing
// with the matrix unit off, at tails of 27 to 48 rows alike).
//
// The step computed whole, on an engine that holds nothing, is not this
// history: it computes the reply's positions as a prompt, where the restored
// and the kept history hold them as decode wrote them. Only the float forms
// are held to its answer; the others' distance from it is logged. The int8
// class rounds decode's forms and the prompt's apart, and on an Apple M4,
// with a reply position or more restored, that reads up to 0.17 of a logit
// at the first draw on the card and 0.45 on the host, about as much with one
// restored as with all 94, and 2e-3 in float forms; with only the prompt
// restored, nothing. Its total variation reaches 0.036 on the card, 0.041 on
// the host and 0.058 with the matrix unit off, where the restored step is
// the kept history's bit for bit. This history's greedy answers part there
// ("clear sky and" against "information about Paris today" on the card).
//
// VIOLATION SIGNATURE: a history that loses the reply's reasoning parts from
// the reply at its first token, and restores no further than the previous
// prompt. The second half of each arm sends that history. A restore point
// that holds another state than the kept history parts the restored step from
// it. With the lowest bit of every value of a summary read back for the store
// flipped (recpoint.go, sealRecLayer), the host reads 0.38 of a logit at the
// first draw and the store arm's fifth token differs. With the card's points
// copied from the pool's other half (recshare.go, snapRec), the float forms
// read 0.68 at the first draw and the shipped forms a total variation of 0.068
// at the second.
func TestAnAgentStepRestoresPastTheReply(t *testing.T) {
	src := testmodels.Path(reasoningModel)
	fresh.Must(t, src)
	if _, err := os.Stat(src); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	dir := t.TempDir()
	name := filepath.Base(src)
	if err := os.Symlink(src, filepath.Join(dir, name)); err != nil {
		t.Fatal(err)
	}
	name = strings.TrimSuffix(name, ".jlm")
	// card: as shipped. store: a server with a prompt store on disk, whose
	// sessions copy their pages to it rather than share them, its parts formed
	// with the matrix unit off (gpu.Config.NoMMA). float: the card's parts
	// formed with float activations (gpu.Config.ComposedFloat).
	for _, arm := range []string{"cpu", "card", "store", "float"} {
		t.Run(arm, func(t *testing.T) {
			a := agentArm{devs: []string{nn.CPU}, exact: arm != "card", tokens: arm == "float"}
			switch arm {
			case "store":
				var err error
				if a.disk, err = engine.NewFileStore(t.TempDir()); err != nil {
					t.Fatal(err)
				}
				a.tier = func(c *gpu.Config) { c.NoMMA = true }
			case "float":
				a.tier = func(c *gpu.Config) { c.ComposedFloat = true }
			}
			if arm != "cpu" {
				a.devs = []string{testdevices.Take(t, 1, "cuda:0")[0], nn.CPU}
			}
			agentStep(t, dir, name, a)
		})
	}
}

// agentArm is where an arm of the agent-step gate runs and what it holds.
type agentArm struct {
	devs []string
	disk engine.KVStore
	tier func(*gpu.Config)
	// exact holds the restored step to the kept history bit for bit, where
	// the tail's chunk form cannot move its rounding; otherwise within the
	// sampled band.
	exact bool
	// tokens holds the restored step's answer to the whole recompute's.
	tokens bool
}

func agentStep(t *testing.T, dir, name string, a agentArm) {
	devs := a.devs
	cfg := Config{ModelDir: dir, Version: "test", OnDemand: LoadOptions{DeviceIDs: devs, tierConfig: a.tier}}
	warm := cfg
	warm.PromptStore = a.disk
	e := New(admitConfig(warm))
	t.Cleanup(e.Close)
	srv := httptest.NewServer(e.Handler())
	t.Cleanup(srv.Close)

	tools, err := oaTools(json.RawMessage(weatherTools), nil)
	if err != nil {
		t.Fatal(err)
	}
	vars := model.TemplateVars{"enable_thinking": true}
	msgs := []model.ChatMessage{
		{Role: "system", Content: "You are a travel assistant. You look things up with your tools before you " +
			"answer, and you think briefly before you act. Answer in one short sentence."},
		{Role: "user", Content: "What is the weather in Paris today? Check it with the tool."},
	}

	// ---- the step: a reply with reasoning and a call, as an embedder reads it.
	first := func(e *Engine, sid string) agentReply {
		var o GenerateOptions
		if err := e.BindTarget(&o, sid, name); err != nil {
			t.Fatal(err)
		}
		o.Prompt = Prompt{Kind: PromptChat, Chat: &ChatInput{Messages: msgs, AddGenerationPrompt: true, Tools: tools,
			ToolChoice: model.ToolChoice{Mode: model.ToolChoiceRequired}, Vars: vars}}
		o.MaxTokens, o.Sampling, o.Reasoning = 800, &engine.Sampler{}, true
		tt := newToolText(tools)
		var a agentReply
		var think, content strings.Builder
		var reason FinishReason
		err := e.Generate(context.Background(), o, func(ev Event) error {
			switch ev.Kind {
			case EventStarted:
				tt.start(ev.Started)
			case EventToken:
				tt.push(ev.Token)
				think.WriteString(ev.Token.Think)
				content.WriteString(ev.Token.Text)
				if ev.Token.ID >= 0 {
					a.ids = append(a.ids, ev.Token.ID)
				}
			case EventFinished:
				reason, a.pos = ev.Finished.Reason, ev.Finished.Position
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		_, _, a.answer = tt.finish("")
		a.think, a.calls = think.String(), slices.Clone(tt.calls)
		if len(a.calls) == 0 || think.Len() == 0 {
			t.Fatalf("the reply (%v, %d tokens) has %d call(s) and %d bytes of reasoning; the gate needs both:\n%q",
				reason, len(a.ids), len(a.calls), think.Len(), content.String())
		}
		return a
	}
	step := first(e, "")
	reply, answer := step.ids, step.answer

	lm, err := e.resolveModel(name)
	if err != nil {
		t.Fatal(err)
	}
	render := func(ms []model.ChatMessage) []int32 {
		out, err := lm.m.ChatIDs(ms, model.ChatOptions{Tools: tools, Vars: vars, AddGenerationPrompt: true})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	prompt := render(msgs)
	held := append(slices.Clone(prompt), reply...)
	calls := slices.Clone(step.calls)
	for i := range calls {
		calls[i].ID = "call_0"
	}
	history := func(reasoning string) []model.ChatMessage {
		ms := slices.Clone(msgs)
		ms = append(ms, model.ChatMessage{Role: "assistant", Content: answer, Reasoning: reasoning, ToolCalls: calls})
		return append(ms, model.ChatMessage{Role: "tool", Content: `{"sky":"clear","celsius":18}`, ToolCallID: "call_0"})
	}
	next := render(history(step.think))
	if i := partsAt(next, held); i < len(held) {
		t.Fatalf("the history renders other tokens than the reply was, from %d of %d (the prompt is %d):\n rendered %q\n generated %q",
			i, len(held), len(prompt), lm.m.Vocab.Decode(next[i:min(i+24, len(next))]),
			lm.m.Vocab.Decode(held[i:min(i+24, len(held))]))
	}

	// ---- the next step, through the front end.
	const chunk = 16
	var restored, again, whole drawTrace
	lm.loop.sampleTap = restored.add
	r := postAgentStep(t, srv.URL, name, history(step.think), vars)
	lm.loop.sampleTap = nil
	t.Logf("%v: prompt %d, reply %d, next prompt %d: restored %d (%q at %d)", devs, len(prompt), len(reply), len(next),
		r.cached, r.stop, r.at)
	if r.prompt != len(next) {
		t.Errorf("the front end ran %d prompt tokens, the history renders %d", r.prompt, len(next))
	}
	if r.cached <= len(held)-chunk {
		t.Errorf("restored %d positions of the %d the previous prompt and reply hold (%q at %d)",
			r.cached, len(held), r.stop, r.at)
	}
	if r.stop == "released" {
		t.Errorf("restore_stop is released (at %d) with %d restored", r.at, r.cached)
	}

	// ---- the same history kept: a named session on an engine that holds
	// nothing runs the step as above and is continued with the tool turn, so
	// it reads the reply's positions as the step's decode wrote them.
	noCache := cfg
	noCache.NoMemCache = true
	kept := New(admitConfig(noCache))
	t.Cleanup(kept.Close)
	klm, err := kept.resolveModel(name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := kept.CreateSession(SessionOptions{ModelID: klm.id, SessionID: "kept"}); err != nil {
		t.Fatal(err)
	}
	if k := first(kept, "kept"); !slices.Equal(k.ids, reply) || k.pos != len(held) {
		t.Fatalf("the kept session replied %d tokens to position %d, parting from the step's %d at %d",
			len(k.ids), k.pos, len(reply), partsAt(k.ids, reply))
	}
	klm.loop.sampleTap = again.add
	k := generate(t, kept, GenerateOptions{SessionID: "kept", Continue: true, MaxTokens: 8, Sampling: &engine.Sampler{},
		Prompt: idsPrompt(next[len(held):])})
	klm.loop.sampleTap = nil
	if k.started != 0 {
		t.Fatalf("the kept session restored %d positions", k.started)
	}
	if a.exact {
		restored.same(t, &again)
	} else {
		again.trace().compare(t, restored.trace(), again.ids, restored.ids)
	}

	// ---- the next step computed whole, on an engine that holds nothing.
	cold := New(admitConfig(cfg))
	t.Cleanup(cold.Close)
	coldSrv := httptest.NewServer(cold.Handler())
	t.Cleanup(coldSrv.Close)
	clm, err := cold.resolveModel(name)
	if err != nil {
		t.Fatal(err)
	}
	clm.loop.sampleTap = whole.add
	c := postAgentStep(t, coldSrv.URL, name, history(step.think), vars)
	clm.loop.sampleTap = nil
	if c.cached != 0 {
		t.Errorf("the engine that holds nothing restored %d positions", c.cached)
	}
	restored.apart(t, &whole)
	switch {
	case c.reply != r.reply && a.tokens:
		t.Errorf("restored, the step answers\n %s\ncomputed whole,\n %s", r.reply, c.reply)
	case c.reply != r.reply:
		t.Logf("restored, the step answers\n %s\ncomputed whole,\n %s", r.reply, c.reply)
	}

	// ---- the violation: the same history without the reasoning.
	bare := render(history(""))
	at := partsAt(bare, next)
	r = postAgentStep(t, srv.URL, name, history(""), vars)
	t.Logf("without the reasoning: parts at %d, restored %d (%q at %d)", at, r.cached, r.stop, r.at)
	if at > len(prompt)+chunk || r.cached > len(prompt) {
		t.Errorf("without the reasoning the history parts at %d and restored %d; the previous prompt is %d",
			at, r.cached, len(prompt))
	}
	// A hybrid with no restore point near where it parts says "released".
	if r.stop == "" || r.at != at {
		t.Errorf("restore_stop %q at %d, want one at %d", r.stop, r.at, at)
	}
}

// agentReply is a step's reply as an embedder reads it, and the position its
// session ended at.
type agentReply struct {
	ids           []int32
	think, answer string
	calls         []model.ToolCall
	pos           int
}

// drawTrace is a row's draws: the logits each drew from and the token.
type drawTrace struct {
	lg  [][]float32
	ids []int32
}

func (d *drawTrace) add(_ float64, lg []float32, next int32) {
	d.lg = append(d.lg, slices.Clone(lg))
	d.ids = append(d.ids, next)
}

// trace is the draws as the distributions they drew from.
func (d *drawTrace) trace() *sampleTrace {
	var s sampleTrace
	for i, lg := range d.lg {
		s.add(0, lg, d.ids[i])
	}
	return &s
}

// same fails unless d drew what o drew, from the same logits bit for bit.
func (d *drawTrace) same(t *testing.T, o *drawTrace) {
	t.Helper()
	if len(d.lg) == 0 || len(d.lg) != len(o.lg) || !slices.Equal(d.ids, o.ids) {
		t.Errorf("restored, the step drew %v; the kept history %v", d.ids, o.ids)
		return
	}
	for k := range d.lg {
		if !slices.Equal(d.lg[k], o.lg[k]) {
			worst := float32(0)
			for j, v := range o.lg[k] {
				worst = max(worst, abs32(d.lg[k][j]-v))
			}
			t.Errorf("restored, the step's draw %d read logits up to %g from the kept history's", k, worst)
			return
		}
	}
}

// apart logs how far d's distributions are from o's at each draw, up to the
// first draw their tokens part at.
func (d *drawTrace) apart(t *testing.T, o *drawTrace) {
	t.Helper()
	dt, ot := d.trace(), o.trace()
	for k := range min(len(dt.probs), len(ot.probs)) {
		var tv float64
		for i, p := range ot.probs[k] {
			tv += math.Abs(p - dt.probs[k][i])
		}
		t.Logf("against the whole run, draw %d: total variation %.4f, tokens %d / %d", k, tv/2, d.ids[k], o.ids[k])
		if d.ids[k] != o.ids[k] {
			return
		}
	}
}

// partsAt is the first position a and b differ at.
func partsAt(a, b []int32) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

type agentUsage struct {
	prompt, cached, at int
	stop, reply        string
}

func postAgentStep(t *testing.T, url, name string, ms []model.ChatMessage, vars model.TemplateVars) agentUsage {
	t.Helper()
	var wire []oaMessage
	for _, m := range ms {
		content, err := json.Marshal(m.Content)
		if err != nil {
			t.Fatal(err)
		}
		w := oaMessage{Role: m.Role, Content: content, ToolCallID: m.ToolCallID, ReasoningContent: m.Reasoning}
		for _, c := range m.ToolCalls {
			w.ToolCalls = append(w.ToolCalls, oaToolCall{ID: c.ID, Type: "function",
				Function: oaToolCallFunction{Name: c.Name, Arguments: c.Arguments}})
		}
		wire = append(wire, w)
	}
	body, err := json.Marshal(map[string]any{"model": name, "messages": wire, "max_tokens": 8, "temperature": 0,
		"tools": json.RawMessage(weatherTools), "chat_template_kwargs": vars})
	if err != nil {
		t.Fatal(err)
	}
	res, err := http.Post(url+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(res.Body)
	if err != nil || res.StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s %v", res.StatusCode, raw, err)
	}
	var out oaChatResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	if out.Usage == nil || out.Jitllm == nil {
		t.Fatalf("no usage in %s", raw)
	}
	u := agentUsage{prompt: out.Usage.PromptTokens, at: out.Jitllm.RestorePartedAt, stop: out.Jitllm.RestoreStop}
	for _, c := range out.Choices {
		// The calls' ids are minted per reply.
		reply := *c.Message
		for i := range reply.ToolCalls {
			reply.ToolCalls[i].ID = ""
		}
		b, err := json.Marshal(reply)
		if err != nil {
			t.Fatal(err)
		}
		u.reply = string(b)
	}
	if d := out.Usage.PromptTokensDetails; d != nil {
		u.cached = d.CachedTokens
	}
	return u
}
