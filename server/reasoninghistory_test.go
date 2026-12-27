package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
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
// VIOLATION SIGNATURE: a history that loses the reply's reasoning parts from
// the reply at its first token, and restores no further than the previous
// prompt. The second half of each arm sends that history.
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
	// store: a server with a prompt store on disk, whose sessions copy their
	// pages to it rather than share them.
	for _, arm := range []string{"cpu", "card", "store"} {
		t.Run(arm, func(t *testing.T) {
			ids := []string{nn.CPU}
			var disk engine.KVStore
			if arm == "store" {
				var err error
				if disk, err = engine.NewFileStore(t.TempDir()); err != nil {
					t.Fatal(err)
				}
			}
			if arm != "cpu" {
				ids = []string{testdevices.Take(t, 1, "cuda:0")[0], nn.CPU}
			}
			agentStep(t, dir, name, ids, disk)
		})
	}
}

func agentStep(t *testing.T, dir, name string, devs []string, disk engine.KVStore) {
	cfg := Config{ModelDir: dir, Version: "test", OnDemand: LoadOptions{DeviceIDs: devs}}
	warm := cfg
	warm.PromptStore = disk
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
	var o GenerateOptions
	if err := e.BindTarget(&o, "", name); err != nil {
		t.Fatal(err)
	}
	o.Prompt = Prompt{Kind: PromptChat, Chat: &ChatInput{Messages: msgs, AddGenerationPrompt: true, Tools: tools,
		ToolChoice: model.ToolChoice{Mode: model.ToolChoiceRequired}, Vars: vars}}
	o.MaxTokens, o.Sampling, o.Reasoning = 800, &engine.Sampler{}, true
	tt := newToolText(tools)
	var reply []int32
	var think, content strings.Builder
	var reason FinishReason
	err = e.Generate(context.Background(), o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			tt.start(ev.Started)
		case EventToken:
			tt.push(ev.Token)
			think.WriteString(ev.Token.Think)
			content.WriteString(ev.Token.Text)
			if ev.Token.ID >= 0 {
				reply = append(reply, ev.Token.ID)
			}
		case EventFinished:
			reason = ev.Finished.Reason
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _, answer := tt.finish("")
	if len(tt.calls) == 0 || think.Len() == 0 {
		t.Fatalf("the reply (%v, %d tokens) has %d call(s) and %d bytes of reasoning; the gate needs both:\n%q",
			reason, len(reply), len(tt.calls), think.Len(), content.String())
	}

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
	calls := slices.Clone(tt.calls)
	for i := range calls {
		calls[i].ID = "call_0"
	}
	history := func(reasoning string) []model.ChatMessage {
		ms := slices.Clone(msgs)
		ms = append(ms, model.ChatMessage{Role: "assistant", Content: answer, Reasoning: reasoning, ToolCalls: calls})
		return append(ms, model.ChatMessage{Role: "tool", Content: `{"sky":"clear","celsius":18}`, ToolCallID: "call_0"})
	}
	next := render(history(think.String()))
	if i := partsAt(next, held); i < len(held) {
		t.Fatalf("the history renders other tokens than the reply was, from %d of %d (the prompt is %d):\n rendered %q\n generated %q",
			i, len(held), len(prompt), lm.m.Vocab.Decode(next[i:min(i+24, len(next))]),
			lm.m.Vocab.Decode(held[i:min(i+24, len(held))]))
	}

	// ---- the next step computed whole, on an engine that holds nothing.
	cold := New(admitConfig(cfg))
	t.Cleanup(cold.Close)
	coldSrv := httptest.NewServer(cold.Handler())
	t.Cleanup(coldSrv.Close)

	// ---- the next step, through the front end.
	const chunk = 16
	r := postAgentStep(t, srv.URL, name, history(think.String()), vars)
	t.Logf("%v: prompt %d, reply %d, next prompt %d: restored %d (%q at %d)", devs, len(prompt), len(reply), len(next),
		r.cached, r.stop, r.at)
	if r.prompt != len(next) {
		t.Errorf("the front end ran %d prompt tokens, the history renders %d", r.prompt, len(next))
	}
	if r.cached <= len(held)-chunk {
		t.Errorf("restored %d positions of the %d the previous prompt and reply hold (%q at %d)",
			r.cached, len(held), r.stop, r.at)
	}
	if c := postAgentStep(t, coldSrv.URL, name, history(think.String()), vars); c.cached != 0 || c.reply != r.reply {
		t.Errorf("restored, the step answers\n %s\ncomputed whole (%d restored),\n %s", r.reply, c.cached, c.reply)
	}
	if r.stop == "released" {
		t.Errorf("restore_stop is released (at %d) with %d restored", r.at, r.cached)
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
