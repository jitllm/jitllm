package server

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"connectrpc.com/connect"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// thinkingTemplate opens a reasoning block at the generation prompt unless a
// variable turns it off -- enable_thinking false or reasoning_effort low, as
// a reasoning model's template does -- and writes probe where it is given.
const thinkingTemplate = `{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}
{% endfor %}{% if add_generation_prompt %}<|assistant|>{% if probe is defined %}[{{ probe }}]{% endif %}` +
	`{% if enable_thinking is defined and not enable_thinking or reasoning_effort == 'low' %}<think></think>` +
	`{% else %}<think>{% endif %}{% endif %}`

// thinkingEngine serves stories260K carrying thinkingTemplate.
func thinkingEngine(t *testing.T) clients {
	t.Helper()
	src := testmodels.Path("stories260K.gguf")
	if _, err := os.Stat(src); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	dir := t.TempDir()
	tpl := filepath.Join(dir, "thinking.jinja")
	if err := os.WriteFile(tpl, []byte(thinkingTemplate), 0o644); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "thinking.jlm")
	if _, err := convert.FromGGUF(src, dst, jlm.Fingerprint{Host: "test"}, convert.WithChatTemplate(tpl)); err != nil {
		t.Fatal(err)
	}
	e := New(admitConfig(Config{ModelDir: dir, Probe: oneCardProbe, Version: "test", NoOnDemand: true}))
	t.Cleanup(e.Close)
	if _, err := e.LoadModel(LoadOptions{Path: dst, ModelID: "m", DeviceIDs: []string{"cpu"}}); err != nil {
		t.Fatal(err)
	}
	return serveEngine(t, e)
}

// TestTemplateVariablesReachTheTemplate: chat_template_kwargs and
// reasoning_effort are the template's variables on /apply-template, and a
// name the render binds itself, or a variable given two ways that disagree,
// is refused.
func TestTemplateVariablesReachTheTemplate(t *testing.T) {
	c := thinkingEngine(t)
	user := `"messages":[{"role":"user","content":"hi"}]`
	for _, r := range []struct {
		name, body, want string
	}{
		{"none", `{` + user + `}`, "<|assistant|><think>"},
		{"chat_template_kwargs", `{` + user + `,"chat_template_kwargs":{"probe":"zz"}}`, "<|assistant|>[zz]<think>"},
		{"a whole number", `{` + user + `,"chat_template_kwargs":{"probe":3}}`, "<|assistant|>[3]<think>"},
		{"enable_thinking", `{` + user + `,"chat_template_kwargs":{"enable_thinking":false}}`, "<|assistant|><think></think>"},
		{"reasoning_effort", `{` + user + `,"reasoning_effort":"low"}`, "<|assistant|><think></think>"},
		{"both agree", `{` + user + `,"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"low"}}`,
			"<|assistant|><think></think>"},
	} {
		status, body := postRaw(t, c.url+"/apply-template", r.body)
		var out struct{ Prompt string }
		if status != http.StatusOK || json.Unmarshal([]byte(body), &out) != nil || !strings.HasSuffix(out.Prompt, r.want) {
			t.Errorf("%s: %d %s, want a prompt ending %q", r.name, status, body, r.want)
		}
	}
	for _, r := range []struct{ name, body, want string }{
		{"a bound name", `{` + user + `,"chat_template_kwargs":{"messages":[]}}`, "binds it itself"},
		{"not an object", `{` + user + `,"chat_template_kwargs":[1]}`, "object of template variables"},
		{"two ways", `{` + user + `,"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"}}`, "give one"},
	} {
		status, body := postRaw(t, c.url+"/apply-template", r.body)
		if status != http.StatusBadRequest || !strings.Contains(body, r.want) {
			t.Errorf("%s: %d %s, want a 400 saying %q", r.name, status, body, r.want)
		}
	}
	status, body := postRaw(t, c.url+"/v1/chat/completions",
		`{"model":"m","max_tokens":1,`+user+`,"chat_template_kwargs":{"messages":[]}}`)
	if status != http.StatusBadRequest || !strings.Contains(body, "binds it itself") {
		t.Errorf("/v1/chat/completions with a bound name: %d %s, want a 400", status, body)
	}
}

// chatReply is a chat reply's answer and reasoning, from one route.
type chatReply struct{ answer, reasoning string }

// openAIReply posts body to /v1/chat/completions, streamed or not.
func openAIReply(t *testing.T, url, body string, stream bool) chatReply {
	t.Helper()
	if stream {
		body = strings.Replace(body, "{", `{"stream":true,`, 1)
	}
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("%s: status %d", body, resp.StatusCode)
	}
	type msg struct {
		Content          string `json:"content"`
		ReasoningContent string `json:"reasoning_content"`
	}
	var out struct {
		Choices []struct {
			Message msg `json:"message"`
			Delta   msg `json:"delta"`
		} `json:"choices"`
	}
	if !stream {
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) != 1 {
			t.Fatalf("%s: %v, %d choices", body, err, len(out.Choices))
		}
		m := out.Choices[0].Message
		return chatReply{m.Content, m.ReasoningContent}
	}
	var r chatReply
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		out.Choices = nil
		if err := json.Unmarshal([]byte(data), &out); err != nil {
			t.Fatalf("%s: frame %q: %v", body, data, err)
		}
		for _, ch := range out.Choices {
			r.answer += ch.Delta.Content
			r.reasoning += ch.Delta.ReasoningContent
		}
	}
	return r
}

// apiChatReply posts body to /api/chat, streamed or not.
func apiChatReply(t *testing.T, url, body string, stream bool) chatReply {
	t.Helper()
	if !stream {
		body = strings.Replace(body, "{", `{"stream":false,`, 1)
	}
	resp, err := http.Post(url+"/api/chat", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("%s: status %d", body, resp.StatusCode)
	}
	var r chatReply
	d := json.NewDecoder(resp.Body)
	for d.More() {
		var line struct {
			Message struct {
				Content  string `json:"content"`
				Thinking string `json:"thinking"`
			} `json:"message"`
		}
		if err := d.Decode(&line); err != nil {
			t.Fatalf("%s: %v", body, err)
		}
		r.answer += line.Message.Content
		r.reasoning += line.Message.Thinking
	}
	return r
}

// TestReasoningComesApartFromTheAnswer: a reply that starts inside the block
// the prompt opened is reasoning until the close mark, and the answer after
// it, on both routes, streamed or not; a variable that writes the block
// closed leaves the reply an answer alone. The close mark is spelled by
// several tokens, forced by a schema, and shows on neither side.
func TestReasoningComesApartFromTheAnswer(t *testing.T) {
	c := thinkingEngine(t)
	const msgs = `"messages":[{"role":"user","content":"Once upon a time"}]`
	forced := `"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"const":"ab</think>cd"}}}`
	for _, r := range []struct {
		name, body string
		want       func(chatReply) bool
	}{
		{"open", `{"model":"m","max_tokens":12,"temperature":0,` + msgs + `}`,
			func(r chatReply) bool { return r.answer == "" && r.reasoning != "" }},
		{"forced", `{"model":"m","max_tokens":32,"temperature":0,` + forced + `,` + msgs + `}`,
			func(r chatReply) bool { return r.reasoning == `"ab` && r.answer == `cd"` }},
		{"enable_thinking false", `{"model":"m","max_tokens":12,"temperature":0,"chat_template_kwargs":{"enable_thinking":false},` + msgs + `}`,
			func(r chatReply) bool { return r.answer != "" && r.reasoning == "" }},
		{"reasoning_effort low, forced", `{"model":"m","max_tokens":32,"temperature":0,"reasoning_effort":"low",` + forced + `,` + msgs + `}`,
			func(r chatReply) bool { return r.reasoning == "" && strings.TrimSpace(r.answer) == `"ab</think>cd"` }},
	} {
		whole := openAIReply(t, c.url, r.body, false)
		if !r.want(whole) {
			t.Errorf("%s: answer %q reasoning %q", r.name, whole.answer, whole.reasoning)
		}
		if streamed := openAIReply(t, c.url, r.body, true); streamed != whole {
			t.Errorf("%s streamed: answer %q reasoning %q, unstreamed %q and %q", r.name,
				streamed.answer, streamed.reasoning, whole.answer, whole.reasoning)
		}
	}
	for _, r := range []struct {
		name, think string
		want        func(chatReply) bool
	}{
		{"think true", `true`, func(r chatReply) bool { return r.answer == "" && r.reasoning != "" }},
		{"think false", `false`, func(r chatReply) bool { return r.answer != "" && r.reasoning == "" }},
		{"think low", `"low"`, func(r chatReply) bool { return r.answer != "" && r.reasoning == "" }},
	} {
		body := `{"model":"m","think":` + r.think + `,"options":{"temperature":0,"num_predict":12},` + msgs + `}`
		whole := apiChatReply(t, c.url, body, false)
		if !r.want(whole) {
			t.Errorf("/api/chat %s: content %q thinking %q", r.name, whole.answer, whole.reasoning)
		}
		if streamed := apiChatReply(t, c.url, body, true); streamed != whole {
			t.Errorf("/api/chat %s streamed: content %q thinking %q, unstreamed %q and %q", r.name,
				streamed.answer, streamed.reasoning, whole.answer, whole.reasoning)
		}
	}
}

// TestTheNativeAPIReasonsAsTheOpenAIRoute: template_vars and
// reasoning_apart are chat_template_kwargs and reasoning_content on the
// Connect surface, the same reply in the same words; without
// reasoning_apart the text is the reply as written, reasoning included.
func TestTheNativeAPIReasonsAsTheOpenAIRoute(t *testing.T) {
	c := thinkingEngine(t)
	ctx := context.Background()
	msgs := []*v1.ChatMessage{{Role: "user", Content: "Once upon a time"}}
	complete := func(vars map[string]any, apart bool) *v1.CompleteChoice {
		t.Helper()
		resp, err := c.inference.Complete(ctx, req(&v1.GenerateRequest{ModelId: "m", MaxTokens: 12, ReasoningApart: apart,
			Prompt: &v1.PromptInput{Input: &v1.PromptInput_Chat{Chat: &v1.ChatPrompt{Messages: msgs,
				AddGenerationPrompt: true, TemplateVars: protoStruct(t, vars)}}}}))
		if err != nil {
			t.Fatal(err)
		}
		return resp.Msg.Choices[0]
	}
	const body = `{"model":"m","max_tokens":12,"temperature":0,%s"messages":[{"role":"user","content":"Once upon a time"}]}`
	for _, r := range []struct {
		name    string
		vars    map[string]any
		kwargs  string
		reasons bool
	}{
		{"open", nil, "", true},
		{"enable_thinking false", map[string]any{"enable_thinking": false}, `"chat_template_kwargs":{"enable_thinking":false},`, false},
	} {
		got := complete(r.vars, true)
		want := openAIReply(t, c.url, fmt.Sprintf(body, r.kwargs), false)
		if got.Text != want.answer || got.Reasoning != want.reasoning || (got.Reasoning != "") != r.reasons {
			t.Errorf("%s: text %q reasoning %q, the OpenAI route's %q and %q", r.name, got.Text, got.Reasoning,
				want.answer, want.reasoning)
		}
	}
	if whole := complete(nil, false); whole.Reasoning != "" || whole.Text == "" {
		t.Errorf("without reasoning_apart: text %q reasoning %q, want the reply as text", whole.Text, whole.Reasoning)
	}
	ap, err := c.model.ApplyChatTemplate(ctx, req(&v1.ApplyChatTemplateRequest{ModelId: "m", Messages: msgs,
		AddGenerationPrompt: true, TemplateVars: protoStruct(t, map[string]any{"reasoning_effort": "low"})}))
	if err != nil || !strings.HasSuffix(ap.Msg.Prompt, "<think></think>") {
		t.Errorf("ApplyChatTemplate with reasoning_effort low: %v, %q", err, ap.Msg.GetPrompt())
	}
	// A Struct's numbers are doubles: a whole number reaches the template as
	// a float.
	ap, err = c.model.ApplyChatTemplate(ctx, req(&v1.ApplyChatTemplateRequest{ModelId: "m", Messages: msgs,
		AddGenerationPrompt: true, TemplateVars: protoStruct(t, map[string]any{"probe": 3, "enable_thinking": false})}))
	if err != nil || !strings.HasSuffix(ap.Msg.Prompt, "[3.0]<think></think>") {
		t.Errorf("ApplyChatTemplate with probe 3 and enable_thinking false: %v, %q", err, ap.Msg.GetPrompt())
	}
	_, err = c.model.ApplyChatTemplate(ctx, req(&v1.ApplyChatTemplateRequest{ModelId: "m", Messages: msgs,
		AddGenerationPrompt: true, TemplateVars: protoStruct(t, map[string]any{"tools": []any{}})}))
	wantCode(t, "ApplyChatTemplate binding tools", err, connect.CodeInvalidArgument)
}

// protoStruct is vars as the Connect surface carries them, nil for none.
func protoStruct(t *testing.T, vars map[string]any) *structpb.Struct {
	t.Helper()
	if vars == nil {
		return nil
	}
	s, err := structpb.NewStruct(vars)
	if err != nil {
		t.Fatal(err)
	}
	return s
}
