package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/grammar"
)

// The tool-call syntaxes are held to each family's own template: the
// template renders an assistant turn that calls a tool, the turn's text after
// the generation prompt is what the model was trained to write, and that text
// must parse back to the call -- and must be a reply the forced-call grammar
// accepts.

const syntaxTools = `[{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}, "days": {"type": "integer", "description": "Forecast length"}, "radius_km": {"type": "number", "description": "Search radius"}}, "required": ["location"]}}}, {"type": "function", "function": {"name": "get_time", "description": "Get the time in a zone", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}}}]`

const syntaxArgs = `{"location": "Zürich", "unit": "celsius", "days": 3, "radius_km": 10.5}`

// syntaxCase is one family's template. sample, when set, is the reply to
// read instead of the template's rendering: a template that does not render
// an assistant's calls (it only describes them), or one whose rendering is
// not what the model writes (harmony's recipient sits in the channel when
// gpt-oss writes it). noGrammar marks a rendering the grammar writes
// differently on purpose.
type syntaxCase struct {
	file      string
	syn       string
	sample    string
	noGrammar string
}

func syntaxCases() []syntaxCase {
	return []syntaxCase{
		{file: "qwen2.5.jinja", syn: "hermes"},
		{file: "qwen3.jinja", syn: "hermes"},
		{file: "qwen3-next.jinja", syn: "hermes"},
		{file: "internvl3.jinja", syn: "hermes"},
		{file: "jamba.jinja", syn: "hermes",
			sample: "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}\n</tool_call>"},
		{file: "granite4.jinja", syn: "hermes"},
		{file: "exaone4.jinja", syn: "hermes", noGrammar: "EXAONE writes no newlines inside <tool_call>"},
		{file: "smollm3.jinja", syn: "hermes",
			sample: "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}\n</tool_call>"},
		{file: "falcon-h1.jinja", syn: "hermes",
			sample: "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}\n</tool_call>"},
		{file: "qwen3.5.jinja", syn: "qwen-xml"},
		{file: "nemotron3.jinja", syn: "qwen-xml"},
		{file: "Qwen3-Coder.jinja", syn: "qwen-xml"},
		{file: "seed-oss.jinja", syn: "seed-xml"},
		{file: "glm4.5.jinja", syn: "glm"},
		{file: "GLM-4.6.jinja", syn: "glm"},
		{file: "GLM-4.7-Flash.jinja", syn: "glm", noGrammar: "GLM-4.7 writes no newlines between its tags"},
		{file: "inclusionai-ling-3.0-flash.jinja", syn: "glm", noGrammar: "Ling writes no newlines between its tags"},
		{file: "minimax-m2.jinja", syn: "minimax"},
		{file: "deepseek-ai-DeepSeek-V4.jinja", syn: "dsml"},
		{file: "deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja", syn: "deepseek-v3"},
		{file: "deepseek-v3.2.jinja", syn: "deepseek-v3.1"},
		{file: "deepseek-ai-DeepSeek-V3.1.jinja", syn: "deepseek-v3.1"},
		{file: "Kimi-K2-Instruct.jinja", syn: "kimi"},
		{file: "Kimi-K3.jinja", syn: "kimi-xtml", noGrammar: "the grammar writes the arguments as one JSON block, the template's other form"},
		{file: "gpt-oss.jinja", syn: "harmony",
			sample: "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>" + syntaxArgs},
		{file: "mistral-v0.3.jinja", syn: "hermes",
			sample:    "[{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}]",
			noGrammar: "this template declares no tools: the default syntax's grammar writes Hermes"},
		{file: "ministral3.jinja", syn: "mistral-args"},
		{file: "Mistral-Small-3.2-24B-Instruct-2506.jinja", syn: "mistral-args"},
		{file: "granite3.3.jinja", syn: "granite",
			sample: "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}]"},
		{file: "ibm-granite-granite-3.3-2B-Instruct.jinja", syn: "granite",
			sample: "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}]"},
		{file: "nemotron-h.jinja", syn: "nemotron",
			sample: "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}]</TOOLCALL>"},
		{file: "command-r7b.tool_use.jinja", syn: "command-r7b"},
		{file: "command-r.tool_use.jinja", syn: "command-r",
			sample:    "Action: ```json\n[\n    {\n        \"tool_name\": \"get_weather\",\n        \"parameters\": " + syntaxArgs + "\n    }\n]\n```",
			noGrammar: "the sample is indented as the template's example is; the grammar writes one line per call"},
		{file: "Apertus-8B-Instruct.jinja", syn: "apertus"},
		{file: "phi4-mini.jinja", syn: "phi4-mini",
			sample: "functools[{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs + "}]"},
		{file: "llama3.jinja", syn: "json"},
		{file: "meta-llama-Llama-3.2-3B-Instruct.jinja", syn: "json"},
		{file: "llama4.jinja", syn: "pythonic", noGrammar: "Llama 4's template quotes every value; the grammar writes each as its type"},
		{file: "lfm2-moe.jinja", syn: "lfm2",
			sample: "<|tool_call_start|>[get_weather(location=\"Zürich\", unit=\"celsius\", days=3, radius_km=10.5)]<|tool_call_end|>"},
		{file: "LFM2.5-Instruct.jinja", syn: "lfm2",
			sample: "<|tool_call_start|>[get_weather(location=\"Zürich\", unit=\"celsius\", days=3, radius_km=10.5)]<|tool_call_end|>"},
		{file: "hunyuan.jinja", syn: "hunyuan"},
		{file: "gemma4.jinja", syn: "gemma4"},
	}
}

// readSyntaxTemplate finds a template in tok/jinja's set or this package's:
// testdata/tooltemplates holds, byte for byte, the GGUF oracle's
// models/templates copies of the families tok/jinja's set does not carry.
func readSyntaxTemplate(t *testing.T, file string) string {
	for _, dir := range []string{filepath.Join("..", "tok", "jinja", "testdata", "templates"),
		filepath.Join("testdata", "tooltemplates")} {
		if b, err := os.ReadFile(filepath.Join(dir, file)); err == nil {
			return string(b)
		}
	}
	t.Fatalf("%s: not in either template set", file)
	return ""
}

// renderedCall is the template's assistant turn that calls get_weather: the
// conversation with the call, less the same conversation's generation prompt.
func renderedCall(t *testing.T, src string) (reply, prompt string) {
	user := model.ChatMessage{Role: "user", Content: "What is the weather in Zürich for the next 3 days?"}
	call := model.ChatMessage{Role: "assistant", ToolCalls: []model.ToolCall{{ID: "a1b2c3d4e", Name: "get_weather", Arguments: syntaxArgs}}}
	p, err := model.RenderChatTemplate(src, "<s>", "</s>", nil, []model.ChatMessage{user}, model.ChatOptions{Tools: []byte(syntaxTools), AddGenerationPrompt: true})
	if err != nil {
		t.Fatalf("generation prompt: %v", err)
	}
	f, err := model.RenderChatTemplate(src, "<s>", "</s>", nil, []model.ChatMessage{user, call}, model.ChatOptions{Tools: []byte(syntaxTools)})
	if err != nil {
		t.Fatalf("the call: %v", err)
	}
	i := 0
	for i < len(p) && i < len(f) && p[i] == f[i] {
		i++
	}
	// A marker the prompt and the call both open with ("<" of "<think>" and
	// of "<｜tool▁calls▁begin｜>") belongs to the call.
	if i > 0 && (f[i-1] == '<' || f[i-1] == '[') {
		i--
	}
	return f[i:], p[:i]
}

func sameArgs(t *testing.T, got, want string) bool {
	var g, w any
	if err := json.Unmarshal([]byte(got), &g); err != nil {
		t.Errorf("arguments %q are not JSON: %v", got, err)
		return false
	}
	json.Unmarshal([]byte(want), &w)
	return reflect.DeepEqual(g, w)
}

func TestToolSyntaxReadsItsTemplatesCalls(t *testing.T) {
	tools := model.ParseToolSet([]byte(syntaxTools))
	for _, c := range syntaxCases() {
		t.Run(c.file, func(t *testing.T) {
			src := readSyntaxTemplate(t, c.file)
			form := convert.ToolFormOf(src, nil)
			if form.Name != c.syn {
				t.Fatalf("syntax %s, want %s", form.Name, c.syn)
			}
			if err := form.Valid(); err != nil {
				t.Fatal(err)
			}
			syn := model.ToolSyntaxFor(form)
			reply, prompt := c.sample, ""
			if reply == "" {
				reply, prompt = renderedCall(t, src)
			}
			content, calls := syn.Parse(reply, tools)
			if len(calls) != 1 || calls[0].Name != "get_weather" || !sameArgs(t, calls[0].Arguments, syntaxArgs) {
				t.Fatalf("reply %q read as %+v", reply, calls)
			}
			if strings.Contains(content, "get_weather") || strings.Contains(content, "Zürich") {
				t.Errorf("the call's markup stayed in the text: %q", content)
			}
			// The declared-name check: the same call to a tool the request
			// did not declare is text.
			only := model.ParseToolSet([]byte(`[{"type": "function", "function": {"name": "get_time"}}]`))
			if _, calls := syn.Parse(reply, only); len(calls) != 0 {
				t.Errorf("a call to an undeclared tool was read: %+v", calls)
			}
			if c.noGrammar != "" {
				t.Logf("grammar not held to this rendering: %s", c.noGrammar)
				return
			}
			g, err := model.ToolGrammarOf(syn, syn.Reasoning(src, prompt), tools, model.ToolChoice{Mode: model.ToolChoiceFunction, Name: "get_weather"})
			if err != nil {
				t.Fatal(err)
			}
			if !grammarAccepts(t, g, strings.TrimRight(reply, " \n")) {
				t.Errorf("the forced-call grammar refuses the family's own call %q:\n%s", reply, g)
			}
		})
	}
}

// grammarAccepts reports whether src accepts some prefix of text that ends
// where the grammar may end, the rest being the template's end-of-turn
// markup.
func grammarAccepts(t *testing.T, src, text string) bool {
	gr, err := grammar.Parse(src)
	if err != nil {
		t.Fatalf("grammar: %v\n%s", err, src)
	}
	m := grammar.NewMatcher(gr, grammar.IndexTokens(charVocab{}))
	st := m.Start()
	for i := 0; i < len(text); i++ {
		if m.Done(st) && i > 0 {
			return true
		}
		next, ok := m.AcceptText(st, text[i:i+1])
		if !ok {
			t.Logf("refused at byte %d: %q|%q", i, text[:i], text[i:])
			return false
		}
		st = next
	}
	return m.Done(st)
}

// charVocab is a vocabulary of nothing: the matcher is driven by text.
type charVocab struct{}

func (charVocab) Size() int                     { return 1 }
func (charVocab) Piece(id int32) (string, bool) { return "x", true }
func (charVocab) IsEOG(id int32) bool           { return false }

// TestToolSyntaxStreamsCallsAsTheyClose: a reply streamed piece by piece
// shows the text around the calls, never the markup, and hands each call out
// when its markup closes rather than at the end.
func TestToolSyntaxStreamsCallsAsTheyClose(t *testing.T) {
	tools := model.ParseToolSet([]byte(syntaxTools))
	reply := "Let me check. <tool_call>\n{\"name\": \"get_weather\", \"arguments\": " + syntaxArgs +
		"}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"CET\"}}\n</tool_call>"
	ts := model.NewTextToolStream(model.ToolSyntaxFor(convert.DefaultToolForm()), tools)
	var shown strings.Builder
	var at []int
	var calls []model.ToolCall
	for i := 0; i < len(reply); i += 3 {
		s, cs := ts.PushText(reply[i:min(i+3, len(reply))])
		shown.WriteString(s)
		for range cs {
			at = append(at, i)
		}
		calls = append(calls, cs...)
	}
	tail, rest, content := ts.Finish()
	shown.WriteString(tail)
	calls = append(calls, rest...)
	if strings.TrimSpace(shown.String()) != "Let me check." || content != "Let me check." {
		t.Fatalf("shown %q, content %q", shown.String(), content)
	}
	if len(calls) != 2 || calls[0].Name != "get_weather" || calls[1].Name != "get_time" ||
		calls[1].Arguments != `{"zone":"CET"}` {
		t.Fatalf("calls %+v", calls)
	}
	if len(at) != 2 || at[0] >= strings.Index(reply, "get_time") {
		t.Fatalf("the first call came out at byte %v, not when its markup closed", at)
	}
}

// TestToolChoiceReachesTheTemplate: a template that reads tool_choice
// (Kimi-K3's) is told "required" and "none"; one that does not renders the
// same either way, and no choice renders as before.
func TestToolChoiceReachesTheTemplate(t *testing.T) {
	user := []model.ChatMessage{{Role: "user", Content: "Weather in Zürich?"}}
	render := func(file string, c model.ToolChoice) string {
		src := readSyntaxTemplate(t, file)
		tpl, err := (&model.Model{}).CompiledTemplate(src)
		if err != nil {
			t.Fatal(err)
		}
		out, err := model.RenderCompiled(tpl, src, "", "", nil, user, model.ChatOptions{Tools: []byte(syntaxTools), Choice: c, AddGenerationPrompt: true}, false, "")
		if err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		return out
	}
	auto := render("Kimi-K3.jinja", model.ToolChoice{})
	req := render("Kimi-K3.jinja", model.ToolChoice{Mode: model.ToolChoiceRequired})
	none := render("Kimi-K3.jinja", model.ToolChoice{Mode: model.ToolChoiceNone})
	if strings.Contains(auto, "MUST") || !strings.Contains(req, "You MUST call tools") ||
		!strings.Contains(none, "You MUST NOT call any tools") {
		t.Fatalf("Kimi-K3 did not read tool_choice:\nauto %q\nrequired %q\nnone %q", tail(auto), tail(req), tail(none))
	}
	if a, r := render("qwen3.jinja", model.ToolChoice{}), render("qwen3.jinja", model.ToolChoice{Mode: model.ToolChoiceRequired}); a != r {
		t.Fatalf("a template that does not read tool_choice rendered it")
	}
}

func tail(s string) string { return s[max(0, len(s)-160):] }

// TestToolStreamReadsCallsPastTheReasoning: a call the model writes while it
// reasons is neither a call nor shown; the answer's call is. Without the
// reasoning stream in front both are calls, which is the violation.
func TestToolStreamReadsCallsPastTheReasoning(t *testing.T) {
	tools := model.ParseToolSet([]byte(syntaxTools))
	call := func(name, args string) string {
		return "<tool_call>\n{\"name\": \"" + name + "\", \"arguments\": " + args + "}\n</tool_call>"
	}
	reply := "<think>I could " + call("get_time", `{"zone": "CET"}`) + " first.</think>\n\nLet me check. " +
		call("get_weather", syntaxArgs)
	read := func(past bool) ([]model.ToolCall, string) {
		ts := model.NewTextToolStream(model.ToolSyntaxFor(convert.DefaultToolForm()), tools)
		if past {
			ts.PastReasoning(model.NewTextReasoningStream("<think>", "</think>", false))
		}
		var calls []model.ToolCall
		var shown strings.Builder
		for i := 0; i < len(reply); i += 5 {
			s, cs := ts.PushText(reply[i:min(i+5, len(reply))])
			shown.WriteString(s)
			calls = append(calls, cs...)
		}
		tail, rest, _ := ts.Finish()
		shown.WriteString(tail)
		return append(calls, rest...), strings.TrimSpace(shown.String())
	}
	calls, shown := read(true)
	if len(calls) != 1 || calls[0].Name != "get_weather" || shown != "Let me check." {
		t.Fatalf("past the reasoning: calls %+v, shown %q", calls, shown)
	}
	if calls, _ := read(false); len(calls) != 2 {
		t.Fatalf("with the reasoning read: %d calls, want both: the gate cannot tell", len(calls))
	}
}
