package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// Models whose chat template reads no tools are served the generic tool
// format: the system message names the tools and an example call, the
// reply is held to {"tool_call": ...} or {"response": ...}, and the reply is
// read back as OpenAI tool calls or content. testdata/golden/generic holds
// each gated request and what scripts/genericgold.py rendered and answered
// with for it on each model.
func genericModels() []string {
	return []string{"gemma-2-2b-it-Q4_K_M", "Qwen2-1.5B-Instruct-Q4_K_M", "Mistral-7B-Instruct-v0.3-Q4_K_M"}
}

// noSystemRole says the generic model's template has no system role: its
// request with a system turn is refused (model.SystemRoleError), and its tools
// are stated before the first turn's text.
func noSystemRole(stem string) bool {
	return stem == "gemma-2-2b-it-Q4_K_M" || stem == "Mistral-7B-Instruct-v0.3-Q4_K_M"
}

type genericGolden struct {
	Content   string `json:"content"`
	ToolCalls []struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"tool_calls"`
}

// compact is JSON without its whitespace.
func compact(t *testing.T, s string) string {
	t.Helper()
	var v any
	if err := json.Unmarshal([]byte(s), &v); err != nil {
		t.Fatalf("%s: %v", s, err)
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// toolBand is how far a card's logits may stand from the CPU's at a token
// (AGENTS.md RULE 11c puts the f32 reduction-order band at 0.2-0.94 of a
// logit, wider with every block placed): a decision the CPU takes by less is
// a near tie a card may take the other way.
const toolBand = 1.0

// decisionMargin is the CPU's margin for a call over an answer, logit(tool)
// - logit(response), at the token where the reply chooses its key, and
// whether both keys stood in the distribution's top alternatives there. One
// that did not is further from the other than the last alternative listed,
// so the margin is at least what is returned.
func decisionMargin(lp *oaChatLogprobs) (float64, bool) {
	if lp == nil {
		return 0, false
	}
	key := func(tok string) string {
		switch k := strings.Trim(tok, ` "{`); {
		case strings.HasPrefix(k, "tool"):
			return "tool"
		case strings.HasPrefix(k, "response"):
			return "response"
		}
		return ""
	}
	for _, e := range lp.Content {
		chosen := key(e.Token)
		if chosen == "" {
			continue
		}
		sign := 1.0
		if chosen == "response" {
			sign = -1
		}
		low := e.Logprob
		for _, a := range e.TopLogprobs {
			if k := key(a.Token); k != "" && k != chosen {
				return sign * float64(e.Logprob-a.Logprob), true
			}
			low = min(low, a.Logprob)
		}
		return sign * float64(e.Logprob-low), false
	}
	return 0, false
}

// TestGenericToolsMatchLlamaCpp: on a model whose template reads no tools,
// each request renders the prompt the golden holds for it and is answered as
// the golden answers -- the same tool call, arguments and all, or the same
// content -- through the server's own chat completions, on the CPU and on a
// card. A request with a system turn to a template with no system role is
// refused instead, as a 400 naming the role. A card takes the CPU's choice
// of a call or an answer wherever the CPU took it by more than the band
// (toolBand); within it the choice is a near tie (RULE 11c) and only an answer
// of either kind is asked. The violation is the system message left out of the
// prompt, or the reply left unconstrained.
func TestGenericToolsMatchLlamaCpp(t *testing.T) {
	dir := testmodels.RefDir(t, "server/testdata/golden/generic")
	reqs, err := filepath.Glob(filepath.Join(dir, "*.request.json"))
	if err != nil || len(reqs) < 5 {
		t.Fatalf("%d requests in %s (%v): the gate covers nothing", len(reqs), dir, err)
	}
	for _, stem := range genericModels() {
		// The CPU arm's margin at each request's choice, read by the card arm.
		margins := map[string]float64{}
		for _, arm := range []string{"cpu", "card"} {
			t.Run(stem+"/"+arm, func(t *testing.T) {
				devs := []string{"cpu"}
				if arm == "card" {
					if !testdevices.Selected() {
						t.Skip("JITLLM_TEST_DEVICES selects no card: the card arm runs where one is given")
					}
					devs = testdevices.Take(t, 1, "cuda:0")
				}
				_, lm, c := loadedEngine(t, stem+".jlm", "m", LoadOptions{DeviceIDs: devs})
				syn, err := lm.m.ToolSyntax()
				if err != nil || !syn.Generic() {
					t.Fatalf("%s: tool syntax %v (%v), want the generic form: the gate proves nothing", stem, syn, err)
				}
				bos, eos := lm.m.SpecialText()
				before := lm.grammars.toolForced.Load()
				ran, skipped, refused, ties := 0, 0, 0, 0
				for _, rf := range reqs {
					name := strings.TrimSuffix(filepath.Base(rf), ".request.json")
					t.Run(name, func(t *testing.T) {
						body, err := os.ReadFile(rf)
						if err != nil {
							t.Fatal(err)
						}

						// The prompt: the request the server read, rendered by the model.
						f := &fakeBackend{tokens: []string{"ok"}, reason: FinishEOS}
						r := post(t, serve(t, f), "/v1/chat/completions", string(body))
						r.Body.Close()
						ch := f.opts().Prompt.Chat
						prompt, err := lm.m.ChatPrompt(ch.Messages, ch.options())
						var sr *model.SystemRoleError
						if errors.As(err, &sr) && noSystemRole(stem) {
							// A system turn to a template with no system role is the
							// caller's to change: refused, and answered as a 400.
							status, b := postRaw(t, c.url+"/v1/chat/completions", string(body))
							if status != http.StatusBadRequest || !strings.Contains(b, "no system role") {
								t.Fatalf("%s: %d %s, want a 400 naming the missing system role", name, status, b)
							}
							refused++
							return
						}
						if err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						wantPrompt, err := os.ReadFile(filepath.Join(dir, name+"."+stem+".prompt.txt"))
						if err != nil {
							t.Fatalf("%s: no golden (%v): record it with scripts/genericgold.py", name, err)
						}
						var want genericGolden
						gb, err := os.ReadFile(filepath.Join(dir, name+"."+stem+".response.json"))
						if err != nil || json.Unmarshal(gb, &want) != nil {
							t.Fatalf("%s: no golden answer (%v)", name, err)
						}
						// The golden's template had an empty bos_token (the tokenizer adds it)
						// and an empty eos_token, where the chat path renders both as the template
						// writes them: the prompts are equal past those two.
						got := strings.TrimPrefix(prompt, bos)
						if strings.ReplaceAll(got, eos, "") != strings.ReplaceAll(string(wantPrompt), eos, "") {
							i := 0
							for i < len(got) && i < len(wantPrompt) && got[i] == wantPrompt[i] {
								i++
							}
							t.Fatalf("%s: prompt parts from the golden's at byte %d:\n got  %q\n want %q", name, i,
								got[i:min(len(got), i+80)], string(wantPrompt[i:min(len(wantPrompt), i+80)]))
						}
						// The answer, from the same tokens: a conversation that ends a turn with
						// the eos token is not the one the golden answered.
						if got != string(wantPrompt) {
							t.Logf("%s: the prompt writes %q where the golden's does not: the answer is not compared", name, eos)
							skipped++
							return
						}
						// The raw distribution's alternatives ride along: they change no token.
						lpBody := strings.Replace(string(body), `"temperature"`,
							fmt.Sprintf(`"logprobs":true,"top_logprobs":%d,"temperature"`, model.MaxTopLogprobs), 1)
						status, b := postRaw(t, c.url+"/v1/chat/completions", lpBody)
						var out oaChatResponse
						if status != 200 || json.Unmarshal([]byte(b), &out) != nil || len(out.Choices) != 1 {
							t.Fatalf("%s: %d %s", name, status, b)
						}
						msg := out.Choices[0].Message
						if arm == "cpu" {
							mg, both := decisionMargin(out.Choices[0].Logprobs)
							margins[name] = mg
							t.Logf("%s: the CPU favours a call over an answer by %+.3f (both keys listed %v)", name, mg, both)
						}
						if mg, ok := margins[name]; arm == "card" && ok && math.Abs(mg) <= toolBand &&
							(len(msg.ToolCalls) > 0) != (len(want.ToolCalls) > 0) {
							if strings.TrimSpace(msg.Content) == "" && len(msg.ToolCalls) == 0 {
								t.Fatalf("%s: neither a call nor an answer", name)
							}
							t.Logf("%s: the card took the other key, %d calls and content %q, where the CPU's margin "+
								"%+.3f is inside the %.1f band: a near tie, not compared", name, len(msg.ToolCalls), msg.Content, mg, toolBand)
							ties++
							ran++
							return
						}
						if len(msg.ToolCalls) != len(want.ToolCalls) {
							t.Fatalf("%s: calls %+v content %q, the golden answered %+v content %q", name, msg.ToolCalls,
								msg.Content, want.ToolCalls, want.Content)
						}
						for i, tc := range msg.ToolCalls {
							w := want.ToolCalls[i]
							if tc.Function.Name != w.Name || compact(t, tc.Function.Arguments) != compact(t, string(w.Arguments)) {
								t.Fatalf("%s: call %s(%s), the golden answered %s(%s)", name, tc.Function.Name,
									tc.Function.Arguments, w.Name, w.Arguments)
							}
						}
						if len(want.ToolCalls) > 0 && *out.Choices[0].FinishReason != "tool_calls" {
							t.Fatalf("%s: finish %q for a call", name, *out.Choices[0].FinishReason)
						}
						// Words are the CPU's to match; a card's rounding may part them at
						// a near tie (RULE 11c), so there the answer must be an answer.
						if arm == "cpu" && strings.TrimSpace(msg.Content) != strings.TrimSpace(want.Content) ||
							(strings.TrimSpace(msg.Content) == "") != (strings.TrimSpace(want.Content) == "") {
							t.Fatalf("%s: content %q, the golden answered %q", name, msg.Content, want.Content)
						}
						t.Logf("%s: %d calls, content %q", name, len(msg.ToolCalls), msg.Content)
						ran++
					})
				}
				want := 0
				if noSystemRole(stem) {
					want = 1
				}
				if ran+skipped+refused != len(reqs) || skipped > 1 || refused != want || lm.grammars.toolForced.Load() == before {
					t.Fatalf("ran %d, skipped %d and refused %d (want %d) of %d requests with %d constrained replies",
						ran, skipped, refused, want, len(reqs), lm.grammars.toolForced.Load()-before)
				}
				// A gate whose every choice is a tie compares nothing on the card.
				if ties > 1 || ties >= ran {
					t.Fatalf("%d of %d answered requests are near ties: the card's choices are not compared", ties, ran)
				}
				if arm == "card" && len(margins) == 0 {
					t.Log("the CPU arm did not run first: every choice on the card is compared")
				}
			})
		}
	}
}

// TestGenericToolsStreamAndForbid: the same replies stream (a call as it
// closes, an answer as it is written), the Anthropic route returns the call as
// a tool_use block, and tool_choice none is a plain conversation that is told
// nothing of its tools.
func TestGenericToolsStreamAndForbid(t *testing.T) {
	dir := testmodels.RefDir(t, "server/testdata/golden/generic")
	_, lm, c := loadedEngine(t, genericModels()[1]+".jlm", "m", LoadOptions{DeviceIDs: []string{"cpu"}})
	read := func(name string) string {
		b, err := os.ReadFile(filepath.Join(dir, name+".request.json"))
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	streamed := func(body string) (string, []oaToolCall, string) {
		t.Helper()
		body = strings.Replace(body, `"temperature"`, `"stream":true,"temperature"`, 1)
		resp, err := http.Post(c.url+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		fr := newFrameReader(resp.Body)
		var text strings.Builder
		var calls []oaToolCall
		finish := ""
		for {
			x, ok := fr.next()
			if !ok || x.data == "[DONE]" {
				break
			}
			var ch oaChatResponse
			if err := json.Unmarshal([]byte(x.data), &ch); err != nil {
				t.Fatalf("%s: %v", x.data, err)
			}
			if d := ch.Choices[0].Delta; d != nil {
				text.WriteString(d.Content)
				calls = append(calls, d.ToolCalls...)
			}
			if ch.Choices[0].FinishReason != nil {
				finish = *ch.Choices[0].FinishReason
			}
		}
		return text.String(), calls, finish
	}
	plain := func(body string) oaChatResponse {
		t.Helper()
		status, b := postRaw(t, c.url+"/v1/chat/completions", body)
		var out oaChatResponse
		if status != 200 || json.Unmarshal([]byte(b), &out) != nil {
			t.Fatalf("%d %s", status, b)
		}
		return out
	}
	for _, name := range []string{"weather", "result"} {
		body := read(name)
		whole := plain(body).Choices[0].Message
		text, calls, finish := streamed(body)
		if len(calls) != len(whole.ToolCalls) || strings.TrimSpace(text) != strings.TrimSpace(whole.Content) {
			t.Fatalf("%s: streamed %q %+v, whole %q %+v", name, text, calls, whole.Content, whole.ToolCalls)
		}
		for i, tc := range calls {
			if tc.Function.Name != whole.ToolCalls[i].Function.Name || tc.Index == nil || *tc.Index != i ||
				compact(t, tc.Function.Arguments) != compact(t, whole.ToolCalls[i].Function.Arguments) {
				t.Fatalf("%s: streamed call %d %+v, whole %+v", name, i, tc, whole.ToolCalls[i])
			}
		}
		if (len(calls) > 0) != (finish == "tool_calls") {
			t.Fatalf("%s: finish %q with %d calls", name, finish, len(calls))
		}
	}

	// Anthropic: the same tools and questions, as a tool_use block and as text.
	var oa struct {
		Tools []struct {
			Function struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Parameters  json.RawMessage `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal([]byte(read("weather")), &oa); err != nil {
		t.Fatal(err)
	}
	type anTool struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		InputSchema json.RawMessage `json:"input_schema"`
	}
	var ats []anTool
	for _, x := range oa.Tools {
		ats = append(ats, anTool{x.Function.Name, x.Function.Description, x.Function.Parameters})
	}
	tb, _ := json.Marshal(ats)
	an := func(msgs string) anResponse {
		t.Helper()
		body := fmt.Sprintf(`{"model":"m","max_tokens":200,"temperature":0,"messages":%s,"tools":%s}`, msgs, tb)
		status, b := postRaw(t, c.url+"/v1/messages", body)
		var r anResponse
		if status != 200 || json.Unmarshal([]byte(b), &r) != nil || r.StopReason == nil {
			t.Fatalf("anthropic: %d %s", status, b)
		}
		return r
	}
	ask := `{"role":"user","content":"What is the weather in Paris right now?"}`
	ar := an(`[` + ask + `]`)
	used := 0
	for _, blk := range ar.Content {
		if blk.Type == "tool_use" && blk.Name == "get_weather" {
			used++
			validArgs(t, "anthropic", blk.Name, string(blk.Input))
		}
	}
	if *ar.StopReason != "tool_use" || used != 1 {
		t.Fatalf("anthropic: %d get_weather blocks, stop %s", used, *ar.StopReason)
	}
	// A reply that answers is the answer's text, not the JSON it came in.
	ans := an(`[` + ask + `,{"role":"assistant","content":[{"type":"tool_use","id":"call_1","name":"get_weather",` +
		`"input":{"location":"Paris"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1",` +
		`"content":"21 C and sunny"}]}]`)
	if *ans.StopReason != "end_turn" || len(ans.Content) != 1 || ans.Content[0].Type != "text" || ans.Content[0].Text == nil ||
		strings.TrimSpace(*ans.Content[0].Text) == "" || strings.Contains(*ans.Content[0].Text, `"response"`) {
		t.Fatalf("anthropic answer: stop %s, %d blocks", *ans.StopReason, len(ans.Content))
	}
	t.Logf("anthropic: %s(%s), then %q", ar.Content[0].Name, ar.Content[0].Input, *ans.Content[0].Text)

	// Forbidden: the server drops the tools, so the model is told nothing of
	// them and answers in text.
	before := lm.grammars.toolForced.Load()
	none := plain(strings.Replace(read("weather"), `"parallel_tool_calls"`, `"tool_choice":"none","parallel_tool_calls"`, 1))
	if m := none.Choices[0].Message; len(m.ToolCalls) != 0 || strings.TrimSpace(m.Content) == "" ||
		strings.Contains(m.Content, `"tool_call"`) || lm.grammars.toolForced.Load() != before {
		t.Fatalf("tool_choice none: %+v", m)
	}
}
