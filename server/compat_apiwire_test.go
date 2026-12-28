package server

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// The /api wire format's gates against the format's published examples
// (testdata/apiwire-shapes.json): every field an example carries is in the
// reply with the same JSON type, and the reply carries no field the example
// does not, but those named in apiOmitted, which this server does not have.

// apiOmitted are the documented fields this server leaves out, by shape:
// the token-id context a generate continues (refused on the way in), the
// registry digest and the family list a container does not record.
func apiOmitted() map[string][]string {
	return map[string][]string{
		"generate": {"context"},
		"tags":     {"models[].digest", "models[].details.families"},
		"ps":       {"models[].digest", "models[].details.families"},
		"show":     {"details.families"},
	}
}

// apiOpaque are objects whose keys are the model's, not the format's.
func apiOpaque() []string {
	return []string{"model_info", "message.tool_calls[].function.arguments"}
}

func apiGolden(t *testing.T) map[string]any {
	t.Helper()
	b, err := os.ReadFile(testmodels.Ref(t, "server/testdata/apiwire-shapes.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g map[string]any
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

func jsonKind(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case string:
		return "string"
	case float64:
		return "number"
	case bool:
		return "bool"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	}
	return fmt.Sprintf("%T", v)
}

// shapeDiff lists where got departs from want's shape.
func shapeDiff(want, got any, path string, omitted []string) []string {
	if slices.Contains(apiOpaque(), path) {
		if jsonKind(got) != "object" {
			return []string{path + ": " + jsonKind(got) + ", want an object"}
		}
		return nil
	}
	if jsonKind(want) != jsonKind(got) {
		return []string{fmt.Sprintf("%s: %s, want %s", path, jsonKind(got), jsonKind(want))}
	}
	join := func(k string) string {
		if path == "" {
			return k
		}
		return path + "." + k
	}
	var out []string
	switch w := want.(type) {
	case map[string]any:
		g := got.(map[string]any)
		for k, wv := range w {
			gv, ok := g[k]
			switch {
			case !ok && !slices.Contains(omitted, join(k)):
				out = append(out, join(k)+": missing")
			case ok:
				out = append(out, shapeDiff(wv, gv, join(k), omitted)...)
			}
		}
		for k := range g {
			if _, ok := w[k]; !ok {
				out = append(out, join(k)+": not in the format's example")
			}
		}
	case []any:
		g := got.([]any)
		if len(w) > 0 {
			for _, gv := range g {
				out = append(out, shapeDiff(w[0], gv, path+"[]", omitted)...)
			}
		}
	}
	return out
}

func decodeObj(t *testing.T, s string) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(s), &m); err != nil {
		t.Fatalf("%v: %s", err, s)
	}
	return m
}

// apiCall sends one request and returns its status and body; a stream's body
// is its lines.
func apiDo(t *testing.T, s *httptest.Server, method, path, body string) (int, http.Header, []string) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	req, err := http.NewRequestWithContext(ctx, method, s.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var lines []string
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		if l := strings.TrimSpace(sc.Text()); l != "" {
			lines = append(lines, l)
		}
	}
	return resp.StatusCode, resp.Header, lines
}

// embedBackend is the scripted backend with an embedder: each input's vector
// is its length and 1.
type embedBackend struct {
	*fakeBackend
	norm *int
}

func (b *embedBackend) Embed(ctx context.Context, o EmbedOptions) (*EmbedResult, error) {
	b.norm = o.Normalize
	r := &EmbedResult{ModelID: o.Model}
	for _, p := range o.Inputs {
		r.Vectors = append(r.Vectors, []float32{float32(len(p.Text)), 1})
		r.Tokens = append(r.Tokens, len(p.Text))
	}
	return r, nil
}

// apiShapes runs every route against the scripted backend and checks each
// reply against its example; it returns the departures, so the gate can run
// it against a violation.
func apiShapes(t *testing.T, s *httptest.Server, rename func(map[string]any)) []string {
	t.Helper()
	g := apiGolden(t)
	var bad []string
	check := func(name string, got map[string]any) {
		if rename != nil {
			rename(got)
		}
		for _, d := range shapeDiff(g[name], got, "", apiOmitted()[name]) {
			bad = append(bad, name+": "+d)
		}
	}
	one := func(name, method, path, body string) map[string]any {
		status, h, lines := apiDo(t, s, method, path, body)
		if status != 200 || len(lines) != 1 {
			bad = append(bad, fmt.Sprintf("%s %s: status %d, %d lines: %q", method, path, status, len(lines), lines))
			return nil
		}
		if ct := h.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
			bad = append(bad, fmt.Sprintf("%s: Content-Type %q", path, ct))
		}
		m := decodeObj(t, lines[0])
		check(name, m)
		return m
	}
	stream := func(chunk, last, path, body string) []map[string]any {
		status, h, lines := apiDo(t, s, http.MethodPost, path, body)
		if status != 200 || len(lines) < 2 {
			bad = append(bad, fmt.Sprintf("%s: status %d, %d lines: %q", path, status, len(lines), lines))
			return nil
		}
		if ct := h.Get("Content-Type"); ct != "application/x-ndjson" {
			bad = append(bad, fmt.Sprintf("%s: a stream's Content-Type is %q", path, ct))
		}
		var out []map[string]any
		for i, l := range lines {
			m := decodeObj(t, l)
			if i < len(lines)-1 {
				check(chunk, m)
			} else {
				check(last, m)
			}
			out = append(out, m)
		}
		return out
	}
	one("chat", http.MethodPost, "/api/chat", `{"model":"m-1","stream":false,"messages":[{"role":"user","content":"hi"}]}`)
	stream("chat_chunk", "chat", "/api/chat", `{"model":"m-1","messages":[{"role":"user","content":"hi"}]}`)
	one("chat_load", http.MethodPost, "/api/chat", `{"model":"m-1","messages":[]}`)
	one("generate", http.MethodPost, "/api/generate", `{"model":"m-1","prompt":"why","stream":false}`)
	stream("generate_chunk", "generate", "/api/generate", `{"model":"m-1","prompt":"why"}`)
	one("generate_load", http.MethodPost, "/api/generate", `{"model":"m-1"}`)
	one("tags", http.MethodGet, "/api/tags", "")
	one("show", http.MethodPost, "/api/show", `{"model":"m-1"}`)
	one("embed", http.MethodPost, "/api/embed", `{"model":"m-1","input":["why","is"]}`)
	one("embeddings", http.MethodPost, "/api/embeddings", `{"model":"m-1","prompt":"why"}`)
	one("version", http.MethodGet, "/api/version", "")
	one("pull", http.MethodPost, "/api/pull", `{"model":"m-1","stream":false}`)
	status, _, lines := apiDo(t, s, http.MethodPost, "/api/chat", `{"model":"nope","messages":[{"role":"user","content":"hi"}]}`)
	if status != http.StatusNotFound || len(lines) != 1 {
		bad = append(bad, fmt.Sprintf("an unknown model: status %d %q", status, lines))
	} else {
		var m map[string]any
		if err := json.Unmarshal([]byte(lines[0]), &m); err != nil {
			bad = append(bad, fmt.Sprintf("an unknown model's error is not JSON: %q", lines[0]))
		} else {
			check("error", m)
		}
	}
	// /api/ps lists a model keep_alive will unload.
	one("generate_load", http.MethodPost, "/api/generate", `{"model":"m-1","keep_alive":"1h"}`)
	one("ps", http.MethodGet, "/api/ps", "")
	return bad
}

// TestAPIRepliesHaveTheFormatsShape holds every /api route's reply to the
// format's published example, streamed and whole, and fails on a field
// renamed and on a route taken away.
func TestAPIRepliesHaveTheFormatsShape(t *testing.T) {
	f := &fakeBackend{tokens: []string{"Hel", "lo"}, reason: FinishEOS}
	s := serve(t, &embedBackend{fakeBackend: f})
	for _, b := range apiShapes(t, s, nil) {
		t.Error(b)
	}
	// Violations: a field renamed, and a route that is not served.
	renamed := apiShapes(t, s, func(m map[string]any) {
		if v, ok := m["done_reason"]; ok {
			delete(m, "done_reason")
			m["doneReason"] = v
		}
	})
	if !slices.ContainsFunc(renamed, func(b string) bool { return strings.Contains(b, "done_reason: missing") }) ||
		!slices.ContainsFunc(renamed, func(b string) bool { return strings.Contains(b, "doneReason: not in") }) {
		t.Errorf("a renamed done_reason passed the gate: %q", renamed)
	}
	mux := http.NewServeMux()
	c := &compat{b: &embedBackend{fakeBackend: f}, img: ImagePolicy{}.ready()}
	for _, r := range compatRoutes() {
		if r.path != "/api/chat" {
			h := r.handle
			mux.HandleFunc(r.path, func(w http.ResponseWriter, q *http.Request) { h(c, w, q) })
		}
	}
	without := httptest.NewServer(mux)
	defer without.Close()
	if gone := apiShapes(t, without, nil); !slices.ContainsFunc(gone, func(b string) bool { return strings.Contains(b, "/api/chat: status 404") }) {
		t.Errorf("a route taken away passed the gate: %q", gone)
	}
}

// TestAPIRepliesCarryTheGenerate: the text, the reason, the counts and the
// durations are the generate's, through both routes and both ways.
func TestAPIRepliesCarryTheGenerate(t *testing.T) {
	f := &fakeBackend{tokens: []string{"Hel", "lo"}, reason: FinishMaxTokens}
	s := serve(t, f)
	for _, x := range []struct{ path, body, field string }{
		{"/api/chat", `{"model":"m-1","messages":[{"role":"user","content":"hi"}]`, "message"},
		{"/api/generate", `{"model":"m-1","prompt":"hi"`, "response"},
	} {
		for _, stream := range []bool{false, true} {
			_, _, lines := apiDo(t, s, http.MethodPost, x.path, fmt.Sprintf(`%s,"stream":%v}`, x.body, stream))
			var text strings.Builder
			var last map[string]any
			for _, l := range lines {
				last = decodeObj(t, l)
				if x.field == "message" {
					text.WriteString(last["message"].(map[string]any)["content"].(string))
				} else {
					text.WriteString(last["response"].(string))
				}
			}
			if text.String() != "Hello" || last["done"] != true || last["done_reason"] != "length" {
				t.Errorf("%s stream=%v: %q, last %v", x.path, stream, text.String(), last)
			}
			if last["eval_count"] != 2.0 || last["prompt_eval_count"] != 7.0 ||
				last["eval_duration"] != float64(120*time.Millisecond) || last["prompt_eval_duration"] != float64(40*time.Millisecond) {
				t.Errorf("%s stream=%v: counts and durations %v", x.path, stream, last)
			}
			if stream && len(lines) != 3 {
				t.Errorf("%s: %d lines, want one a token and the last", x.path, len(lines))
			}
		}
	}
	if p := f.opts().Prompt; p.Kind != PromptChat || p.Chat.Messages[0].Content != "hi" {
		t.Errorf("generate's prompt went as %+v, want a user turn of the template", p)
	}
	apiDo(t, s, http.MethodPost, "/api/generate", `{"model":"m-1","prompt":"<s>hi","raw":true,"stream":false}`)
	if p := f.opts().Prompt; p.Kind != PromptText || p.Text != "<s>hi" {
		t.Errorf("raw went as %+v, want the text as it is", p)
	}
}

// TestAPIOptionsMapOntoTheDraw: options replace the fields of the draw the
// container states; resource options are not read; an option the sampler
// lacks, and the fields the server cannot honour, are refused by name.
func TestAPIOptionsMapOntoTheDraw(t *testing.T) {
	f := &fakeBackend{tokens: []string{"x"}, reason: FinishEOS}
	f.card = &ModelCard{Name: "m-1", Template: "{{ messages }}",
		Generation: &jlm.Generation{DoSample: true, Temperature: 0.6, TopK: 20, TopP: 0.95, TypicalP: 1, RepetitionPenalty: 1}}
	s := serve(t, f)
	gen := func(opts string) (int, string) {
		status, _, lines := apiDo(t, s, http.MethodPost, "/api/generate",
			`{"model":"m-1","prompt":"hi","stream":false,"options":`+opts+`}`)
		return status, strings.Join(lines, "")
	}
	if status, b := gen(`{}`); status != 200 {
		t.Fatalf("%d %s", status, b)
	}
	if sm := f.opts().Sampling; sm == nil || sm.Temp != 0.6 || sm.TopK != 20 || sm.TopP != 0.95 {
		t.Errorf("no options drew %+v, want the container's draw", sm)
	}
	gen(`{"temperature":0,"top_k":5,"repeat_penalty":1.3,"repeat_last_n":-1,"seed":42,"num_predict":9,"stop":["\n"],"num_ctx":8192,"num_gpu":99,"mirostat":2}`)
	o := f.opts()
	if sm := o.Sampling; sm.Temp != 0 || sm.TopK != 5 || sm.TopP != 0.95 || sm.RepeatPen != 1.3 || sm.Seed != 42 || sm.Mirostat != 2 || sm.RepeatLastN < 1<<20 {
		t.Errorf("options drew %+v", sm)
	}
	if o.MaxTokens != 9 || !slices.Equal(o.Stop, []string{"\n"}) {
		t.Errorf("num_predict and stop went as %d %q", o.MaxTokens, o.Stop)
	}
	gen(`{"repeat_last_n":0,"repeat_penalty":1.3}`)
	if sm := f.opts().Sampling; sm.RepeatPen != 1 {
		t.Errorf("repeat_last_n 0 left the penalty on: %+v", sm)
	}
	f.card.Generation = nil
	gen(`{"seed":1}`)
	if sm := f.opts().Sampling; sm.Temp != 0.8 || sm.TopK != 40 || sm.TopP != 0.9 || sm.RepeatPen != 1.1 {
		t.Errorf("a container stating no draw drew %+v, want the format's defaults", sm)
	}
	for opts, want := range map[string]string{
		`{"tfs_z":0.5}`:              "tail-free",
		`{"penalize_newline":true}`:  "newline penalty",
		`{"no_such":1}`:              "options.no_such",
		`{"top_p":2}`:                "top_p",
		`{"num_predict":0}`:          "num_predict",
		`{"temperature":"hot"}`:      "not a number",
		`{"mirostat":3}`:             "mirostat",
		`{"presence_penalty":3}`:     "presence_penalty",
		`{"repeat_last_n":-5}`:       "repeat_last_n",
		`{"top_k":1.5}`:              "whole number",
		`{"stop":"x"}`:               "options.stop",
		`{"frequency_penalty":-2.5}`: "frequency_penalty",
	} {
		if status, b := gen(opts); status != 400 || !strings.Contains(b, want) {
			t.Errorf("options %s: %d %s, want a 400 naming %q", opts, status, b, want)
		}
	}
	for body, want := range map[string]string{
		`{"model":"m-1","prompt":"hi","template":"{{ .Prompt }}"}`:                                      "template",
		`{"model":"m-1","prompt":"hi","suffix":"end"}`:                                                  "suffix",
		`{"model":"m-1","prompt":"hi","context":[1,2]}`:                                                 "context",
		`{"model":"m-1","prompt":"hi","raw":true,"system":"s"}`:                                         "raw",
		`{"model":"m-1","prompt":"hi","think":"max"}`:                                                   "think",
		`{"model":"m-1","prompt":"hi","raw":true,"think":true}`:                                         "think",
		`{"model":"m-1","prompt":"hi","format":"yaml"}`:                                                 "format",
		`{"model":"m-1","prompt":"hi","keep_alive":"soon"}`:                                             "keep_alive",
		`{"model":"m-1","messages":[{"role":"user","content":"hi","images":["bm90IGEgcGljdHVyZQ=="]}]}`: "images[0]",
	} {
		path := "/api/generate"
		if strings.Contains(body, "messages") {
			path = "/api/chat"
		}
		status, _, lines := apiDo(t, s, http.MethodPost, path, body)
		if b := strings.Join(lines, ""); status != 400 || !strings.Contains(b, want) {
			t.Errorf("%s: %d %s, want a 400 naming %q", body, status, b, want)
		}
	}
	for think, want := range map[string]model.TemplateVars{`false`: {"enable_thinking": false}, `"low"`: {"reasoning_effort": "low"}} {
		body := `{"model":"m-1","prompt":"hi","stream":false,"think":` + think + `}`
		if status, _, lines := apiDo(t, s, http.MethodPost, "/api/generate", body); status != 200 {
			t.Fatalf("%s: %d %q", body, status, lines)
		}
		if ch := f.last.Prompt.Chat; ch == nil || !maps.Equal(ch.Vars, want) || !f.last.Reasoning {
			t.Errorf("think %s: the template's variables %+v, want %v and the reasoning apart", think, ch, want)
		}
	}
	f.card.Template = ""
	if status, _, lines := apiDo(t, s, http.MethodPost, "/api/generate", `{"model":"m-1","prompt":"hi","stream":false}`); status != 200 {
		t.Fatalf("%d %q", status, lines)
	}
	if p := f.opts().Prompt; p.Kind != PromptText || p.Text != "hi" {
		t.Errorf("a model with no template was prompted with %+v, want the text", p)
	}
}

// TestAPIFormatIsTheGrammar: format "json" is any JSON object, a schema its
// grammar, as response_format's are on /v1.
func TestAPIFormatIsTheGrammar(t *testing.T) {
	f := &fakeBackend{tokens: []string{"{}"}, reason: FinishEOS}
	s := serve(t, f)
	schema := `{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`
	for format, rf := range map[string]string{
		`"json"`: `{"type":"json_object"}`,
		schema:   `{"type":"json_schema","json_schema":{"name":"x","schema":` + schema + `}}`,
	} {
		apiDo(t, s, http.MethodPost, "/api/chat", `{"model":"m-1","stream":false,"format":`+format+`,"messages":[{"role":"user","content":"hi"}]}`)
		want, err := oaResponseFormat(json.RawMessage(rf))
		if err != nil {
			t.Fatal(err)
		}
		if got := f.opts().Grammar; got == "" || got != want {
			t.Errorf("format %s: grammar %q, want response_format's %q", format, got, want)
		}
	}
}

// TestAPIToolCallsAreObjects: a call the model writes comes back as
// message.tool_calls with its arguments an object, streamed and whole; the
// request's earlier call and its answer reach the template as chat turns.
func TestAPIToolCallsAreObjects(t *testing.T) {
	f := &fakeBackend{tokens: toolScript(), reason: FinishEOS}
	s := serve(t, f)
	const tools = `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}]`
	const msgs = `[{"role":"user","content":"weather?"},` +
		`{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"location":"Rome"}}}]},` +
		`{"role":"tool","content":"sunny","tool_name":"get_weather"}]`
	for _, stream := range []bool{false, true} {
		_, _, lines := apiDo(t, s, http.MethodPost, "/api/chat",
			fmt.Sprintf(`{"model":"m-1","stream":%v,"tools":%s,"messages":%s}`, stream, tools, msgs))
		var calls []any
		var text strings.Builder
		for _, l := range lines {
			m := decodeObj(t, l)
			msg := m["message"].(map[string]any)
			text.WriteString(msg["content"].(string))
			if tc, ok := msg["tool_calls"].([]any); ok {
				calls = append(calls, tc...)
			}
		}
		if len(calls) != 1 {
			t.Fatalf("stream=%v: calls %v in %q", stream, calls, lines)
		}
		if !stream {
			for _, d := range shapeDiff(apiGolden(t)["chat_tool"], decodeObj(t, lines[0]), "", nil) {
				t.Errorf("a call's reply: %s", d)
			}
		}
		fn := calls[0].(map[string]any)["function"].(map[string]any)
		args, ok := fn["arguments"].(map[string]any)
		if fn["name"] != "get_weather" || !ok || args["location"] != "Paris" {
			t.Errorf("stream=%v: call %v, want get_weather with arguments the object {location: Paris}", stream, fn)
		}
		if strings.Contains(text.String(), "tool_call") {
			t.Errorf("stream=%v: the call's markup reached the content: %q", stream, text.String())
		}
	}
	ch := f.opts().Prompt.Chat
	if len(ch.Messages) != 3 || len(ch.Messages[1].ToolCalls) != 1 || ch.Messages[1].ToolCalls[0].Arguments != `{"location":"Rome"}` ||
		ch.Messages[2].Role != "tool" || ch.Messages[2].Name != "get_weather" || !strings.Contains(string(ch.Tools), "get_weather") {
		t.Errorf("the template was handed %+v and tools %s", ch.Messages, ch.Tools)
	}
}

// TestAPIKeepAliveUnloads: keep_alive 0 unloads after the reply, an empty
// prompt with it unloads at once, a duration unloads when it runs out and
// /api/ps shows when; copy and delete reach the models folder.
func TestAPIKeepAliveUnloads(t *testing.T) {
	f := &fakeBackend{tokens: []string{"x"}, reason: FinishEOS}
	s := serve(t, f)
	unloaded := func() []string {
		f.mu.Lock()
		defer f.mu.Unlock()
		return slices.Clone(f.unloaded)
	}
	apiDo(t, s, http.MethodPost, "/api/generate", `{"model":"m-1","prompt":"hi","stream":false}`)
	if u := unloaded(); len(u) != 0 {
		t.Fatalf("no keep_alive unloaded %v", u)
	}
	apiDo(t, s, http.MethodPost, "/api/generate", `{"model":"m-1","prompt":"hi","stream":false,"keep_alive":0}`)
	deadline := time.Now().Add(5 * time.Second)
	for len(unloaded()) == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if u := unloaded(); !slices.Equal(u, []string{"m-1"}) {
		t.Fatalf("keep_alive 0 unloaded %v", u)
	}
	_, _, lines := apiDo(t, s, http.MethodPost, "/api/generate", `{"model":"m-1","keep_alive":"0s"}`)
	if m := decodeObj(t, lines[0]); m["done_reason"] != "unload" || len(unloaded()) != 2 {
		t.Errorf("an empty prompt with keep_alive 0: %v, unloaded %v", m, unloaded())
	}
	asked := time.Now()
	apiDo(t, s, http.MethodPost, "/api/chat", `{"model":"m-1","messages":[],"keep_alive":"1h"}`)
	_, _, ps := apiDo(t, s, http.MethodGet, "/api/ps", "")
	models := decodeObj(t, ps[0])["models"].([]any)
	at, _ := models[0].(map[string]any)["expires_at"].(string)
	if when, err := time.Parse(time.RFC3339Nano, at); err != nil || when.Before(asked.Add(time.Hour)) || when.After(time.Now().Add(time.Hour)) {
		t.Errorf("/api/ps does not say when keep_alive 1h unloads: %v", models)
	}
	apiDo(t, s, http.MethodPost, "/api/chat", `{"model":"m-1","messages":[],"keep_alive":"50ms"}`)
	deadline = time.Now().Add(5 * time.Second)
	for len(unloaded()) < 3 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if len(unloaded()) != 3 {
		t.Errorf("keep_alive 50ms did not unload: %v", unloaded())
	}
	if status, _, _ := apiDo(t, s, http.MethodPost, "/api/copy", `{"source":"m-1","destination":"mine"}`); status != 200 || !slices.Equal(f.aliased, []string{"m-1=mine"}) {
		t.Errorf("copy: %d, aliased %v", status, f.aliased)
	}
	if status, _, _ := apiDo(t, s, http.MethodDelete, "/api/delete", `{"model":"mine"}`); status != 200 || !slices.Equal(f.removed, []string{"mine"}) {
		t.Errorf("delete: %d, removed %v", status, f.removed)
	}
	if status, _, _ := apiDo(t, s, http.MethodPost, "/api/pull", `{"model":"nope"}`); status != http.StatusNotFound {
		t.Errorf("pulling a model the server lacks answered %d", status)
	}
}

// TestAPIEmbedNormalises: /api/embed's vectors are unit length (the engine's
// default) and /api/embeddings' the pooled row as it is.
func TestAPIEmbedNormalises(t *testing.T) {
	b := &embedBackend{fakeBackend: &fakeBackend{}}
	s := serve(t, b)
	apiDo(t, s, http.MethodPost, "/api/embed", `{"model":"m-1","input":"why"}`)
	if b.norm != nil {
		t.Errorf("/api/embed asked normalisation %d, want the default", *b.norm)
	}
	_, _, lines := apiDo(t, s, http.MethodPost, "/api/embeddings", `{"model":"m-1","prompt":"why"}`)
	if b.norm == nil || *b.norm >= 0 {
		t.Errorf("/api/embeddings asked %v, want the pooled row as it is", b.norm)
	}
	if v := decodeObj(t, lines[0])["embedding"].([]any); len(v) != 2 || v[0] != 3.0 {
		t.Errorf("/api/embeddings: %v", v)
	}
}
