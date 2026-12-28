package server

import (
	"bufio"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image/color"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// apiReply is an /api route's reply on a real server: the text and the
// calls, streamed lines joined.
func apiReply(t *testing.T, url, path, body string) (string, []apiToolCall, map[string]any) {
	t.Helper()
	resp, err := http.Post(url+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var text strings.Builder
	var calls []apiToolCall
	var last map[string]any
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		if resp.StatusCode != 200 {
			t.Fatalf("%s: %d %s", path, resp.StatusCode, sc.Text())
		}
		var line struct {
			Response string     `json:"response"`
			Message  apiMessage `json:"message"`
		}
		if err := json.Unmarshal(sc.Bytes(), &line); err != nil {
			t.Fatalf("%s: %v: %s", path, err, sc.Text())
		}
		json.Unmarshal(sc.Bytes(), &last)
		text.WriteString(line.Response + line.Message.Content)
		calls = append(calls, line.Message.ToolCalls...)
	}
	if last["done"] != true {
		t.Fatalf("%s: the reply did not end done: %v", path, last)
	}
	return text.String(), calls, last
}

// oaReply is /v1/chat/completions' reply whole: its text and calls.
func oaReply(t *testing.T, url, body string) (string, []oaToolCall) {
	t.Helper()
	status, b := postRaw(t, url+"/v1/chat/completions", body)
	var out oaChatResponse
	if status != 200 || json.Unmarshal([]byte(b), &out) != nil {
		t.Fatalf("%d %s", status, b)
	}
	return out.Choices[0].Message.Content, out.Choices[0].Message.ToolCalls
}

// TestAPIMatchesTheV1Path: on a real model at temperature 0, the /api routes
// give the tokens the /v1 routes give for the same request, streamed and
// whole; a tool call and a JSON answer are the same; show, tags and ps
// describe the model; keep_alive 0 unloads it.
func TestAPIMatchesTheV1Path(t *testing.T) {
	e, lm, c := loadedEngine(t, parityChatModel, "qwen3", LoadOptions{})
	const ask = `[{"role":"user","content":"Name the planets of the solar system in order. /no_think"}]`
	const greedy = `"temperature":0,"repeat_penalty":1,"num_predict":32`
	// A prompt the memory cache holds and one it computes can part at a
	// near tie, so every compared arm runs after a first request of its
	// prompt has filled the cache.
	oaReply(t, c.url, `{"model":"qwen3","temperature":0,"max_tokens":1,"messages":`+ask+`}`)
	want, _ := oaReply(t, c.url, `{"model":"qwen3","temperature":0,"max_tokens":32,"messages":`+ask+`}`)
	t.Logf("/v1: %q", want)
	for _, stream := range []bool{false, true} {
		got, _, last := apiReply(t, c.url, "/api/chat", fmt.Sprintf(`{"model":"qwen3","stream":%v,"options":{%s},"messages":%s}`, stream, greedy, ask))
		if got != want {
			t.Errorf("/api/chat stream=%v: %q, want /v1's %q", stream, got, want)
		}
		if last["eval_count"] != 32.0 || last["done_reason"] != "length" {
			t.Errorf("/api/chat stream=%v: last line %v", stream, last)
		}
		gen, _, _ := apiReply(t, c.url, "/api/generate", fmt.Sprintf(`{"model":"qwen3","stream":%v,"options":{%s},"prompt":"Name the planets of the solar system in order. /no_think"}`, stream, greedy))
		if gen != want {
			t.Errorf("/api/generate stream=%v: %q, want /v1's %q", stream, gen, want)
		}
	}
	postRaw(t, c.url+"/v1/completions", `{"model":"qwen3","temperature":0,"max_tokens":1,"prompt":"The capital of France is"}`)
	status, b := postRaw(t, c.url+"/v1/completions", `{"model":"qwen3","temperature":0,"max_tokens":16,"prompt":"The capital of France is"}`)
	var oc struct {
		Choices []struct{ Text string } `json:"choices"`
	}
	if status != 200 || json.Unmarshal([]byte(b), &oc) != nil {
		t.Fatalf("%d %s", status, b)
	}
	raw, _, _ := apiReply(t, c.url, "/api/generate", `{"model":"qwen3","raw":true,"stream":false,"options":{"temperature":0,"repeat_penalty":1,"num_predict":16},"prompt":"The capital of France is"}`)
	if raw != oc.Choices[0].Text {
		t.Errorf("raw /api/generate: %q, want /v1/completions' %q", raw, oc.Choices[0].Text)
	}

	weather := `[{"role":"user","content":"What is the weather in Paris right now? /no_think"}]`
	oaReply(t, c.url, `{"model":"qwen3","temperature":0,"max_tokens":1,"tools":`+forcedTools+`,"messages":`+weather+`}`)
	oaText, oaCalls := oaReply(t, c.url, `{"model":"qwen3","temperature":0,"max_tokens":256,"tools":`+forcedTools+`,"messages":`+weather+`}`)
	for _, stream := range []bool{false, true} {
		text, calls, _ := apiReply(t, c.url, "/api/chat", fmt.Sprintf(`{"model":"qwen3","stream":%v,"options":{"temperature":0,"repeat_penalty":1,"num_predict":256},"tools":%s,"messages":%s}`, stream, forcedTools, weather))
		if len(calls) == 0 || len(calls) != len(oaCalls) {
			t.Fatalf("stream=%v: calls %+v (text %q), /v1 called %+v (text %q)", stream, calls, text, oaCalls, oaText)
		}
		for i, call := range calls {
			var a, b any
			json.Unmarshal(call.Function.Arguments, &a)
			json.Unmarshal([]byte(oaCalls[i].Function.Arguments), &b)
			if call.Function.Name != oaCalls[i].Function.Name || fmt.Sprint(a) != fmt.Sprint(b) {
				t.Errorf("stream=%v: call %d is %s %s, /v1's %s %s", stream, i, call.Function.Name, call.Function.Arguments,
					oaCalls[i].Function.Name, oaCalls[i].Function.Arguments)
			}
		}
		t.Logf("stream=%v: %s(%s)", stream, calls[0].Function.Name, calls[0].Function.Arguments)
	}

	colors := `[{"role":"user","content":"Give the colour of the sky as JSON with a key city and a key colour. /no_think"}]`
	schema := `{"type":"object","properties":{"city":{"type":"string"},"colour":{"type":"string"}},"required":["city","colour"]}`
	for format, rf := range map[string]string{
		`"json"`: `{"type":"json_object"}`,
		schema:   `{"type":"json_schema","json_schema":{"name":"x","schema":` + schema + `}}`,
	} {
		oaReply(t, c.url, `{"model":"qwen3","temperature":0,"max_tokens":1,"messages":`+colors+`}`)
		v1, _ := oaReply(t, c.url, `{"model":"qwen3","temperature":0,"max_tokens":200,"response_format":`+rf+`,"messages":`+colors+`}`)
		got, _, _ := apiReply(t, c.url, "/api/chat", `{"model":"qwen3","stream":false,"format":`+format+`,"options":{"temperature":0,"repeat_penalty":1,"num_predict":200},"messages":`+colors+`}`)
		var obj map[string]any
		if err := json.Unmarshal([]byte(got), &obj); err != nil || got != v1 {
			t.Errorf("format %s: %q (%v), /v1's %q", format, got, err, v1)
		}
		if format == schema {
			if _, ok := obj["city"].(string); !ok {
				t.Errorf("format schema: %q has no city", got)
			}
		}
	}

	status, b = postRaw(t, c.url+"/api/show", `{"model":"qwen3"}`)
	var show apiShowResponse
	if status != 200 || json.Unmarshal([]byte(b), &show) != nil {
		t.Fatalf("show: %d %s", status, b)
	}
	tmpl, _ := lm.m.ChatTemplate("")
	if show.Template != tmpl || show.Details.QuantizationLevel == "" || show.Details.ParameterSize == "" ||
		!strings.Contains(strings.Join(show.Capabilities, ","), "tools") || !slices.Contains(show.Capabilities, "thinking") {
		t.Errorf("show: details %+v, capabilities %v, template %d bytes (the model's %d)", show.Details, show.Capabilities, len(show.Template), len(tmpl))
	}
	t.Logf("show: %+v %v\n%s", show.Details, show.Capabilities, show.Parameters)
	for _, path := range []string{"/api/tags", "/api/ps"} {
		resp, err := http.Get(c.url + path)
		if err != nil {
			t.Fatal(err)
		}
		var list struct{ Models []apiModel }
		json.NewDecoder(resp.Body).Decode(&list)
		resp.Body.Close()
		if len(list.Models) != 1 || list.Models[0].Name != "qwen3" || list.Models[0].Size == 0 {
			t.Errorf("%s: %+v", path, list.Models)
		}
	}
	text, _, last := apiReply(t, c.url, "/api/generate", `{"model":"qwen3","keep_alive":0}`)
	if text != "" || last["done_reason"] != "unload" || len(e.Models()) != 0 {
		t.Errorf("keep_alive 0: %v, %d models still loaded", last, len(e.Models()))
	}
}

// TestAPIImageMatchesTheV1Path: a picture sent as base64 in a message's
// images, or generate's, reaches the tower: the answer is /v1's for the same
// picture, and differs from another picture's.
func TestAPIImageMatchesTheV1Path(t *testing.T) {
	_, _, c := loadedEngine(t, visionModel, "vlm", LoadOptions{})
	quad := testmodels.QuadAndDiscPNG(t)
	replyText(t, c.url, "/v1/chat/completions", oaImageBody(quad, "image/png", false))
	want := replyText(t, c.url, "/v1/chat/completions", oaImageBody(quad, "image/png", false))
	b64 := base64.StdEncoding.EncodeToString(quad)
	opts := `"options":{"temperature":0,"repeat_penalty":1,"num_predict":12}`
	chat, _, _ := apiReply(t, c.url, "/api/chat", fmt.Sprintf(`{"model":"vlm","stream":false,%s,"messages":[{"role":"user","content":%q,"images":[%q]}]}`, opts, askPicture, b64))
	gen, _, _ := apiReply(t, c.url, "/api/generate", fmt.Sprintf(`{"model":"vlm",%s,"prompt":%q,"images":[%q]}`, opts, askPicture, b64))
	t.Logf("/v1: %q /api/chat: %q /api/generate: %q", want, chat, gen)
	if chat != want || gen != want {
		t.Errorf("/api/chat %q and /api/generate %q, want /v1's %q", chat, gen, want)
	}
	red := base64.StdEncoding.EncodeToString(testPNG(t, 384, 384, color.NRGBA{R: 200, G: 30, B: 30, A: 255}))
	other, _, _ := apiReply(t, c.url, "/api/chat", fmt.Sprintf(`{"model":"vlm","stream":false,%s,"messages":[{"role":"user","content":%q,"images":[%q]}]}`, opts, askPicture, red))
	if other == chat {
		t.Errorf("two pictures answered alike, %q: the picture does not reach the model", other)
	}
}
