package server

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/jitllm/jitllm/engine"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// instructModel is a real instruct model: asked a short question, a greedy
// answer ends on its end-of-turn token after a few words. The tiny models the
// other gates load never sample an end-of-generation token (TinyStories is
// trained without one; the random fixtures put no weight on it).
const instructModel = "SmolLM2-360M-Instruct-Q8_0.jlm"

// ignoreEOSMax is the generate length the ignore_eos gates ask for, well past
// where the instruct model's answer ends.
const ignoreEOSMax = 48

const ignoreEOSQuestion = "What is the capital of France?"

// oaEnding is the part of an OpenAI completion the ignore_eos gates read.
type oaEnding struct {
	Choices []struct {
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *oaUsage `json:"usage"`
}

// postOA sends body to path on the server at base and returns the finish
// reason and the completion token count.
func postOA(t *testing.T, base, path, body string) (string, int) {
	t.Helper()
	resp, err := http.Post(base+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST %s: %v", path, err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != 200 {
		t.Fatalf("POST %s %s: %d %s", path, body, resp.StatusCode, b)
	}
	var out oaEnding
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("POST %s: %v in %s", path, err, b)
	}
	if len(out.Choices) != 1 || out.Choices[0].FinishReason == nil || out.Usage == nil {
		t.Fatalf("POST %s: no finish reason or usage in %s", path, b)
	}
	return *out.Choices[0].FinishReason, out.Usage.CompletionTokens
}

// wantEarlyThenFull is the gate's shape: the request without ignore_eos ends
// on an end-of-generation token before the limit, and the same request with
// it runs to exactly the limit.
func wantEarlyThenFull(t *testing.T, what string, run func(ignore bool) (string, int)) {
	t.Helper()
	reason, n := run(false)
	if reason != "stop" || n >= ignoreEOSMax || n == 0 {
		t.Fatalf("%s without ignore_eos: finish %q after %d of %d tokens; the gate needs a generate that ends "+
			"on an end-of-generation token first, or it cannot tell ignore_eos from max_tokens", what, reason, n, ignoreEOSMax)
	}
	reason2, n2 := run(true)
	if n2 != ignoreEOSMax || reason2 != "length" {
		t.Fatalf("%s with ignore_eos: finish %q after %d tokens, want \"length\" after exactly %d "+
			"(without it the same request stopped after %d)", what, reason2, n2, ignoreEOSMax, n)
	}
	t.Logf("%s: %d tokens without ignore_eos, %d with", what, n, n2)
}

// TestIgnoreEOSRunsToMaxTokens: `ignore_eos` (an extension field beyond the
// OpenAI API) on /v1/chat/completions, /v1/completions and the Connect
// GenerateRequest keeps a greedy generate going past the end-of-turn token
// it otherwise stops on, to exactly max_tokens.
func TestIgnoreEOSRunsToMaxTokens(t *testing.T) {
	_, lm, c := loadedEngine(t, instructModel, "inst", LoadOptions{})

	wantEarlyThenFull(t, "/v1/chat/completions", func(ignore bool) (string, int) {
		return postOA(t, c.url, "/v1/chat/completions", fmt.Sprintf(
			`{"model":"inst","messages":[{"role":"user","content":%q}],"max_tokens":%d,"temperature":0,"ignore_eos":%v}`,
			ignoreEOSQuestion, ignoreEOSMax, ignore))
	})

	// The legacy endpoint takes the same conversation as token ids, rendered
	// by the model's own template.
	conv, err := lm.m.ChatIDs([]model.ChatMessage{{Role: "user", Content: ignoreEOSQuestion}}, model.ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := json.Marshal(conv)
	if err != nil {
		t.Fatal(err)
	}
	wantEarlyThenFull(t, "/v1/completions", func(ignore bool) (string, int) {
		return postOA(t, c.url, "/v1/completions", fmt.Sprintf(
			`{"model":"inst","prompt":%s,"max_tokens":%d,"temperature":0,"ignore_eos":%v}`,
			prompt, ignoreEOSMax, ignore))
	})

	wantEarlyThenFull(t, "Connect Generate", func(ignore bool) (string, int) {
		r := complete(c, &v1.GenerateRequest{ModelId: "inst", Prompt: ids(conv...),
			MaxTokens: ignoreEOSMax, IgnoreEos: ignore})
		if r.err != nil {
			t.Fatal(r.err)
		}
		if int(r.finished.GetCompletionTokens()) != len(r.ids) {
			t.Fatalf("Connect: %d completion tokens reported, %d ids returned",
				r.finished.GetCompletionTokens(), len(r.ids))
		}
		return map[v1.FinishReason]string{
			v1.FinishReason_FINISH_REASON_EOS:        "stop",
			v1.FinishReason_FINISH_REASON_MAX_TOKENS: "length",
		}[r.finished.GetReason()], len(r.ids)
	})
}

// TestIgnoreEOSRunsToMaxTokensBatched is the same gate for a generate that
// runs as a row of its model's step loop (batch.go), which has its own stop
// test: the instruct model on the first GPU.
func TestIgnoreEOSRunsToMaxTokensBatched(t *testing.T) {
	path := modelPath(t, instructModel)
	e := New(admitConfig(Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 512}))
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "inst", DeviceIDs: []string{"gpu:0"}, Sessions: 1})
	if err != nil {
		t.Skipf("NO DEVICE: loading %s onto -devices gpu:0 failed (%v) -- this gate proved nothing", instructModel, err)
	}
	if lm.loop == nil {
		t.Fatal("a model loaded onto a device has no step loop")
	}
	requireWholeOnDevice(t, e, lm)
	c := serveEngine(t, e)
	conv, err := lm.m.ChatIDs([]model.ChatMessage{{Role: "user", Content: ignoreEOSQuestion}}, model.ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	wantEarlyThenFull(t, "a batched row", func(ignore bool) (string, int) {
		r := complete(c, &v1.GenerateRequest{ModelId: "inst", Prompt: ids(conv...),
			MaxTokens: ignoreEOSMax, IgnoreEos: ignore})
		if r.err != nil {
			t.Fatal(r.err)
		}
		if !r.started.GetBatched() {
			t.Fatal("the generate did not run as a row of the step loop")
		}
		return map[v1.FinishReason]string{
			v1.FinishReason_FINISH_REASON_EOS:        "stop",
			v1.FinishReason_FINISH_REASON_MAX_TOKENS: "length",
		}[r.finished.GetReason()], len(r.ids)
	})
}

// TestIgnoreEOSRunsToTheGrammarsEnd: ignore_eos under a grammar keeps the
// reply from ending while the grammar lets it go on, and ends it where the
// grammar can go no further. A grammar of letters runs to max_tokens where
// the same generate without ignore_eos ends early; a grammar of two words
// ends on one of them, with ignore_eos or without.
func TestIgnoreEOSRunsToTheGrammarsEnd(t *testing.T) {
	e, lm, c := loadedEngine(t, instructModel, "inst", LoadOptions{})
	conv, err := lm.m.ChatIDs([]model.ChatMessage{{Role: "user", Content: ignoreEOSQuestion}}, model.ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	run := func(grammar string, ignore bool) (string, *Finished) {
		var text strings.Builder
		var fin *Finished
		err := e.Generate(context.Background(), GenerateOptions{ModelID: "inst", Prompt: Prompt{Kind: PromptIDs, IDs: conv},
			MaxTokens: ignoreEOSMax, Sampling: &engine.Sampler{Temp: 0}, Grammar: grammar, IgnoreEOS: ignore},
			func(ev Event) error {
				switch ev.Kind {
				case EventToken:
					text.WriteString(ev.Token.Text)
				case EventFinished:
					fin = ev.Finished
				}
				return nil
			})
		if err != nil || fin == nil {
			t.Fatalf("grammar %q, ignore_eos %v: %v", grammar, ignore, err)
		}
		return text.String(), fin
	}
	letters := `root ::= [a-zA-Z ,.]+`
	early, f0 := run(letters, false)
	if f0.Reason != FinishEOS || f0.CompletionTokens >= ignoreEOSMax {
		t.Fatalf("letters without ignore_eos: %q, finish %v after %d tokens; the gate needs a reply that ends "+
			"before the limit", early, f0.Reason, f0.CompletionTokens)
	}
	long, f1 := run(letters, true)
	if f1.Reason != FinishMaxTokens || f1.CompletionTokens != ignoreEOSMax {
		t.Fatalf("letters with ignore_eos: %q, finish %v after %d tokens, want max_tokens after %d", long,
			f1.Reason, f1.CompletionTokens, ignoreEOSMax)
	}
	// /completion takes the grammar and ignore_eos together.
	prompt, err := json.Marshal(conv)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(c.url+"/completion", "application/json", strings.NewReader(fmt.Sprintf(
		`{"prompt":%s,"n_predict":%d,"temperature":0,"grammar":%q,"ignore_eos":true}`, prompt, ignoreEOSMax, letters)))
	if err != nil {
		t.Fatal(err)
	}
	b, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatal(err)
	}
	var out struct {
		Predicted int    `json:"tokens_predicted"`
		StopType  string `json:"stop_type"`
	}
	if err := json.Unmarshal(b, &out); err != nil || resp.StatusCode != 200 || out.Predicted != ignoreEOSMax ||
		out.StopType != "limit" {
		t.Fatalf("/completion, letters with ignore_eos: %d %s, want %d tokens to the limit", resp.StatusCode, b, ignoreEOSMax)
	}
	for _, ignore := range []bool{false, true} {
		txt, f := run(`root ::= "Paris" | "London"`, ignore)
		if (txt != "Paris" && txt != "London") || f.Reason != FinishEOS {
			t.Fatalf("two words, ignore_eos %v: %q, finish %v", ignore, txt, f.Reason)
		}
	}
	t.Logf("letters: %q in %d tokens, %d with ignore_eos", early, f0.CompletionTokens, f1.CompletionTokens)
}
