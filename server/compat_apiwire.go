package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"maps"
	"math"
	"math/rand/v2"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/grammar"
	"github.com/jitllm/jitllm/model"
)

// The /api wire format: a model's name, its messages or prompt and an options
// object in; newline-delimited JSON objects out, the last carrying done,
// done_reason and the durations in nanoseconds. Like the /v1 shims it is an
// adapter: every route builds the same GenerateOptions or EmbedOptions and
// calls the same Backend, and nothing here prefills, samples or detokenizes.
//
// A request that sets no option draws as the container states (the draw
// `jitllm run` makes); a container that states none draws with the format's
// documented defaults. Each option set replaces that draw's field.

type apiMessage struct {
	Role      string        `json:"role"`
	Content   string        `json:"content"`
	Images    []string      `json:"images,omitempty"`
	ToolCalls []apiToolCall `json:"tool_calls,omitempty"`
	ToolName  string        `json:"tool_name,omitempty"`
	Thinking  string        `json:"thinking,omitempty"`
}

type apiToolCall struct {
	Function apiCall `json:"function"`
}

// apiCall carries its arguments as a JSON object, not a string.
type apiCall struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

type apiChatRequest struct {
	Model    string       `json:"model"`
	Messages []apiMessage `json:"messages"`
	// Tools is the OpenAI-shaped list a chat template reads.
	Tools     json.RawMessage            `json:"tools"`
	Format    json.RawMessage            `json:"format"`
	Options   map[string]json.RawMessage `json:"options"`
	Stream    *bool                      `json:"stream"`
	KeepAlive json.RawMessage            `json:"keep_alive"`
	Think     any                        `json:"think"`
}

type apiGenerateRequest struct {
	Model     string                     `json:"model"`
	Prompt    string                     `json:"prompt"`
	Suffix    string                     `json:"suffix"`
	System    string                     `json:"system"`
	Template  string                     `json:"template"`
	Context   []int                      `json:"context"`
	Images    []string                   `json:"images"`
	Raw       bool                       `json:"raw"`
	Format    json.RawMessage            `json:"format"`
	Options   map[string]json.RawMessage `json:"options"`
	Stream    *bool                      `json:"stream"`
	KeepAlive json.RawMessage            `json:"keep_alive"`
	Think     any                        `json:"think"`
}

// apiStats is a finished reply's counts and durations, in nanoseconds.
type apiStats struct {
	TotalDuration      int64 `json:"total_duration"`
	LoadDuration       int64 `json:"load_duration"`
	PromptEvalCount    int   `json:"prompt_eval_count"`
	PromptEvalDuration int64 `json:"prompt_eval_duration"`
	EvalCount          int   `json:"eval_count"`
	EvalDuration       int64 `json:"eval_duration"`
}

type apiChatResponse struct {
	Model      string     `json:"model"`
	CreatedAt  string     `json:"created_at"`
	Message    apiMessage `json:"message"`
	Done       bool       `json:"done"`
	DoneReason string     `json:"done_reason,omitempty"`
	*apiStats
}

type apiGenerateResponse struct {
	Model      string `json:"model"`
	CreatedAt  string `json:"created_at"`
	Response   string `json:"response"`
	Thinking   string `json:"thinking,omitempty"`
	Done       bool   `json:"done"`
	DoneReason string `json:"done_reason,omitempty"`
	*apiStats
}

type apiEmbedRequest struct {
	Model      string                     `json:"model"`
	Input      json.RawMessage            `json:"input"`
	Truncate   *bool                      `json:"truncate"`
	Dimensions *int                       `json:"dimensions"`
	Options    map[string]json.RawMessage `json:"options"`
	KeepAlive  json.RawMessage            `json:"keep_alive"`
}

type apiEmbeddingsRequest struct {
	Model     string                     `json:"model"`
	Prompt    string                     `json:"prompt"`
	Options   map[string]json.RawMessage `json:"options"`
	KeepAlive json.RawMessage            `json:"keep_alive"`
}

// apiNamed is a request naming one model: show, pull and delete. name is
// the field's older spelling.
type apiNamed struct {
	Model   string `json:"model"`
	Name    string `json:"name"`
	Verbose bool   `json:"verbose"`
	Stream  *bool  `json:"stream"`
	// Insecure is pull's, about a registry this server does not reach.
	Insecure bool `json:"insecure"`
}

func (n apiNamed) model() string {
	if n.Model != "" {
		return n.Model
	}
	return n.Name
}

type apiCopyRequest struct {
	Source      string `json:"source"`
	Destination string `json:"destination"`
}

type apiDetails struct {
	ParentModel       string `json:"parent_model"`
	Format            string `json:"format"`
	Family            string `json:"family"`
	ParameterSize     string `json:"parameter_size"`
	QuantizationLevel string `json:"quantization_level"`
}

// apiModel is one entry of /api/tags and /api/ps.
type apiModel struct {
	Name       string     `json:"name"`
	Model      string     `json:"model"`
	ModifiedAt string     `json:"modified_at,omitempty"`
	Size       uint64     `json:"size"`
	Details    apiDetails `json:"details"`
	// ExpiresAt, SizeVRAM and ContextLength are /api/ps's.
	ExpiresAt     string  `json:"expires_at,omitempty"`
	SizeVRAM      *uint64 `json:"size_vram,omitempty"`
	ContextLength int     `json:"context_length,omitempty"`
}

type apiShowResponse struct {
	Modelfile    string         `json:"modelfile"`
	Parameters   string         `json:"parameters,omitempty"`
	Template     string         `json:"template,omitempty"`
	Details      apiDetails     `json:"details"`
	ModelInfo    map[string]any `json:"model_info"`
	Capabilities []string       `json:"capabilities"`
	ModifiedAt   string         `json:"modified_at"`
}

func apiFail(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func apiFailErr(w http.ResponseWriter, err error) {
	status, _ := errClass(w, err)
	if errors.Is(err, ErrInUse) || errors.Is(err, ErrExists) {
		status = http.StatusConflict
	}
	apiFail(w, status, err.Error())
}

// apiBindFail answers a model the request could not be bound to, as
// oaBindFail does.
func apiBindFail(w http.ResponseWriter, err error) {
	if bindByKind(err) {
		apiFailErr(w, err)
		return
	}
	apiFail(w, http.StatusNotFound, err.Error())
}

func apiNow() string { return time.Now().UTC().Format(time.RFC3339Nano) }

// apiCard is the card of the model name names; a name ending ":latest"
// that names none names the model without it.
func (c *compat) apiCard(name string) (ModelCard, error) {
	card, err := c.b.ShowModel(name)
	if base, ok := strings.CutSuffix(name, ":latest"); ok && errors.Is(err, ErrNotFound) {
		return c.b.ShowModel(base)
	}
	return card, err
}

// ndjson is a stream of JSON objects, one a line, each flushed as it is
// written.
type ndjson struct {
	w  http.ResponseWriter
	rc *http.ResponseController
}

func newNDJSON(w http.ResponseWriter) *ndjson {
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	n := &ndjson{w: w, rc: http.NewResponseController(w)}
	n.rc.Flush()
	return n
}

func (n *ndjson) send(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := n.w.Write(append(b, '\n')); err != nil {
		return err
	}
	n.rc.Flush()
	return nil
}

// fail is the only way to report a failure once the status line is out.
func (n *ndjson) fail(err error) { n.send(map[string]string{"error": err.Error()}) }

// apiKeep reads keep_alive: a duration string ("5m", "0") or a number of
// seconds; negative keeps the model loaded. set is false where the request
// carries none, which leaves the model as the server keeps it.
func apiKeep(raw json.RawMessage) (d time.Duration, set bool, err error) {
	if len(raw) == 0 || string(raw) == "null" {
		return 0, false, nil
	}
	var secs float64
	if json.Unmarshal(raw, &secs) == nil {
		return time.Duration(secs * float64(time.Second)), true, nil
	}
	var s string
	if json.Unmarshal(raw, &s) != nil {
		return 0, false, fmt.Errorf("%w: keep_alive is a duration (\"5m\") or a number of seconds", ErrInvalid)
	}
	if s == "" {
		return 0, false, nil
	}
	if d, err := time.ParseDuration(s); err == nil {
		return d, true, nil
	}
	if secs, err := strconv.ParseFloat(s, 64); err == nil {
		return time.Duration(secs * float64(time.Second)), true, nil
	}
	return 0, false, fmt.Errorf("%w: keep_alive %q is not a duration (\"5m\") or a number of seconds", ErrInvalid, s)
}

// keepAlive is each model's keep_alive: when it unloads, by model id.
type keepAlive struct {
	mu sync.Mutex
	at map[string]keptModel
}

type keptModel struct {
	t     *time.Timer
	until time.Time
}

// set applies keep_alive d to model id: negative keeps it loaded, zero
// unloads it now, a duration unloads it that long from now. An unload a
// running request holds off is tried again a second later.
func (k *keepAlive) set(b Backend, id string, d time.Duration) {
	k.mu.Lock()
	defer k.mu.Unlock()
	if old, ok := k.at[id]; ok {
		old.t.Stop()
		delete(k.at, id)
	}
	if d < 0 {
		return
	}
	if k.at == nil {
		k.at = map[string]keptModel{}
	}
	var fire func()
	fire = func() {
		k.mu.Lock()
		defer k.mu.Unlock()
		err := b.Unload(id)
		if errors.Is(err, ErrInUse) {
			k.at[id] = keptModel{t: time.AfterFunc(time.Second, fire), until: time.Now().Add(time.Second)}
			return
		}
		delete(k.at, id)
	}
	k.at[id] = keptModel{t: time.AfterFunc(d, fire), until: time.Now().Add(d)}
}

// until is when model id unloads, false where nothing will unload it.
func (k *keepAlive) until(id string) (time.Time, bool) {
	k.mu.Lock()
	defer k.mu.Unlock()
	m, ok := k.at[id]
	return m.until, ok
}

// apiIgnored are the options about the server's own resources: a context
// size, a batch, cards and threads, memory mapping. Placement is the server's,
// so they are accepted and not read.
func apiIgnored() []string {
	return []string{"num_ctx", "num_batch", "num_gpu", "main_gpu", "num_thread", "num_keep", "use_mmap",
		"use_mlock", "numa", "low_vram", "f16_kv", "vocab_only", "logits_all", "embedding_only"}
}

// apiDefaults is the draw the format documents for a model that states none.
func apiDefaults() engine.Sampler {
	return engine.Sampler{Temp: 0.8, TopK: 40, TopP: 0.9, RepeatPen: 1.1, RepeatLastN: 64}
}

// apiDraw is the request's draw, token limit and stop strings: the options
// over the draw g states, or the format's defaults where g is nil. An option
// the sampler has no stage for is refused by name.
func apiDraw(g *jlm.Generation, opts map[string]json.RawMessage) (*engine.Sampler, int, []string, error) {
	s := apiDefaults()
	if g != nil {
		s = *engine.StatedSampler(*g, math.MaxInt32)
	}
	var f samplingFields
	maxTok, seeded, noWindow := 0, false, false
	var stop []string
	for _, k := range slices.Sorted(maps.Keys(opts)) {
		raw := opts[k]
		if string(raw) == "null" || slices.Contains(apiIgnored(), k) {
			continue
		}
		var x float64
		num := func() error {
			if err := json.Unmarshal(raw, &x); err != nil {
				return fmt.Errorf("%w: options.%s is not a number", ErrInvalid, k)
			}
			return nil
		}
		whole := func() (int, error) {
			if err := num(); err != nil {
				return 0, err
			}
			if x != math.Trunc(x) || math.Abs(x) > math.MaxInt32 {
				return 0, fmt.Errorf("%w: options.%s %v is not a whole number", ErrInvalid, k, x)
			}
			return int(x), nil
		}
		switch k {
		case "stop":
			if err := json.Unmarshal(raw, &stop); err != nil {
				return nil, 0, nil, fmt.Errorf("%w: options.stop is an array of strings", ErrInvalid)
			}
			continue
		case "penalize_newline":
			var on bool
			if json.Unmarshal(raw, &on) != nil || on {
				return nil, 0, nil, fmt.Errorf("%w: options.penalize_newline: this server's sampler has no newline penalty; send false or leave it out", ErrInvalid)
			}
			continue
		}
		var n int
		var err error
		switch k {
		case "top_k", "repeat_last_n", "mirostat", "num_predict", "seed":
			n, err = whole()
		default:
			err = num()
		}
		if err != nil {
			return nil, 0, nil, err
		}
		switch k {
		case "temperature":
			s.Temp, f.Temperature = x, &x
		case "top_p":
			s.TopP, f.TopP = x, &x
		case "min_p":
			s.MinP, f.MinP = x, &x
		case "typical_p":
			s.TypicalP, f.TypicalP = x, &x
		case "repeat_penalty":
			s.RepeatPen, f.RepetitionPenalty = x, &x
		case "presence_penalty":
			s.PresencePen, f.PresencePenalty = x, &x
		case "frequency_penalty":
			s.FreqPen, f.FrequencyPenalty = x, &x
		case "mirostat_tau":
			s.MirostatTau = x
		case "mirostat_eta":
			s.MirostatEta = x
		case "tfs_z":
			if x != 1 {
				return nil, 0, nil, fmt.Errorf("%w: options.tfs_z %v: this server's sampler has no tail-free stage; send 1 or leave it out", ErrInvalid, x)
			}
		case "top_k":
			if n < 0 {
				return nil, 0, nil, fmt.Errorf("%w: options.top_k %d is negative", ErrInvalid, n)
			}
			s.TopK = n
		case "repeat_last_n":
			switch {
			case n == 0:
				noWindow = true
			case n == -1:
				s.RepeatLastN = math.MaxInt32
			case n < -1:
				return nil, 0, nil, fmt.Errorf("%w: options.repeat_last_n %d: want -1 (the context), 0 (off) or more", ErrInvalid, n)
			default:
				s.RepeatLastN = n
			}
		case "mirostat":
			if n < 0 || n > 2 {
				return nil, 0, nil, fmt.Errorf("%w: options.mirostat %d: want 0, 1 or 2", ErrInvalid, n)
			}
			s.Mirostat = n
		case "num_predict":
			switch {
			case n == -1 || n == -2:
				maxTok = 0
			case n > 0:
				maxTok = n
			default:
				return nil, 0, nil, fmt.Errorf("%w: options.num_predict %d: want -1 (no limit), -2 (the context) or a positive count", ErrInvalid, n)
			}
		case "seed":
			s.Seed, seeded = int64(n), true
		default:
			return nil, 0, nil, fmt.Errorf("%w: options.%s is not an option this server's sampler has", ErrInvalid, k)
		}
	}
	if err := f.validate(); err != nil {
		return nil, 0, nil, fmt.Errorf("%w: options.%v", ErrInvalid, err)
	}
	if noWindow {
		s.RepeatPen, s.PresencePen, s.FreqPen = 1, 0, 0
	}
	if !seeded {
		s.Seed = rand.Int64()
	}
	return &s, maxTok, stop, nil
}

// apiFormat is format as a grammar: "json" any JSON object, an object a JSON
// Schema, absent or "" none.
func apiFormat(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		switch s {
		case "":
			return "", nil
		case "json":
			return grammar.JSONObject(), nil
		}
		return "", fmt.Errorf("%w: format %q: \"json\" or a JSON Schema object", ErrInvalid, s)
	}
	src, err := grammar.FromJSONSchema(raw)
	if err != nil {
		return "", fmt.Errorf("%w: format: %v", ErrInvalid, err)
	}
	return src, nil
}

// apiThink is think as the template's variables. The reply's reasoning
// comes back as thinking, apart from its answer.
func apiThink(think any) (model.TemplateVars, error) {
	v, err := thinkVar(think)
	if err != nil || v.name == "" {
		return nil, err
	}
	return model.TemplateVars{v.name: v.value}, nil
}

// thinkVar is think as the template variable it sets: true or false is
// enable_thinking, "high", "medium" or "low" reasoning_effort, nil none.
func thinkVar(think any) (templateVar, error) {
	switch v := think.(type) {
	case nil:
		return templateVar{}, nil
	case bool:
		return templateVar{"think", "enable_thinking", v}, nil
	case string:
		switch v {
		case "high", "medium", "low":
			return templateVar{"think", "reasoning_effort", v}, nil
		}
	}
	return templateVar{}, fmt.Errorf("%w: think is true, false, \"high\", \"medium\" or \"low\", not %s", ErrInvalid, varText(think))
}

// apiImage decodes one base64 picture (a data: URL is taken too).
func (c *compat) apiImage(ps *pictures, part, data string) error {
	return ps.add(part, func() (image.Image, error) {
		if _, ok := cutPrefixFold(strings.TrimSpace(data), "data:"); ok {
			return ps.p.decodeDataURL(data)
		}
		return ps.p.decodeBase64Image(data, "")
	})
}

// apiCalls are calls as the format writes them: arguments an object.
func apiCalls(calls []model.ToolCall) []apiToolCall {
	out := make([]apiToolCall, len(calls))
	for i, tc := range calls {
		args := json.RawMessage(tc.Arguments)
		if !json.Valid(args) {
			args = json.RawMessage("{}")
		}
		out[i] = apiToolCall{Function: apiCall{Name: tc.Name, Arguments: args}}
	}
	return out
}

func apiDoneReason(r FinishReason) string {
	if r == FinishMaxTokens {
		return "length"
	}
	return "stop"
}

// apiTurn is one chat or generate request, bound and ready to run.
type apiTurn struct {
	o      GenerateOptions
	model  string
	id     string
	stream bool
	start  time.Time
	load   time.Duration
	tools  []byte
	keep   time.Duration
	kept   bool
	// frame is one line of the reply: text, reasoning and calls, or the end
	// with fin.
	frame func(text, think string, calls []model.ToolCall, fin *Finished, stats *apiStats) any
}

// bind loads the turn's model (load_duration) and applies keep_alive once
// the reply is out.
func (c *compat) bind(w http.ResponseWriter, t *apiTurn) bool {
	t0 := time.Now()
	if err := c.b.BindTarget(&t.o, "", t.id); err != nil {
		apiBindFail(w, err)
		return false
	}
	t.load = time.Since(t0)
	t.o.ModelName = t.model
	return true
}

func (c *compat) keepAfter(t *apiTurn) {
	if t.kept {
		c.keep.set(c.b, t.o.ModelID, t.keep)
	}
}

// run generates t and writes the reply, streamed or whole.
func (c *compat) run(w http.ResponseWriter, r *http.Request, t *apiTurn) {
	if !c.bind(w, t) {
		return
	}
	defer c.keepAfter(t)
	tt := newToolText(t.tools)
	stats := func(fin *Finished) *apiStats {
		return &apiStats{TotalDuration: time.Since(t.start).Nanoseconds(), LoadDuration: t.load.Nanoseconds(),
			PromptEvalCount: fin.PromptTokens, PromptEvalDuration: fin.Prefill.Nanoseconds(),
			EvalCount: fin.CompletionTokens, EvalDuration: fin.Decode.Nanoseconds()}
	}
	if !t.stream {
		var text, think strings.Builder
		var fin *Finished
		err := c.b.Generate(r.Context(), t.o, func(ev Event) error {
			switch ev.Kind {
			case EventStarted:
				tt.start(ev.Started)
			case EventToken:
				tt.push(ev.Token)
				text.WriteString(ev.Token.Text)
				think.WriteString(ev.Token.Think)
			case EventFinished:
				fin = ev.Finished
			}
			return nil
		})
		if err != nil {
			apiFailErr(w, err)
			return
		}
		if fin == nil {
			apiFail(w, http.StatusInternalServerError, "the generate finished without a finished event")
			return
		}
		txt := text.String()
		if _, _, content := tt.finish(fin.StopMatched); len(tt.calls) > 0 || tt.generic() {
			txt = content
		}
		writeJSON(w, http.StatusOK, t.frame(txt, think.String(), tt.calls, fin, stats(fin)))
		return
	}
	if err := admits(c.b, t.o); err != nil {
		apiFailErr(w, err)
		return
	}
	nd := newNDJSON(w)
	var fin *Finished
	gerr := c.b.Generate(r.Context(), t.o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			tt.start(ev.Started)
		case EventToken:
			txt, calls := tt.push(ev.Token)
			if txt == "" && ev.Token.Think == "" && len(calls) == 0 {
				return nil
			}
			return nd.send(t.frame(txt, ev.Token.Think, calls, nil, nil))
		case EventFinished:
			fin = ev.Finished
		}
		return nil
	})
	if gerr != nil {
		nd.fail(gerr)
		return
	}
	if fin == nil {
		nd.fail(errors.New("the generate finished without a finished event"))
		return
	}
	if tail, calls, _ := tt.finish(fin.StopMatched); tail != "" || len(calls) > 0 {
		nd.send(t.frame(tail, "", calls, nil, nil))
	}
	nd.send(t.frame("", "", nil, fin, stats(fin)))
}

// turn is what chat and generate share before their prompts: the model's
// card, keep_alive, the draw and the format.
func (c *compat) turn(w http.ResponseWriter, name string, stream *bool, keep, format json.RawMessage,
	opts map[string]json.RawMessage) (*apiTurn, ModelCard, bool) {
	t := &apiTurn{model: name, start: time.Now(), stream: stream == nil || *stream}
	// The options are refused before the model is looked up, by what they
	// are; the draw itself is the card's.
	if _, _, _, err := apiDraw(nil, opts); err != nil {
		apiFailErr(w, err)
		return nil, ModelCard{}, false
	}
	card, err := c.apiCard(name)
	if err != nil {
		apiBindFail(w, err)
		return nil, card, false
	}
	t.id = card.Name
	if t.keep, t.kept, err = apiKeep(keep); err != nil {
		apiFailErr(w, err)
		return nil, card, false
	}
	if t.o.Sampling, t.o.MaxTokens, t.o.Stop, err = apiDraw(card.Generation, opts); err != nil {
		apiFailErr(w, err)
		return nil, card, false
	}
	if t.o.Grammar, err = apiFormat(format); err != nil {
		apiFailErr(w, err)
		return nil, card, false
	}
	return t, card, true
}

func (c *compat) apiChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		apiFail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req apiChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	vars, err := apiThink(req.Think)
	if err != nil {
		apiFailErr(w, err)
		return
	}
	t, _, ok := c.turn(w, req.Model, req.Stream, req.KeepAlive, req.Format, req.Options)
	if !ok {
		return
	}
	t.frame = func(text, think string, calls []model.ToolCall, fin *Finished, st *apiStats) any {
		out := apiChatResponse{Model: req.Model, CreatedAt: apiNow(),
			Message: apiMessage{Role: "assistant", Content: text, Thinking: think}, apiStats: st}
		if len(calls) > 0 {
			out.Message.ToolCalls = apiCalls(calls)
		}
		if fin != nil {
			out.Done, out.DoneReason = true, apiDoneReason(fin.Reason)
		}
		return out
	}
	if len(req.Messages) == 0 {
		c.loadOnly(w, t)
		return
	}
	chat := &ChatInput{AddGenerationPrompt: true, Vars: vars}
	pics := newPictures(c.img)
	for i, m := range req.Messages {
		cm := chatMessage(m.Role, m.Content)
		for j, data := range m.Images {
			if err := c.apiImage(pics, fmt.Sprintf("messages[%d].images[%d]", i, j), data); err != nil {
				apiFail(w, http.StatusBadRequest, err.Error())
				return
			}
		}
		cm.Images, cm.Name = len(m.Images), m.ToolName
		for _, tc := range m.ToolCalls {
			args := string(tc.Function.Arguments)
			if args == "" || args == "null" {
				args = "{}"
			}
			cm.ToolCalls = append(cm.ToolCalls, model.ToolCall{Name: tc.Function.Name, Arguments: args})
		}
		chat.Messages = append(chat.Messages, cm)
	}
	chat.Images = pics.imgs
	tools, err := oaTools(req.Tools, nil)
	if err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	chat.Tools, t.tools = tools, tools
	t.o.Prompt, t.o.Reasoning = Prompt{Kind: PromptChat, Chat: chat}, true
	c.run(w, r, t)
}

func (c *compat) apiGenerate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		apiFail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req apiGenerateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	var refuse string
	switch {
	case req.Template != "":
		refuse = "template: this server renders the model's own chat template and runs no template a request carries; leave it out, or send raw with the prompt rendered"
	case req.Suffix != "":
		refuse = "suffix: fill-in-the-middle is /infill's, on a model with its tokens"
	case len(req.Context) > 0:
		refuse = "context: this server does not continue a list of token ids; send the conversation to /api/chat"
	case req.Raw && (req.System != "" || len(req.Images) > 0):
		refuse = "raw takes the prompt as it is: a system prompt or pictures need the model's template; leave raw out"
	}
	if refuse != "" {
		apiFail(w, http.StatusBadRequest, refuse)
		return
	}
	vars, err := apiThink(req.Think)
	if err != nil {
		apiFailErr(w, err)
		return
	}
	if vars != nil && req.Raw {
		apiFail(w, http.StatusBadRequest, "think reaches the model's template, and raw takes the prompt as it is; leave one out")
		return
	}
	t, card, ok := c.turn(w, req.Model, req.Stream, req.KeepAlive, req.Format, req.Options)
	if !ok {
		return
	}
	t.frame = func(text, think string, _ []model.ToolCall, fin *Finished, st *apiStats) any {
		out := apiGenerateResponse{Model: req.Model, CreatedAt: apiNow(), Response: text, Thinking: think,
			apiStats: st}
		if fin != nil {
			out.Done, out.DoneReason = true, apiDoneReason(fin.Reason)
		}
		return out
	}
	if req.Prompt == "" && len(req.Images) == 0 {
		c.loadOnly(w, t)
		return
	}
	switch {
	case req.Raw:
		t.o.Prompt = Prompt{Kind: PromptText, Text: req.Prompt}
	case card.Template == "":
		// A model with no template is prompted with the text as it is, as
		// the format's own default template ({{ .Prompt }}) does.
		if req.System != "" || len(req.Images) > 0 {
			apiFail(w, http.StatusBadRequest, fmt.Sprintf("model %q carries no chat template to place a system prompt or pictures in", req.Model))
			return
		}
		t.o.Prompt = Prompt{Kind: PromptText, Text: req.Prompt}
	default:
		pics := newPictures(c.img)
		for j, data := range req.Images {
			if err := c.apiImage(pics, fmt.Sprintf("images[%d]", j), data); err != nil {
				apiFail(w, http.StatusBadRequest, err.Error())
				return
			}
		}
		cm := chatMessage("user", req.Prompt)
		cm.Images = len(req.Images)
		chat := &ChatInput{AddGenerationPrompt: true, Messages: []model.ChatMessage{cm}, Images: pics.imgs, Vars: vars}
		if req.System != "" {
			chat.System, chat.HasSystem = req.System, true
		}
		t.o.Prompt, t.o.Reasoning = Prompt{Kind: PromptChat, Chat: chat}, true
	}
	c.run(w, r, t)
}

// loadOnly answers a request with nothing to generate: it loads the model,
// or with keep_alive 0 unloads it, done_reason load or unload.
func (c *compat) loadOnly(w http.ResponseWriter, t *apiTurn) {
	reason := "load"
	if t.kept && t.keep == 0 {
		reason = "unload"
		if err := c.b.Unload(t.id); errors.Is(err, ErrInUse) {
			c.keep.set(c.b, t.id, 0)
		} else if err != nil && !errors.Is(err, ErrNotFound) {
			apiFailErr(w, err)
			return
		}
	} else {
		if !c.bind(w, t) {
			return
		}
		c.keepAfter(t)
	}
	out := t.frame("", "", nil, &Finished{}, nil)
	switch f := out.(type) {
	case apiChatResponse:
		f.DoneReason = reason
		out = f
	case apiGenerateResponse:
		f.DoneReason = reason
		out = f
	}
	writeJSON(w, http.StatusOK, out)
}

// apiParams is the parameter text of a stated draw, one "name value" a line.
func apiParams(g *jlm.Generation) string {
	if g == nil {
		return ""
	}
	temp := 0.0
	if g.DoSample {
		temp = g.Temperature
	}
	var b strings.Builder
	for _, p := range []apiParamsRow{{"temperature", temp}, {"top_k", float64(g.TopK)}, {"top_p", g.TopP}, {"min_p", g.MinP},
		{"typical_p", g.TypicalP}, {"repeat_penalty", g.RepetitionPenalty}} {
		fmt.Fprintf(&b, "%-15s%s\n", p.k, strconv.FormatFloat(p.v, 'g', -1, 64))
	}
	return strings.TrimSuffix(b.String(), "\n")
}

type apiParamsRow struct {
	k string
	v float64
}

// apiSize is a parameter count as the format writes it: "1.2B", "596M".
func apiSize(n uint64) string {
	switch {
	case n >= 1e9:
		return fmt.Sprintf("%.1fB", float64(n)/1e9)
	case n >= 1e6:
		return fmt.Sprintf("%.0fM", float64(n)/1e6)
	case n >= 1e3:
		return fmt.Sprintf("%.0fK", float64(n)/1e3)
	}
	return strconv.FormatUint(n, 10)
}

func apiDetailsOf(card ModelCard) apiDetails {
	return apiDetails{Format: "jlm", ParameterSize: apiSize(card.Params), QuantizationLevel: card.Quant}
}

// apiCaps are the card's capabilities in the format's words. Its think takes
// true or false and a level alike, so a template reading either thinking
// variable is "thinking", once, and "images" is the format's "vision".
func apiCaps(card ModelCard) []string {
	out := []string{}
	for _, c := range card.Capabilities {
		switch c {
		case "completion", "tools":
			out = append(out, c)
		case "images":
			out = append(out, "vision")
		case "embeddings":
			out = append(out, "embedding")
		case "thinking", "reasoning_effort":
			if !slices.Contains(out, "thinking") {
				out = append(out, "thinking")
			}
		}
	}
	return out
}

func (c *compat) apiTags(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		apiFail(w, http.StatusMethodNotAllowed, "GET only")
		return
	}
	out := apiTagsRow{Models: []apiModel{}}
	seen := map[string]bool{}
	for _, list := range [][]ModelSummary{c.b.ListLoaded(), c.b.ListAvailable()} {
		for _, m := range list {
			card, err := c.b.ShowModel(m.ID)
			if err != nil {
				continue
			}
			for _, name := range append([]string{m.ID}, card.Aliases...) {
				if seen[name] {
					continue
				}
				seen[name] = true
				out.Models = append(out.Models, apiModel{Name: name, Model: name,
					ModifiedAt: card.Modified.UTC().Format(time.RFC3339Nano), Size: card.Size, Details: apiDetailsOf(card)})
			}
		}
	}
	for _, m := range c.b.ListStored() {
		if !seen[m.Name] {
			seen[m.Name] = true
			out.Models = append(out.Models, apiModel{Name: m.Name, Model: m.Name, ModifiedAt: apiNow(), Size: m.Size,
				Details: apiDetails{Format: "gguf"}})
		}
	}
	writeJSON(w, http.StatusOK, out)
}

type apiTagsRow struct {
	Models []apiModel `json:"models"`
}

func (c *compat) apiPS(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		apiFail(w, http.StatusMethodNotAllowed, "GET only")
		return
	}
	out := apiTagsRow{Models: []apiModel{}}
	for _, m := range c.b.ListLoaded() {
		card, err := c.b.ShowModel(m.ID)
		if err != nil {
			continue
		}
		vram := card.DeviceBytes
		e := apiModel{Name: m.ID, Model: m.ID, Size: card.Size, Details: apiDetailsOf(card),
			SizeVRAM: &vram, ContextLength: m.MaxModelLen}
		if at, ok := c.keep.until(m.ID); ok {
			e.ExpiresAt = at.UTC().Format(time.RFC3339Nano)
		}
		out.Models = append(out.Models, e)
	}
	writeJSON(w, http.StatusOK, out)
}

func (c *compat) apiShow(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		apiFail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req apiNamed
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	card, err := c.apiCard(req.model())
	if err != nil {
		apiBindFail(w, err)
		return
	}
	params := apiParams(card.Generation)
	var mf strings.Builder
	fmt.Fprintf(&mf, "FROM %s\n", card.Path)
	if card.Template != "" {
		fmt.Fprintf(&mf, "TEMPLATE \"\"\"%s\"\"\"\n", card.Template)
	}
	for _, line := range strings.Split(params, "\n") {
		if k, v, ok := strings.Cut(line, " "); ok {
			fmt.Fprintf(&mf, "PARAMETER %s %s\n", k, strings.TrimSpace(v))
		}
	}
	info := map[string]any{
		"general.architecture":    "jitllm",
		"general.parameter_count": card.Params,
		"jitllm.context_length":   card.Context,
		"jitllm.embedding_length": card.Embedding,
		"jitllm.block_count":      card.Blocks,
		"jitllm.vocab_size":       card.Vocab,
	}
	writeJSON(w, http.StatusOK, apiShowResponse{Modelfile: mf.String(), Parameters: params, Template: card.Template,
		Details: apiDetailsOf(card), ModelInfo: info, Capabilities: apiCaps(card),
		ModifiedAt: card.Modified.UTC().Format(time.RFC3339Nano)})
}

// embedBind loads an embed request's model, for load_duration, into the
// turn whose keep_alive applies once the vectors are out.
func (c *compat) embedBind(w http.ResponseWriter, name string, keep json.RawMessage) (*apiTurn, bool) {
	t := &apiTurn{model: name}
	var err error
	if t.keep, t.kept, err = apiKeep(keep); err != nil {
		apiFailErr(w, err)
		return nil, false
	}
	card, err := c.apiCard(name)
	if err != nil {
		apiBindFail(w, err)
		return nil, false
	}
	t.id = card.Name
	return t, c.bind(w, t)
}

func (c *compat) apiEmbed(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		apiFail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	start := time.Now()
	var req apiEmbedRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	inputs, err := oaEmbedInputs(req.Input)
	if err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	dims := 0
	if req.Dimensions != nil {
		if *req.Dimensions < 1 {
			apiFail(w, http.StatusBadRequest, "dimensions must be at least 1")
			return
		}
		dims = *req.Dimensions
	}
	t, ok := c.embedBind(w, req.Model, req.KeepAlive)
	if !ok {
		return
	}
	defer c.keepAfter(t)
	res, err := c.b.Embed(r.Context(), EmbedOptions{Model: t.o.ModelID, Inputs: inputs, Dimensions: dims})
	if err != nil {
		apiFailErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, apiEmbedRow{req.Model, res.Vectors, time.Since(start).Nanoseconds(), t.load.Nanoseconds(), res.TotalTokens()})
}

type apiEmbedRow struct {
	Model           string      `json:"model"`
	Embeddings      [][]float32 `json:"embeddings"`
	TotalDuration   int64       `json:"total_duration"`
	LoadDuration    int64       `json:"load_duration"`
	PromptEvalCount int         `json:"prompt_eval_count"`
}

// apiEmbeddings is the older route: one prompt, its vector as the pooled
// row is, not normalised.
func (c *compat) apiEmbeddings(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		apiFail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req apiEmbeddingsRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.Prompt == "" {
		apiFail(w, http.StatusBadRequest, "prompt cannot be empty")
		return
	}
	t, ok := c.embedBind(w, req.Model, req.KeepAlive)
	if !ok {
		return
	}
	defer c.keepAfter(t)
	raw := -1
	res, err := c.b.Embed(r.Context(), EmbedOptions{Model: t.o.ModelID, Inputs: []Prompt{{Kind: PromptText, Text: req.Prompt}}, Normalize: &raw})
	if err != nil {
		apiFailErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string][]float32{"embedding": res.Vectors[0]})
}

func (c *compat) apiVersion(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"version": c.b.Version()})
}

// apiPull imports the model from the server's model stores, converted
// once; a model the server already has answers success. It downloads from
// no registry.
func (c *compat) apiPull(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		apiFail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req apiNamed
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := c.b.ImportModel(req.model()); err != nil && !errors.Is(err, ErrNotFound) {
		apiFailErr(w, err)
		return
	}
	if _, err := c.apiCard(req.model()); err != nil {
		if errors.Is(err, ErrNotFound) {
			apiFail(w, http.StatusNotFound, fmt.Sprintf("pull %q: %v; this server downloads from no registry: "+
				"convert the model into its models folder, or give it a model store that holds it", req.model(), err))
			return
		}
		apiFailErr(w, err)
		return
	}
	done := map[string]string{"status": "success"}
	if req.Stream != nil && !*req.Stream {
		writeJSON(w, http.StatusOK, done)
		return
	}
	newNDJSON(w).send(done)
}

func (c *compat) apiCopy(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		apiFail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req apiCopyRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.Source == "" || req.Destination == "" {
		apiFail(w, http.StatusBadRequest, "source and destination are required")
		return
	}
	card, err := c.apiCard(req.Source)
	if err != nil {
		apiBindFail(w, err)
		return
	}
	if err := c.b.AddAlias(card.Name, req.Destination); err != nil {
		apiFailErr(w, err)
		return
	}
	w.WriteHeader(http.StatusOK)
}

func (c *compat) apiDelete(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodDelete {
		apiFail(w, http.StatusMethodNotAllowed, "DELETE only")
		return
	}
	var req apiNamed
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		apiFail(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := c.b.RemoveModel(req.model()); err != nil {
		apiBindFail(w, err)
		return
	}
	w.WriteHeader(http.StatusOK)
}
