package server

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jitllm/jitllm/model"
)

// OpenAI-compatible HTTP.
//
// It is an adapter: every handler builds a GenerateOptions and calls
// Engine.Generate, the same path as the ConnectRPC InferenceService. Nothing
// here prefills, samples or detokenizes.

type oaMessage struct {
	Role string `json:"role"`
	// Content is `string | []{type,text}` in the real API. Both are accepted;
	// see oaContent.
	Content json.RawMessage `json:"content"`
	// An assistant turn's calls, and a "tool" turn's answer to one.
	ToolCalls  []oaToolCall `json:"tool_calls,omitempty"`
	ToolCallID string       `json:"tool_call_id,omitempty"`
	Name       string       `json:"name,omitempty"`
	// An assistant turn's reasoning, under either name the API's servers
	// give it.
	ReasoningContent string `json:"reasoning_content,omitempty"`
	Reasoning        string `json:"reasoning,omitempty"`
}

type oaToolCall struct {
	// Index is set on a streamed delta only, as the API does.
	Index    *int               `json:"index,omitempty"`
	ID       string             `json:"id"`
	Type     string             `json:"type"`
	Function oaToolCallFunction `json:"function"`
}

type oaToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type oaChatRequest struct {
	Model     string          `json:"model"`
	Messages  []oaMessage     `json:"messages"`
	MaxTokens *int            `json:"max_tokens"`
	Stream    bool            `json:"stream"`
	Stop      json.RawMessage `json:"stop"`
	User      string          `json:"user"`
	oaSampling
	// Tools is handed to the model's own chat template as `tools`, bytes
	// untouched so the schema keeps the key order the client wrote.
	// tool_choice "none" withholds them; "required" and a named function
	// hold the reply to a call in the model's own syntax (tools.go), and
	// parallel_tool_calls false to one call.
	Tools             json.RawMessage `json:"tools"`
	ToolChoice        json.RawMessage `json:"tool_choice"`
	ParallelToolCalls *bool           `json:"parallel_tool_calls"`

	// MaxCompletionTokens is the newer spelling; the OpenAI SDKs send it for
	// reasoning models and clients in the wild send either.
	MaxCompletionTokens *int `json:"max_completion_tokens"`

	// ReasoningEffort reaches the chat template as reasoning_effort, and
	// ChatTemplateKwargs, an object, as its variables (enable_thinking):
	// what a template reads of them sets how the model reasons.
	ReasoningEffort    string          `json:"reasoning_effort"`
	ChatTemplateKwargs json.RawMessage `json:"chat_template_kwargs"`

	// IgnoreEOS is an extension field beyond the OpenAI API: generate past an
	// end-of-generation token, up to max_tokens.
	IgnoreEOS bool `json:"ignore_eos"`

	// ---- jitllm extensions. Prefixed so they cannot collide with a future
	// OpenAI field, and ignored by any client that does not know them.
	JitllmSession string `json:"jitllm_session,omitempty"`
	// JitllmPriority is "high" or "normal" (Engine.prioritise).
	JitllmPriority string `json:"jitllm_priority,omitempty"`
	// JitllmSpeculate turns speculative decoding on or off for the request
	// (Speculation); absent takes the session's.
	JitllmSpeculate *bool `json:"jitllm_speculate,omitempty"`
	// JitllmDecodeGroups bounds the step loop's decode groups while the
	// request decodes (GenerateOptions.DecodeGroups).
	JitllmDecodeGroups int `json:"jitllm_decode_groups,omitempty"`
	// ResponseFormat is OpenAI's structured output: text, json_object or
	// json_schema (grammar.go).
	ResponseFormat json.RawMessage `json:"response_format"`
}

type oaCompletionRequest struct {
	Model     string          `json:"model"`
	Prompt    json.RawMessage `json:"prompt"`
	MaxTokens *int            `json:"max_tokens"`
	Stream    bool            `json:"stream"`
	Stop      json.RawMessage `json:"stop"`
	Echo      bool            `json:"echo"`
	IgnoreEOS bool            `json:"ignore_eos"`
	oaSampling

	JitllmSession string `json:"jitllm_session,omitempty"`
	// JitllmPriority is "high" or "normal" (Engine.prioritise).
	JitllmPriority string `json:"jitllm_priority,omitempty"`
	// JitllmSpeculate turns speculative decoding on or off for the request
	// (Speculation); absent takes the session's.
	JitllmSpeculate *bool `json:"jitllm_speculate,omitempty"`
	// JitllmDecodeGroups bounds the step loop's decode groups while the
	// request decodes (GenerateOptions.DecodeGroups).
	JitllmDecodeGroups int `json:"jitllm_decode_groups,omitempty"`
	// ResponseFormat is OpenAI's structured output: text, json_object or
	// json_schema (grammar.go).
	ResponseFormat json.RawMessage `json:"response_format"`
}

type oaUsage struct {
	PromptTokens        int                `json:"prompt_tokens"`
	CompletionTokens    int                `json:"completion_tokens"`
	TotalTokens         int                `json:"total_tokens"`
	PromptTokensDetails *oaPromptTokenInfo `json:"prompt_tokens_details,omitempty"`
}

// oaPromptTokenInfo is OpenAI's prompt_tokens_details: cached_tokens is how
// many prompt tokens the prompt store restored rather than computed.
type oaPromptTokenInfo struct {
	CachedTokens int `json:"cached_tokens"`
}

type oaChatChoice struct {
	Index        int             `json:"index"`
	Message      *oaOutMsg       `json:"message,omitempty"`
	Delta        *oaOutMsg       `json:"delta,omitempty"`
	FinishReason *string         `json:"finish_reason"`
	Logprobs     *oaChatLogprobs `json:"logprobs"`
}

type oaOutMsg struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
	// ReasoningContent is the reply's reasoning, apart from its answer.
	ReasoningContent string       `json:"reasoning_content,omitempty"`
	ToolCalls        []oaToolCall `json:"tool_calls,omitempty"`
}

type oaChatResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []oaChatChoice `json:"choices"`
	Usage   *oaUsage       `json:"usage,omitempty"`

	// Jitllm is the one field this shim adds: the queue wait and placement,
	// which an OpenAI response has nowhere else to carry. Clients that do not
	// know it ignore it.
	Jitllm *oaJitllmExtra `json:"jitllm,omitempty"`
}

type oaJitllmExtra struct {
	SessionID     string   `json:"session_id"`
	QueuedMillis  int64    `json:"queued_ms"`
	QueueDepth    int32    `json:"queue_depth_on_entry"`
	DeviceBlocks  int      `json:"device_blocks"`
	CPUBlocks     int      `json:"cpu_blocks"`
	DeviceIDs     []string `json:"device_ids,omitempty"`
	PrefillMillis int64    `json:"prefill_ms"`
	// RestoredTokens is how many prompt tokens came from the prompt store.
	RestoredTokens int `json:"restored_tokens"`
	// RestoreStop is "differs" or "released" where the restore ended short
	// of the sequence the session held, and RestorePartedAt the prompt
	// position the request parts from it.
	RestoreStop     string  `json:"restore_stop,omitempty"`
	RestorePartedAt int     `json:"restore_parted_at,omitempty"`
	DecodeMillis    int64   `json:"decode_ms"`
	TokensPerSec    float64 `json:"decode_tokens_per_second"`
	BytesPerToken   uint64  `json:"bytes_per_token"`
	// Seeds and PromptRestored are set for several choices: each choice's
	// seed, and how many prompt positions each restored rather than ran.
	Seeds          []int64 `json:"seeds,omitempty"`
	PromptRestored []int   `json:"prompt_restored,omitempty"`
}

type oaError struct {
	Error oaErrorBody `json:"error"`
}

type oaErrorBody struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code,omitempty"`
}

// oaContent accepts both content shapes the API has shipped: a bare string,
// and the content-part array every SDK sends. A shim that only took
// the string form rejects the default request of the official python client.
// The text parts are joined, and a file part of text is its text after a blank
// line (oaPartFile.text, a stored file read by files); each image_url part is
// returned in order with its index, for the caller to decode, and each video
// part (oaVideoOf) with its frames. A part the model cannot be shown (audio,
// a PDF) is refused by index rather than dropped, so a request never
// succeeds with the model having seen less than the client sent.
func oaContent(raw json.RawMessage, files storedFiles) (string, []oaImagePart, []oaVideoPart, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil, nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil, nil, nil
	}
	var parts []oaContentParts
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", nil, nil, fmt.Errorf("content must be a string or an array of content parts")
	}
	var b strings.Builder
	var imgs []oaImagePart
	var vids []oaVideoPart
	for i, p := range parts {
		switch p.Type {
		case "text", "":
			b.WriteString(p.Text)
		case "image_url":
			if p.ImageURL == nil || p.ImageURL.URL == "" {
				return "", nil, nil, fmt.Errorf("content[%d] is an image_url part with no image_url.url", i)
			}
			imgs = append(imgs, oaImagePart{index: i, url: p.ImageURL.URL})
		case "video":
			v, err := oaVideoOf(p.Video)
			if err != nil {
				return "", nil, nil, fmt.Errorf("content[%d] %v", i, err)
			}
			v.index = i
			vids = append(vids, v)
		case "file", "input_file":
			f := p.File
			if f == nil {
				f = &p.oaPartFile
			}
			text, err := f.text(files)
			if err != nil {
				return "", nil, nil, fmt.Errorf("content[%d] %v", i, err)
			}
			if b.Len() > 0 {
				b.WriteString("\n\n")
			}
			b.WriteString(text)
		case "input_audio":
			return "", nil, nil, fmt.Errorf("content[%d] is a %q part, which this server does not take", i, p.Type)
		}
	}
	return b.String(), imgs, vids, nil
}

type oaContentParts struct {
	Type     string             `json:"type"`
	Text     string             `json:"text"`
	ImageURL *oaContentImageURL `json:"image_url"`
	Video    json.RawMessage    `json:"video"`
	File     *oaPartFile        `json:"file"`
	oaPartFile
}

type oaContentImageURL struct {
	URL string `json:"url"`
}

// oaVideoPart is a video part of a message's content: its frames' picture
// URLs and their rate, 0 where the part states none.
type oaVideoPart struct {
	index int
	urls  []string
	fps   float64
}

// oaVideoOf is a video part's "video": a list of frame URLs, or an object of
// "frames", that list, and "fps", their rate -- the shape /v1/systemone
// takes a video in.
func oaVideoOf(raw json.RawMessage) (oaVideoPart, error) {
	var urls []string
	if err := json.Unmarshal(raw, &urls); err == nil && len(urls) > 0 {
		return oaVideoPart{urls: urls}, nil
	}
	var obj oaVideoOfObj
	if err := json.Unmarshal(raw, &obj); err != nil || len(obj.Frames) == 0 {
		return oaVideoPart{}, errors.New("is a video part whose video is no list of frame URLs or object of them")
	}
	v := oaVideoPart{urls: obj.Frames}
	if obj.FPS != nil {
		if !(*obj.FPS > 0) {
			return oaVideoPart{}, errors.New("is a video part whose fps is not a positive number of frames a second")
		}
		v.fps = *obj.FPS
	}
	return v, nil
}

type oaVideoOfObj struct {
	Frames []string `json:"frames"`
	FPS    *float64 `json:"fps"`
}

// storedFiles reads a file the Files API holds: its name and bytes.
type storedFiles func(id string) (string, []byte, error)

// oaPartFile is a file content part's file: chat's {"file": {...}}, or the
// responses API's fields on the part itself.
type oaPartFile struct {
	FileData string `json:"file_data"`
	FileID   string `json:"file_id"`
	Filename string `json:"filename"`
}

// text is the file's text after its file name and a blank line: file_data's
// bytes where its data URL's type is text (text/*, application/json), or the
// stored file's where they are.
func (f oaPartFile) text(files storedFiles) (string, error) {
	name, body := f.Filename, ""
	switch {
	case f.FileData != "":
		head, data, ok := strings.Cut(f.FileData, ",")
		if !ok || !strings.HasPrefix(head, "data:") || !strings.HasSuffix(head, ";base64") {
			return "", errors.New("file_data is not a base64 data URL")
		}
		mime, _, _ := strings.Cut(strings.TrimSuffix(strings.TrimPrefix(head, "data:"), ";base64"), ";")
		if !strings.HasPrefix(mime, "text/") && mime != "application/json" {
			return "", fmt.Errorf("is a %s file, and this server reads no PDF: send its text", mime)
		}
		raw, err := base64.StdEncoding.DecodeString(data)
		if err != nil {
			return "", fmt.Errorf("file_data is not base64: %v", err)
		}
		body = string(raw)
	case f.FileID != "":
		stored, raw, err := files(f.FileID)
		if err != nil {
			return "", fmt.Errorf("names file %q: %v", f.FileID, err)
		}
		if bytes.HasPrefix(raw, []byte("%PDF")) || !utf8.Valid(raw) {
			return "", fmt.Errorf("names file %q, which is not text, and this server reads no PDF: send its text", f.FileID)
		}
		if name == "" {
			name = stored
		}
		body = string(raw)
	default:
		return "", errors.New("is a file part with neither file_data nor file_id")
	}
	if name == "" {
		return body, nil
	}
	return name + "\n\n" + body, nil
}

// oaImagePart is an image_url part of a message's content.
type oaImagePart struct {
	index int
	url   string
}

// oaStop accepts `"x"` and `["x","y"]`, both of which the API allows.
func oaStop(raw json.RawMessage) []string {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var one string
	if err := json.Unmarshal(raw, &one); err == nil {
		if one == "" {
			return nil
		}
		return []string{one}
	}
	var many []string
	if err := json.Unmarshal(raw, &many); err == nil {
		return many
	}
	return nil
}

func (e *compat) openAIModels(w http.ResponseWriter, r *http.Request) {
	out := openAIModelsRow{Object: "list", Data: []openAIModelEntry{}}
	seen := map[string]bool{}
	add := func(m ModelSummary, id string) {
		if id == "" || seen[id] {
			return
		}
		seen[id] = true
		var created int64
		if m.Loaded {
			created = m.LoadedAt.Unix()
		}
		out.Data = append(out.Data, openAIModelEntry{ID: id, Object: "model", Created: created, OwnedBy: "jitllm",
			MaxModelLen: m.MaxModelLen, Loaded: m.Loaded, Aliases: m.Aliases})
	}
	for _, list := range [][]ModelSummary{e.b.ListLoaded(), e.b.ListAvailable()} {
		for _, m := range list {
			add(m, m.ID)
			// The file name and the aliases name it too, so a client configured
			// with either rather than the generated id still resolves.
			add(m, m.Name)
			for _, a := range m.Aliases {
				add(m, a)
			}
		}
	}
	writeJSON(w, http.StatusOK, out)
}

type openAIModelsRow struct {
	Object string             `json:"object"`
	Data   []openAIModelEntry `json:"data"`
}

func (e *compat) openAIChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		oaFail(w, http.StatusMethodNotAllowed, "POST only", "invalid_request_error")
		return
	}
	var req oaChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	chat := &ChatInput{AddGenerationPrompt: true}
	pics := newPictures(e.img)
	frames := pics.videoFrames()
	var px int64
	for i, m := range req.Messages {
		c, imgs, vids, err := oaContent(m.Content, e.storedFile)
		if err != nil {
			oaFail(w, http.StatusBadRequest, fmt.Sprintf("messages[%d].%v", i, err), "invalid_request_error")
			return
		}
		for _, ip := range imgs {
			err := pics.add(fmt.Sprintf("messages[%d].content[%d].image_url", i, ip.index), func() (image.Image, error) {
				return pics.p.imageURL(r.Context(), ip.url)
			})
			if err != nil {
				oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
				return
			}
		}
		for _, vp := range vids {
			v, err := frames.readVideo(r.Context(), vp.urls, vp.fps, &px, func(j int) string {
				return fmt.Sprintf("messages[%d].content[%d].video[%d]", i, vp.index, j)
			})
			if err != nil {
				oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
				return
			}
			chat.Videos = append(chat.Videos, v)
		}
		cm := chatMessage(m.Role, c)
		cm.Images, cm.Videos = len(imgs), len(vids)
		cm.ToolCallID, cm.Name = m.ToolCallID, m.Name
		cm.Reasoning = cmp.Or(m.ReasoningContent, m.Reasoning)
		for _, tc := range m.ToolCalls {
			cm.ToolCalls = append(cm.ToolCalls, model.ToolCall{ID: tc.ID, Name: tc.Function.Name,
				Arguments: tc.Function.Arguments})
		}
		chat.Messages = append(chat.Messages, cm)
	}
	chat.Images = pics.imgs
	if t, err := oaTools(req.Tools, req.ToolChoice); err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	} else if chat.Tools = t; t != nil {
		if chat.ToolChoice, err = oaToolChoice(req.ToolChoice, req.ParallelToolCalls, toolNames(t)); err != nil {
			oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
			return
		}
	}
	sampling, err := req.sampler(req.JitllmSession)
	if err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	if chat.Vars, err = templateVars(req.ChatTemplateKwargs, "chat_template_kwargs",
		templateVar{"reasoning_effort", "reasoning_effort", req.ReasoningEffort}); err != nil {
		oaFailErr(w, err)
		return
	}
	maxTok := 0
	if req.MaxTokens != nil {
		maxTok = *req.MaxTokens
	} else if req.MaxCompletionTokens != nil {
		maxTok = *req.MaxCompletionTokens
	}
	lpr, err := oaChatLogprobsOf(req.Logprobs, req.TopLogprobs)
	if err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	seeds, err := oaChoiceSeeds(req.N, req.Seed)
	if err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	o := GenerateOptions{
		Prompt:       Prompt{Kind: PromptChat, Chat: chat},
		Reasoning:    true,
		MaxTokens:    maxTok,
		Stop:         oaStop(req.Stop),
		Sampling:     sampling,
		IgnoreEOS:    req.IgnoreEOS,
		Seeds:        seeds,
		Speculation:  oaSpeculation(req.JitllmSpeculate),
		Priority:     req.JitllmPriority,
		DecodeGroups: req.JitllmDecodeGroups,
	}
	if o.Grammar, err = oaResponseFormat(req.ResponseFormat); err != nil {
		oaFailErr(w, err)
		return
	}
	if o.LogitBias, err = req.logitBias(); err != nil {
		oaFailErr(w, err)
		return
	}
	lpr.apply(&o)
	if err := e.b.BindTarget(&o, req.JitllmSession, req.Model); err != nil {
		oaBindFail(w, err)
		return
	}
	e.runOpenAI(w, r, o, req.Model, req.Stream, true)
}

func (e *compat) openAICompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		oaFail(w, http.StatusMethodNotAllowed, "POST only", "invalid_request_error")
		return
	}
	var req oaCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	sampling, err := req.sampler(req.JitllmSession)
	if err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	// `prompt` is `string | []string | []int | [][]int`. A token-id prompt goes
	// through as ids, which this engine can take directly. A list of prompts
	// is one choice each, run one after another (runCompletions); a streamed
	// list is refused, since its chunks would interleave choices.
	var ps []Prompt
	var s string
	var ids []int32
	var many []string
	var manyIDs [][]int32
	switch {
	case json.Unmarshal(req.Prompt, &s) == nil:
		ps = []Prompt{{Kind: PromptText, Text: s}}
	case json.Unmarshal(req.Prompt, &ids) == nil:
		ps = []Prompt{{Kind: PromptIDs, IDs: ids}}
	case json.Unmarshal(req.Prompt, &many) == nil && len(many) > 0:
		for _, t := range many {
			ps = append(ps, Prompt{Kind: PromptText, Text: t})
		}
	case json.Unmarshal(req.Prompt, &manyIDs) == nil && len(manyIDs) > 0:
		for _, t := range manyIDs {
			ps = append(ps, Prompt{Kind: PromptIDs, IDs: t})
		}
	default:
		oaFail(w, http.StatusBadRequest, "prompt must be a string, an array of strings, or token ids", "invalid_request_error")
		return
	}
	maxTok := 0
	if req.MaxTokens != nil {
		maxTok = *req.MaxTokens
	}
	lpr, err := oaLegacyLogprobsOf(req.Logprobs, req.TopLogprobs)
	if err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	seeds, err := oaChoiceSeeds(req.N, req.Seed)
	if err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	o := GenerateOptions{
		Prompt:       ps[0],
		MaxTokens:    maxTok,
		Stop:         oaStop(req.Stop),
		Echo:         req.Echo,
		Sampling:     sampling,
		IgnoreEOS:    req.IgnoreEOS,
		Seeds:        seeds,
		Speculation:  oaSpeculation(req.JitllmSpeculate),
		Priority:     req.JitllmPriority,
		DecodeGroups: req.JitllmDecodeGroups,
	}
	if o.Grammar, err = oaResponseFormat(req.ResponseFormat); err != nil {
		oaFailErr(w, err)
		return
	}
	if o.LogitBias, err = req.logitBias(); err != nil {
		oaFailErr(w, err)
		return
	}
	lpr.apply(&o)
	if err := e.b.BindTarget(&o, req.JitllmSession, req.Model); err != nil {
		oaBindFail(w, err)
		return
	}
	e.runOpenAI(w, r, o, req.Model, req.Stream, false, ps...)
}

// oaChoice is one continuation's state while a response is built.
type oaChoice struct {
	tt *toolText
	// ncalls is how many tool calls the stream has sent: each streamed
	// call carries its index.
	ncalls int
	text   strings.Builder
	// think is the reply's reasoning, apart from text.
	think   strings.Builder
	started *Started
	fin     *Finished
	// The logprobs not yet sent: a streamed token whose text is held back
	// (a partial rune, a possible stop or tool call) sends its logprobs with
	// the next chunk that carries text, or with the last.
	pend   []oaLogprobContent
	legacy *oaLegacyLogprobs
	offset int
}

func (c *oaChoice) take(t *Token, lp bool) {
	if !lp || t.Logprob == nil {
		return
	}
	c.pend = append(c.pend, oaChatEntry(t.Logprob))
	c.legacy.add(t.Logprob, c.offset)
	c.offset += len(t.Logprob.Text)
}

// chatLogprobs hands over the pending entries in the chat shape.
func (c *oaChoice) chatLogprobs(lp bool) *oaChatLogprobs {
	if !lp {
		return nil
	}
	out := &oaChatLogprobs{Content: c.pend}
	if out.Content == nil {
		out.Content = []oaLogprobContent{}
	}
	c.pend = nil
	return out
}

// legacyLogprobs hands over the entries since the last call in the legacy
// shape: a streamed chunk carries its own tokens, a whole response all.
func (c *oaChoice) legacyLogprobs(lp bool) *oaLegacyLogprobs {
	if !lp {
		return nil
	}
	out := c.legacy
	c.legacy = &oaLegacyLogprobs{}
	return out
}

// runOpenAI is the one place a generate becomes an OpenAI response, streaming
// or not. Both entry points funnel through it so the two shapes cannot drift.
// Several choices (n) arrive as one generate whose events carry their index.
// A list of prompts (ps, more than one) runs one generate a prompt, one after
// another, each with a copy of the sampler so a seeded request draws the same
// text for a prompt wherever it sits in the list; prompt p's choices are
// p*n to p*n+n-1.
func (e *compat) runOpenAI(w http.ResponseWriter, r *http.Request, o GenerateOptions, modelName string, stream, chat bool, ps ...Prompt) {
	id := "chatcmpl-" + e.b.NextID("oa")
	object, deltaObject := "chat.completion", "chat.completion.chunk"
	if !chat {
		id = "cmpl-" + e.b.NextID("oa")
		object, deltaObject = "text_completion", "text_completion"
	}
	created := time.Now().Unix()
	lp := o.Logprobs

	var tools []byte
	if o.Prompt.Chat != nil {
		tools = o.Prompt.Chat.Tools
	}
	per := max(len(o.Seeds), 1)
	n := per * max(len(ps), 1)
	cs := make([]*oaChoice, n)
	for i := range cs {
		cs[i] = &oaChoice{tt: newToolText(tools), legacy: &oaLegacyLogprobs{}}
	}
	usage := func() *oaUsage {
		u := &oaUsage{}
		for i, c := range cs {
			if c.fin == nil {
				continue
			}
			// A prompt is counted once: every choice of it after the first
			// restored it rather than running it.
			if i%per == 0 {
				if u.PromptTokensDetails == nil {
					u.PromptTokensDetails = &oaPromptTokenInfo{}
				}
				u.PromptTokens += c.fin.PromptTokens
				u.PromptTokensDetails.CachedTokens += c.fin.Restored
			}
			u.CompletionTokens += c.fin.CompletionTokens
		}
		u.TotalTokens = u.PromptTokens + u.CompletionTokens
		return u
	}
	extra := func() *oaJitllmExtra {
		x := jitllmExtra(cs[0].started, cs[0].fin)
		if x != nil && len(o.Seeds) > 0 {
			x.Seeds = o.Seeds
			for _, c := range cs {
				if c.started != nil {
					x.PromptRestored = append(x.PromptRestored, c.started.Restored)
				}
			}
		}
		return x
	}
	choice := func(ev Event) *oaChoice {
		if ev.Choice < 0 || ev.Choice >= n {
			return cs[0]
		}
		return cs[ev.Choice]
	}
	generate := func(emit func(Event) error) error {
		if len(ps) <= 1 {
			return e.b.Generate(r.Context(), o, emit)
		}
		for p, pr := range ps {
			op := o
			op.Prompt = pr
			if o.Sampling != nil {
				sc := *o.Sampling
				op.Sampling = &sc
			}
			err := e.b.Generate(r.Context(), op, func(ev Event) error {
				ev.Choice += p * per
				return emit(ev)
			})
			if err != nil {
				return err
			}
		}
		return nil
	}

	if !stream {
		err := generate(func(ev Event) error {
			c := choice(ev)
			switch ev.Kind {
			case EventStarted:
				c.started = ev.Started
				c.tt.start(ev.Started)
			case EventToken:
				c.tt.push(ev.Token)
				c.text.WriteString(ev.Token.Text)
				c.think.WriteString(ev.Token.Think)
				c.take(ev.Token, lp)
			case EventFinished:
				c.fin = ev.Finished
			}
			return nil
		})
		if err != nil {
			oaFailErr(w, err)
			return
		}
		// A Backend that returned nil without a Finished event would nil-deref
		// below. It cannot happen with the engine, and a shim that panics on
		// an unexpected backend is a shim that takes the process out.
		for _, c := range cs {
			if c.fin == nil {
				oaFail(w, http.StatusInternalServerError,
					"the generate finished without a finished event", "server_error")
				return
			}
		}
		if !chat {
			// A legacy completion carries `text`, not a message: the two
			// response bodies are genuinely different shapes.
			out := legacyBody(id, object, created, modelName)
			for i, c := range cs {
				reason := oaFinish(c.fin.Reason)
				out.Choices = append(out.Choices, legacyChoice{Index: i, Text: c.text.String(),
					FinishReason: &reason, Logprobs: c.legacyLogprobs(lp)})
			}
			out.Usage, out.Jitllm = usage(), extra()
			writeJSON(w, http.StatusOK, out)
			return
		}
		resp := oaChatResponse{ID: id, Object: object, Created: created, Model: modelName}
		for i, c := range cs {
			reason := oaFinish(c.fin.Reason)
			msg := &oaOutMsg{Role: "assistant", Content: c.text.String(), ReasoningContent: c.think.String()}
			if _, _, content := c.tt.finish(c.fin.StopMatched); len(c.tt.calls) > 0 {
				reason = "tool_calls"
				msg.Content, msg.ToolCalls = content, e.oaCalls(c.tt.calls, false, 0)
			} else if c.tt.generic() {
				msg.Content = content
			}
			resp.Choices = append(resp.Choices, oaChatChoice{Index: i, Message: msg,
				FinishReason: &reason, Logprobs: c.chatLogprobs(lp)})
		}
		resp.Usage, resp.Jitllm = usage(), extra()
		writeJSON(w, http.StatusOK, resp)
		return
	}

	// ---- streaming: Server-Sent Events, `data: {...}` per chunk, terminated
	// by `data: [DONE]`. That terminator is OpenAI's and is NOT part of SSE;
	// clients written against the spec wait for it, so omitting it hangs them.
	if err := admits(e.b, o); err != nil {
		oaFailErr(w, err)
		return
	}
	sse, err := newSSE(w)
	if err != nil {
		oaFail(w, http.StatusInternalServerError, err.Error(), "server_error")
		return
	}
	chunk := func(ch oaChatChoice) error {
		return sse.send(oaChatResponse{
			ID: id, Object: deltaObject, Created: created, Model: modelName,
			Choices: []oaChatChoice{ch},
		})
	}
	// end is a choice's last chunks, sent when its Finished arrives so the
	// next choice's stream starts after it.
	end := func(i int, c *oaChoice) {
		reason := oaFinish(c.fin.Reason)
		if !chat {
			out := legacyBody(id, object, created, modelName)
			out.Choices = []legacyChoice{{Index: i, FinishReason: &reason, Logprobs: c.legacyLogprobs(lp)}}
			if n == 1 {
				out.Usage, out.Jitllm = usage(), extra()
			}
			sse.send(out)
			return
		}
		// What the tool holdback kept back goes out now: the calls, or the
		// text that turned out not to be one.
		tail, calls, _ := c.tt.finish(c.fin.StopMatched)
		if tail != "" {
			chunk(oaChatChoice{Index: i, Delta: &oaOutMsg{Content: tail}, Logprobs: c.chatLogprobs(lp)})
		}
		if len(calls) > 0 {
			chunk(oaChatChoice{Index: i, Delta: &oaOutMsg{ToolCalls: e.oaCalls(calls, true, c.ncalls)}})
			c.ncalls += len(calls)
		}
		if c.ncalls > 0 {
			reason = "tool_calls"
		}
		var lps *oaChatLogprobs
		if len(c.pend) > 0 {
			lps = c.chatLogprobs(lp)
		}
		last := oaChatResponse{
			ID: id, Object: deltaObject, Created: created, Model: modelName,
			Choices: []oaChatChoice{{Index: i, Delta: &oaOutMsg{}, FinishReason: &reason, Logprobs: lps}},
		}
		if n == 1 {
			last.Usage, last.Jitllm = usage(), extra()
		}
		sse.send(last)
	}
	gerr := generate(func(ev Event) error {
		c := choice(ev)
		i := ev.Choice
		switch ev.Kind {
		case EventStarted:
			c.started = ev.Started
			c.tt.start(ev.Started)
			if chat {
				// The first chunk carries the role and no content, which is
				// what the reference implementation emits and what several
				// clients key their state machine on.
				return chunk(oaChatChoice{Index: i, Delta: &oaOutMsg{Role: "assistant"}})
			}
		case EventToken:
			c.take(ev.Token, lp)
			if chat && ev.Token.Think != "" {
				if err := chunk(oaChatChoice{Index: i, Delta: &oaOutMsg{ReasoningContent: ev.Token.Think}}); err != nil {
					return err
				}
			}
			// A token with no text still goes to the tool reader: a control
			// token ([TOOL_CALLS], <｜tool▁sep｜>) is call markup.
			if ev.Token.Text == "" && (!chat || !c.tt.ids) {
				return nil
			}
			if chat {
				txt, calls := c.tt.push(ev.Token)
				if txt != "" {
					if err := chunk(oaChatChoice{Index: i, Delta: &oaOutMsg{Content: txt},
						Logprobs: c.chatLogprobs(lp)}); err != nil {
						return err
					}
				}
				if len(calls) == 0 {
					return nil
				}
				// A call goes out as soon as its markup closes.
				err := chunk(oaChatChoice{Index: i, Delta: &oaOutMsg{ToolCalls: e.oaCalls(calls, true, c.ncalls)}})
				c.ncalls += len(calls)
				return err
			}
			out := legacyBody(id, object, created, modelName)
			out.Choices = []legacyChoice{{Index: i, Text: ev.Token.Text, Logprobs: c.legacyLogprobs(lp)}}
			return sse.send(out)
		case EventFinished:
			c.fin = ev.Finished
			end(i, c)
		}
		return nil
	})
	if gerr != nil {
		// The stream is already open, so an error cannot become a status code.
		// SSE's own `event: error` frame is what a client can act on.
		sse.sendError(gerr)
		sse.done()
		return
	}
	for _, c := range cs {
		if c.fin == nil {
			sse.sendError(errors.New("the generate finished without a finished event"))
			sse.done()
			return
		}
	}
	// One choice's usage rode on its last chunk; several choices' usage,
	// once for the whole response, rides on a chunk of its own.
	switch {
	case n == 1:
	case chat:
		sse.send(oaChatResponse{
			ID: id, Object: deltaObject, Created: created, Model: modelName,
			Choices: []oaChatChoice{}, Usage: usage(), Jitllm: extra(),
		})
	default:
		out := legacyBody(id, object, created, modelName)
		out.Choices = []legacyChoice{}
		out.Usage, out.Jitllm = usage(), extra()
		sse.send(out)
	}
	sse.done()
}

// legacyChoice is /v1/completions' choice, which is NOT the chat one: it
// carries `text` rather than a message or a delta.
type legacyChoice struct {
	Index        int               `json:"index"`
	Text         string            `json:"text"`
	FinishReason *string           `json:"finish_reason"`
	Logprobs     *oaLegacyLogprobs `json:"logprobs"`
}

// legacyResponse is /v1/completions' body.
type legacyResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []legacyChoice `json:"choices"`
	Usage   *oaUsage       `json:"usage,omitempty"`
	Jitllm  *oaJitllmExtra `json:"jitllm,omitempty"`
}

func legacyBody(id, object string, created int64, modelName string) legacyResponse {
	return legacyResponse{ID: id, Object: object, Created: created, Model: modelName}
}

func jitllmExtra(s *Started, f *Finished) *oaJitllmExtra {
	if s == nil {
		return nil
	}
	x := &oaJitllmExtra{
		SessionID:      s.SessionID,
		QueuedMillis:   s.QueuedFor.Milliseconds(),
		QueueDepth:     s.QueueDepth,
		DeviceBlocks:   s.DeviceBlocks,
		CPUBlocks:      s.CPUBlocks,
		DeviceIDs:      s.DeviceIDs,
		PrefillMillis:  s.Prefill.Milliseconds(),
		RestoredTokens: s.Restored,
	}
	if f != nil {
		x.DecodeMillis = f.Decode.Milliseconds()
		x.TokensPerSec = f.TokensPerSecond
		x.BytesPerToken = f.BytesPerToken
		x.RestoreStop, x.RestorePartedAt = f.RestoreStop.String(), f.RestorePartedAt
	}
	return x
}

func oaFinish(r FinishReason) string {
	switch r {
	case FinishMaxTokens:
		return "length"
	case FinishStop, FinishEOS:
		return "stop"
	}
	// A cancelled generate has no value of its own in the API's vocabulary
	// (stop, length, content_filter, tool_calls), and the client that cancelled
	// it has gone and reads none; "stop" is the standard value a proxy or log
	// that does read it can parse.
	return "stop"
}

// BindTarget resolves the `model` field, or the jitllm_session extension, onto
// the engine's own ids. A session id wins: continuing a conversation is a
// stronger statement than naming a model.
// oaSpeculation is the jitllm_speculate extension as a request's
// speculation; nil when absent.
func oaSpeculation(on *bool) *Speculation {
	if on == nil {
		return nil
	}
	return &Speculation{Enabled: *on}
}

func (e *Engine) BindTarget(o *GenerateOptions, sessionID, modelName string) error {
	if sessionID != "" {
		if _, err := e.Session(sessionID); err != nil {
			return err
		}
		o.SessionID = sessionID
		o.Continue = false
		return nil
	}
	lm, err := e.resolveModel(modelName)
	if err != nil {
		return err
	}
	o.ModelID, o.ModelName = lm.id, modelName
	return nil
}

// oaBindFail answers a model or session the request could not be bound to: a
// 404 for one that is not there, and by its kind otherwise -- a disabled
// model is a 400, and a load on demand that failed is the server's.
func oaBindFail(w http.ResponseWriter, err error) {
	if bindByKind(err) {
		oaFailErr(w, err)
		return
	}
	oaFail(w, http.StatusNotFound, err.Error(), "invalid_request_error")
}

// bindByKind reports whether a bind failure carries its own status rather
// than "not found".
func bindByKind(err error) bool {
	var le *LoadError
	return errors.Is(err, ErrInvalid) || errors.As(err, &le)
}

func oaFail(w http.ResponseWriter, status int, msg, typ string) {
	writeJSON(w, status, oaError{Error: oaErrorBody{Message: msg, Type: typ}})
}

func oaFailErr(w http.ResponseWriter, err error) {
	status, typ := errClass(w, err)
	oaFail(w, status, err.Error(), typ)
}

// errClass is the HTTP status and error type an engine error answers with,
// for every API that reports one.
func errClass(w http.ResponseWriter, err error) (int, string) {
	status, typ := http.StatusInternalServerError, "server_error"
	switch {
	case errors.Is(err, ErrNotFound):
		status, typ = http.StatusNotFound, "invalid_request_error"
	case errors.Is(err, ErrInvalid):
		// A 5xx tells a client to retry the identical request.
		status, typ = http.StatusBadRequest, "invalid_request_error"
	case errors.Is(err, ErrQueueTimeout):
		// 429, because retrying is correct: the session was queued behind
		// another on the same device, never refused.
		status, typ = http.StatusTooManyRequests, "rate_limit_error"
	case errors.Is(err, ErrOverloaded):
		retryAfter(w, err)
		status, typ = http.StatusTooManyRequests, "rate_limit_error"
	}
	return status, typ
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// oaTools validates the request's tool list and applies tool_choice "none".
func oaTools(raw, choice json.RawMessage) ([]byte, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var none string
	if json.Unmarshal(choice, &none) == nil && none == "none" {
		return nil, nil
	}
	var ts []oaToolsTs
	if err := json.Unmarshal(raw, &ts); err != nil {
		return nil, fmt.Errorf("tools must be an array of {type, function}: %v", err)
	}
	for i, t := range ts {
		if t.Type != "function" || t.Function.Name == "" {
			return nil, fmt.Errorf("tools[%d]: only {\"type\": \"function\"} with a name is supported", i)
		}
		if s := t.Function.Strict; s != nil && *s {
			if len(t.Function.Parameters) == 0 {
				return nil, fmt.Errorf("tools[%d] %q is strict and states no parameters", i, t.Function.Name)
			}
			if err := strictSchema(t.Function.Parameters); err != nil {
				return nil, fmt.Errorf("tools[%d] %q is strict: %v", i, t.Function.Name, err)
			}
		}
	}
	if len(ts) == 0 {
		return nil, nil
	}
	return raw, nil
}

type oaToolsTs struct {
	Type     string          `json:"type"`
	Function oaToolsFunction `json:"function"`
}

type oaToolsFunction struct {
	Name       string          `json:"name"`
	Parameters json.RawMessage `json:"parameters"`
	Strict     *bool           `json:"strict"`
}

// oaCalls is calls in the API's shape; a streamed delta carries each index,
// counting from first.
func (e *compat) oaCalls(calls []model.ToolCall, stream bool, first int) []oaToolCall {
	out := make([]oaToolCall, len(calls))
	for i, c := range calls {
		out[i].ID, out[i].Type = "call_"+e.b.NextID("tc"), "function"
		out[i].Function.Name, out[i].Function.Arguments = c.Name, c.Arguments
		if stream {
			k := first + i
			out[i].Index = &k
		}
	}
	return out
}

type openAIModelEntry struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
	// MaxModelLen is the context a request on this model gets, an
	// extension field; a benchmark harness reads it to size its prompts.
	MaxModelLen int `json:"max_model_len,omitempty"`
	// Loaded and Aliases are jitllm's: a model in the models folder is
	// listed before it is loaded, since naming it loads it, and each of
	// its aliases is an entry too, so a client may pick any.
	Loaded  bool     `json:"loaded"`
	Aliases []string `json:"aliases,omitempty"`
}
