package server

import (
	"fmt"
	"net/http"
	"reflect"
	"sort"
	"strings"

	"google.golang.org/protobuf/reflect/protoreflect"
	"google.golang.org/protobuf/reflect/protoregistry"

	"github.com/jitllm/jitllm/internal/capabilities"
	"github.com/jitllm/jitllm/internal/localserver"
	"github.com/jitllm/jitllm/model"
)

// The server's half of the capability manifest (internal/capabilities). The
// routes below are the ones CompatHandler and Handler mount -- the same
// tables, not a description of them -- and each request's fields are read off
// its struct by reflection. What reflection cannot know, what a field does
// and its limits, is fieldNotes, which TestAPIManifestCoversEveryField holds
// to the structs in both directions; the refusals are held to the handlers by
// TestRefusalsAreRefused.

// compatRoute is one route of the two compatibility APIs.
type compatRoute struct {
	path    string
	methods []string
	surface string
	note    string
	// req is the JSON body's type, nil for a body that is not one struct
	// (multipart, or none).
	req    any
	handle func(*compat, http.ResponseWriter, *http.Request)
}

func compatRoutes() []compatRoute {
	return []compatRoute{
		{path: "/v1/chat/completions", methods: []string{http.MethodPost}, surface: "openai", req: oaChatRequest{},
			handle: (*compat).openAIChatCompletions,
			note:   "streams with stream:true (SSE); the model's own chat template renders the messages and tools; a reply's reasoning, between the marks the model's container states, is message.reasoning_content and content the answer alone"},
		{path: "/v1/completions", methods: []string{http.MethodPost}, surface: "openai", req: oaCompletionRequest{},
			handle: (*compat).openAICompletions,
			note:   "a bare prompt, no template; prompt is a string, an array of strings, or token ids"},
		{path: "/v1/models", methods: []string{http.MethodGet}, surface: "openai", handle: (*compat).openAIModels,
			note: "the loaded models, with max_model_len"},
		{path: "/v1/embeddings", methods: []string{http.MethodPost}, surface: "openai", req: oaEmbeddingRequest{},
			handle: (*compat).openAIEmbeddings, note: "an embedding model only; a text model is refused"},
		{path: "/v1/tag", methods: []string{http.MethodPost}, surface: "jitllm", req: tagRequest{}, handle: (*compat).tag,
			note: "a token classifier only: each input's labelled spans, by their bytes of its UTF-8"},
		{path: "/v1/redact", methods: []string{http.MethodPost}, surface: "jitllm", req: tagRequest{}, handle: (*compat).redact,
			note: "a token classifier only: each input with its spans written as form ([{label}]) or masked"},
		{path: "/v1/systemone", methods: []string{http.MethodPost}, surface: "jitllm", handle: (*compat).systemOne,
			note: fmt.Sprintf("a decision model's answers: a JSON object with state and questions, at most %d MiB",
				maxSystemOneBody>>20)},
		{path: "/v1/files", methods: []string{http.MethodGet, http.MethodPost}, surface: "openai",
			handle: (*compat).openAIFiles,
			note:   fmt.Sprintf("multipart upload (field file, purpose batch), at most %d MiB", maxBatchFile>>20)},
		{path: "/v1/files/", methods: []string{http.MethodGet, http.MethodDelete}, surface: "openai",
			handle: (*compat).openAIFiles, note: "/v1/files/{id} and /v1/files/{id}/content"},
		{path: "/v1/batches", methods: []string{http.MethodGet, http.MethodPost}, surface: "openai", req: oaBatchCreate{},
			handle: (*compat).openAIBatches, note: "the Batch API over an uploaded file"},
		{path: "/v1/batches/", methods: []string{http.MethodGet, http.MethodPost}, surface: "openai",
			handle: (*compat).openAIBatches, note: "/v1/batches/{id} and POST /v1/batches/{id}/cancel"},
		{path: "/completion", methods: []string{http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaCompletion,
			note: "prompt as a string, token ids or both mixed; streams with stream:true; fields the sampler lacks are refused by name"},
		{path: "/infill", methods: []string{http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaInfill,
			note: "for a model with fill-in-the-middle tokens"},
		{path: "/tokenize", methods: []string{http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaTokenize,
			note: "content, add_special, parse_special, with_pieces"},
		{path: "/detokenize", methods: []string{http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaDetokenize,
			note: "tokens to content"},
		{path: "/apply-template", methods: []string{http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaApplyTemplate,
			note: "messages (with tools, chat_template_kwargs and reasoning_effort) through the model's chat template, to a prompt string"},
		{path: "/embedding", methods: []string{http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaEmbedding,
			note: "an embedding model only; the surface's reply shape, normalised as embd_normalize asks (L2 by default)"},
		{path: "/embeddings", methods: []string{http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaEmbedding,
			note: "/embedding's handler under its second path"},
		{path: "/models", methods: []string{http.MethodGet}, surface: "llamacpp", handle: (*compat).openAIModels,
			note: "/v1/models' list under the surface's path"},
		{path: "/props", methods: []string{http.MethodGet, http.MethodPost}, surface: "llamacpp", handle: (*compat).llamaProps,
			note: "read only; POST answers 501"},
		{path: "/slots", methods: []string{http.MethodGet}, surface: "llamacpp", handle: (*compat).llamaSlots,
			note: "the model's sessions, read only"},
		{path: "/v1/messages", methods: []string{http.MethodPost}, surface: "anthropic", req: anRequest{},
			handle: (*compat).anthropicMessages,
			note:   "streams with stream:true (SSE events as the Messages API sends them)"},
		{path: "/api/chat", methods: []string{http.MethodPost}, surface: "api", req: apiChatRequest{}, handle: (*compat).apiChat,
			note: "streams by default (newline-delimited JSON, the last line done with the durations in nanoseconds); no messages loads the model"},
		{path: "/api/generate", methods: []string{http.MethodPost}, surface: "api", req: apiGenerateRequest{}, handle: (*compat).apiGenerate,
			note: "the prompt as a user turn of the model's chat template, or as it is with raw; streams by default; an empty prompt loads the model"},
		{path: "/api/embed", methods: []string{http.MethodPost}, surface: "api", req: apiEmbedRequest{}, handle: (*compat).apiEmbed,
			note: "an embedding model only; unit-length vectors"},
		{path: "/api/embeddings", methods: []string{http.MethodPost}, surface: "api", req: apiEmbeddingsRequest{}, handle: (*compat).apiEmbeddings,
			note: "one prompt; the pooled row as it is, not normalised"},
		{path: "/api/tags", methods: []string{http.MethodGet}, surface: "api", handle: (*compat).apiTags,
			note: "every model a request may name: loaded, then in the models folder, each alias an entry"},
		{path: "/api/ps", methods: []string{http.MethodGet}, surface: "api", handle: (*compat).apiPS,
			note: "the loaded models, with the bytes their instance holds on a device and when keep_alive unloads them"},
		{path: "/api/show", methods: []string{http.MethodPost}, surface: "api", req: apiNamed{}, handle: (*compat).apiShow,
			note: "the container's template, stated draw, widths and capabilities"},
		{path: "/api/pull", methods: []string{http.MethodPost}, surface: "api", req: apiNamed{}, handle: (*compat).apiPull,
			note: "imports the model from the server's model stores, or success for a model it has; it downloads from no registry"},
		{path: "/api/copy", methods: []string{http.MethodPost}, surface: "api", req: apiCopyRequest{}, handle: (*compat).apiCopy,
			note: "destination becomes an alias of source in the models folder"},
		{path: "/api/delete", methods: []string{http.MethodDelete}, surface: "api", req: apiNamed{}, handle: (*compat).apiDelete,
			note: "an alias is dropped; a container's own name deletes the file from the models folder, unloading it first"},
		{path: "/api/version", methods: []string{http.MethodGet}, surface: "api", handle: (*compat).apiVersion,
			note: "the build's version"},
	}
}

// engineRoute is one route Handler mounts beside the compatibility APIs.
type engineRoute struct {
	path    string
	methods []string
	note    string
	handle  func(*Engine, http.ResponseWriter, *http.Request)
}

// engineRoutes is a function rather than a table because one of its routes
// serves the manifest, which lists the table.
func engineRoutes() []engineRoute {
	return []engineRoute{
		{path: "/metrics", methods: []string{http.MethodGet}, handle: (*Engine).serveMetrics,
			note: "Prometheus text format"},
		{path: "/healthz", methods: []string{http.MethodGet}, handle: serveHealth, note: "ok once listening"},
		// /health is the path benchmark harnesses poll before sending load.
		{path: "/health", methods: []string{http.MethodGet}, handle: serveLlamaHealth, note: `{"status": "ok"}`},
		{path: "/v1/health", methods: []string{http.MethodGet}, handle: serveLlamaHealth, note: "as /health"},
		{path: "/v1/capabilities", methods: []string{http.MethodGet}, handle: (*Engine).serveCapabilities,
			note: "this manifest, for the running build"},
	}
}

func serveHealth(_ *Engine, w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Write([]byte("ok\n"))
}

// serveCapabilities is GET /v1/capabilities: the manifest with this binary's
// identity and the route table it is actually serving.
func (e *Engine) serveCapabilities(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		oaFail(w, http.StatusMethodNotAllowed, "GET only", "invalid_request_error")
		return
	}
	m, err := e.manifest()
	if err != nil {
		oaFail(w, http.StatusInternalServerError, err.Error(), "server_error")
		return
	}
	m.ServerAPI = localserver.APIVersion
	writeJSON(w, http.StatusOK, m)
}

// fieldNotes says what each request field does and its limits, by route and
// wire name. Every field reflection finds must have one, and every note a
// field (TestAPIManifestCoversEveryField).
func fieldNotes() map[string]map[string]string {
	return map[string]map[string]string{
		"/v1/chat/completions": withSampling(map[string]string{
			"model":                 "a loaded model's id or name",
			"messages":              fmt.Sprintf("role and content; content is a string or content parts: text, image_url (a data: URL in base64, or an https URL when the server lists hosts it may fetch from) and video (its frames' image URLs as a list, or as {\"frames\": [...], \"fps\": rate}, the frames' pixels together bounded as /v1/systemone's are, on a model whose tower reads a video); PNG, JPEG, WebP, GIF, BMP or TIFF, at most %d MiB each, %d MiB and %d pictures a request, %d pixels each, on a model with a vision tower; file parts of text are the turn's text, audio parts are refused. tool_calls and tool_call_id carry a tool turn", DefaultImageMaxBytes>>20, DefaultImageMaxRequestBytes>>20, DefaultImageMaxImages, DefaultImageMaxPixels),
			"max_tokens":            "the completion's token limit; absent is the session's KV capacity",
			"max_completion_tokens": "max_tokens's newer spelling; max_tokens wins when both are set",
			"reasoning_effort":      "reaches the model's chat template as reasoning_effort; a template that reads none renders as without it",
			"chat_template_kwargs":  "an object of variables for the model's chat template (enable_thinking false, for a template that reads it); a name the template binds itself is refused, and reasoning_effort given here and apart must agree",
			"stream":                "SSE frames as the API sends them; a reasoning reply's reasoning streams as delta.reasoning_content",
			"stop":                  "a string or an array of strings",
			"user":                  "accepted and ignored",
			"tools":                 "an array of {type: function, function}; handed to the model's own chat template",
			"tool_choice":           "none, auto, required, or {type: function, function: {name}}; required and a named function hold the reply to a call in the model's own syntax",
			"parallel_tool_calls":   "false holds a forced reply to one call",
			"ignore_eos":            "generate past an end-of-generation token up to max_tokens; under a forced tool call or a grammar, until the grammar can go no further",
			"jitllm_session":        "a server session id: the request continues its KV history",
			"jitllm_priority":       "high or normal",
			"jitllm_speculate":      "speculative decoding on or off for this request; absent takes the session's",
			"jitllm_decode_groups":  "at most this many decode groups while the request decodes on a model over several cards; 1 keeps every row in one step",
			"response_format":       "text, json_object, or json_schema (json_schema.schema compiled to a grammar); a forced tool call takes precedence",
		}, map[string]string{
			"logprobs":     fmt.Sprintf("a bool; the raw distribution's log-probabilities. top_logprobs is 0..%d", model.MaxTopLogprobs),
			"top_logprobs": fmt.Sprintf("0..%d, only with logprobs", model.MaxTopLogprobs),
		}),
		"/v1/completions": withSampling(map[string]string{
			"model":                "a loaded model's id or name",
			"prompt":               "a string, an array of strings, token ids, or arrays of token ids; a list's prompts run in order, prompt p's choices p*n to p*n+n-1",
			"max_tokens":           "the completion's token limit; absent is the session's KV capacity",
			"stream":               "SSE frames as the API sends them",
			"stop":                 "a string or an array of strings",
			"echo":                 "prepend the prompt to the text; with logprobs, its tokens' log-probabilities first, the first null",
			"ignore_eos":           "generate past an end-of-generation token up to max_tokens; under a grammar, until the grammar can go no further",
			"jitllm_session":       "a server session id: the request continues its KV history",
			"jitllm_priority":      "high or normal",
			"jitllm_speculate":     "speculative decoding on or off for this request; absent takes the session's",
			"jitllm_decode_groups": "at most this many decode groups while the request decodes on a model over several cards; 1 keeps every row in one step",
			"response_format":      "text, json_object, or json_schema (json_schema.schema compiled to a grammar)",
		}, map[string]string{
			"logprobs":     fmt.Sprintf("a count, 0..%d: the top alternatives per token", model.MaxTopLogprobs),
			"top_logprobs": "not read on this route; logprobs is the count",
		}),
		"/v1/embeddings": {
			"model":           "a loaded embedding model's id or name",
			"input":           "a string, an array of strings, token ids, or arrays of token ids; none may be empty, and an input longer than the model's limit is refused, never truncated",
			"encoding_format": "float (default) or base64",
			"dimensions":      "at least 1: a Matryoshka prefix of the vector, renormalised",
			"user":            "accepted and ignored",
		},
		"/v1/tag":    tagFields(false),
		"/v1/redact": tagFields(true),
		"/v1/batches": {
			"input_file_id":     "an uploaded file with purpose batch",
			"endpoint":          "/v1/chat/completions, /v1/completions or /v1/embeddings",
			"completion_window": "accepted; default 24h",
			"metadata":          "stored and returned",
		},
		"/v1/messages": {
			"model":           "a loaded model's id or name",
			"messages":        fmt.Sprintf("role and content; content is a string or blocks: text, image (source base64 with media_type image/png, image/jpeg, image/webp or image/gif, or url when the server lists hosts it may fetch from; at most %d MiB each and %d pictures a request, on a model with a vision tower), tool_use and tool_result; a document block is refused", DefaultImageMaxBytes>>20, DefaultImageMaxImages),
			"system":          "a string or text blocks",
			"max_tokens":      "required, positive",
			"temperature":     "0 is greedy; default 1",
			"top_p":           "nucleus, [0, 1]",
			"top_k":           "0 disables",
			"stop_sequences":  "strings",
			"stream":          "SSE events as the Messages API sends them",
			"tools":           "name, description, input_schema; cache_control marks a prompt-cache breakpoint",
			"tool_choice":     "auto, any, tool (with name) or none; disable_parallel_tool_use",
			"jitllm_session":  "a server session id: the request continues its KV history",
			"jitllm_priority": "high or normal",
		},
		"/api/chat": apiNotes(map[string]string{
			"messages": fmt.Sprintf("role, content, images (base64, on a model with a vision tower; at most %d MiB each and %d pictures a request), tool_calls (arguments an object) and tool_name; thinking is accepted and not shown to the template; none loads the model", DefaultImageMaxBytes>>20, DefaultImageMaxImages),
			"tools":    "an array of {type: function, function}; handed to the model's own chat template, and the reply's calls read in its own syntax",
		}),
		"/api/generate": apiNotes(map[string]string{
			"prompt":   "a user turn of the model's chat template (as it is for a model with none, or with raw); empty loads the model",
			"suffix":   "refused: fill-in-the-middle is /infill's",
			"system":   "the system prompt; refused with raw",
			"template": "refused: the model's own chat template renders the prompt",
			"context":  "refused: the conversation goes to /api/chat; the reply carries none",
			"images":   "base64 pictures, on a model with a vision tower; refused with raw",
			"raw":      "the prompt as it is, its special tokens parsed, no template",
		}),
		"/api/embed": {
			"model":      "an embedding model's name",
			"input":      "a string or an array of strings; none may be empty",
			"truncate":   "accepted; an input longer than the model's limit is refused, never truncated",
			"dimensions": "at least 1: a Matryoshka prefix of the vector, renormalised",
			"options":    "accepted and not read: an embedding has no draw",
			"keep_alive": "as /api/chat's",
		},
		"/api/embeddings": {
			"model":      "an embedding model's name",
			"prompt":     "the text; not empty",
			"options":    "accepted and not read: an embedding has no draw",
			"keep_alive": "as /api/chat's",
		},
		"/api/show":   apiNamedNotes("verbose: accepted; the reply is the same"),
		"/api/pull":   apiNamedNotes("stream: true (the default) answers one status line"),
		"/api/delete": apiNamedNotes(""),
		"/api/copy": {
			"source":      "a model's name",
			"destination": "a new alias for it: unique across the models folder, no slash",
		},
	}
}

// apiNotes adds the fields /api/chat and /api/generate share.
func apiNotes(m map[string]string) map[string]string {
	for k, v := range map[string]string{
		"model":      "a model's name: loaded, or a container in the models folder (loaded on demand); a name ending :latest names the model without it too",
		"format":     "\"json\" (any JSON object) or a JSON Schema object (compiled to a grammar)",
		"options":    "temperature, top_k, top_p, min_p, typical_p, repeat_penalty, repeat_last_n (-1 the context, 0 off), presence_penalty, frequency_penalty, mirostat, mirostat_tau, mirostat_eta, seed, num_predict (-1 or -2 no limit), stop; over the draw the container states, else temperature 0.8, top_k 40, top_p 0.9, repeat_penalty 1.1 over 64; num_ctx, num_batch, num_gpu, main_gpu, num_thread, num_keep, use_mmap, use_mlock, numa, low_vram, f16_kv, vocab_only, logits_all and embedding_only are accepted and not read; tfs_z other than 1, penalize_newline true and any other name are refused",
		"stream":     "true (the default) streams newline-delimited JSON",
		"keep_alive": "a duration (\"5m\") or seconds: 0 unloads the model after the reply, negative keeps it loaded, a duration unloads it that long after; absent leaves it as the server keeps it (loaded)",
		"think":      "true or false reaches the model's chat template as enable_thinking, \"high\", \"medium\" or \"low\" as reasoning_effort; the reply's reasoning comes back as thinking, apart from its answer",
	} {
		m[k] = v
	}
	return m
}

// apiNamedNotes are the notes of a request naming one model.
func apiNamedNotes(extra string) map[string]string {
	m := map[string]string{
		"model":    "a model's name",
		"name":     "model's older spelling",
		"verbose":  "accepted; read by /api/show alone",
		"stream":   "read by /api/pull alone",
		"insecure": "accepted and not read: there is no registry",
	}
	if k, v, ok := strings.Cut(extra, ": "); ok {
		m[k] = v
	}
	return m
}

// withSampling adds oaSampling's fields, which both OpenAI generate routes
// embed, then the route's own logprobs notes.
func withSampling(m map[string]string, logprobs map[string]string) map[string]string {
	for k, v := range map[string]string{
		"temperature":        "0 is greedy; default 1; not negative",
		"top_p":              "nucleus, [0, 1]; default 1",
		"top_k":              "0 or -1 disables",
		"min_p":              "[0, 1]; 0 disables",
		"repetition_penalty": "positive; 1 disables; over the last 64 tokens",
		"presence_penalty":   "[-2, 2]; 0 disables; over repetition_penalty's window",
		"frequency_penalty":  "[-2, 2]; 0 disables; over repetition_penalty's window",
		"logit_bias":         "token id to a bias in [-100, 100], added before the penalties; the generate is a row of the step loop like any other",
		"seed":               "the draw's seed; seed+i for choice i",
		"n":                  fmt.Sprintf("1..%d continuations of one prompt, prefilled once; each on a fresh session", maxChoices),
	} {
		m[k] = v
	}
	for k, v := range logprobs {
		m[k] = v
	}
	return m
}

// refusal is one combination the server refuses rather than ignores. probe,
// when set, is a body that must draw a 400 carrying message from the route
// alone (no engine); an engine-level refusal has no probe and its message
// must be one the engine's source returns.
type refusal struct {
	capabilities.Refusal
	probe string
}

func refusalList() []refusal {
	return []refusal{
		{Refusal: capabilities.Refusal{ID: "presence-penalty-range", Endpoints: []string{"/v1/chat/completions", "/v1/completions"},
			When: "presence_penalty is outside [-2, 2]", Message: "presence_penalty 3 is outside [-2, 2]"},
			probe: `{"model":"m","messages":[{"role":"user","content":"hi"}],"presence_penalty":3}`},
		{Refusal: capabilities.Refusal{ID: "frequency-penalty-range", Endpoints: []string{"/v1/chat/completions", "/v1/completions"},
			When: "frequency_penalty is outside [-2, 2]", Message: "frequency_penalty 3 is outside [-2, 2]"},
			probe: `{"model":"m","messages":[{"role":"user","content":"hi"}],"frequency_penalty":3}`},
		{Refusal: capabilities.Refusal{ID: "n-range", Endpoints: []string{"/v1/chat/completions", "/v1/completions"},
			When: fmt.Sprintf("n is outside 1..%d", maxChoices), Message: fmt.Sprintf("n must be between 1 and %d", maxChoices)},
			probe: fmt.Sprintf(`{"model":"m","messages":[{"role":"user","content":"hi"}],"n":%d}`, maxChoices+1)},
		{Refusal: capabilities.Refusal{ID: "top-logprobs-range", Endpoints: []string{"/v1/chat/completions"},
			When:    fmt.Sprintf("top_logprobs is outside 0..%d", model.MaxTopLogprobs),
			Message: fmt.Sprintf("top_logprobs must be between 0 and %d", model.MaxTopLogprobs)},
			probe: fmt.Sprintf(`{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":%d}`, model.MaxTopLogprobs+1)},
		{Refusal: capabilities.Refusal{ID: "tool-type", Endpoints: []string{"/v1/chat/completions"},
			When: "a tool is not {type: function} with a name", Message: `only {"type": "function"} with a name is supported`},
			probe: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"retrieval"}]}`},
		{Refusal: capabilities.Refusal{ID: "tool-choice-undeclared", Endpoints: []string{"/v1/chat/completions", "/v1/messages"},
			When: "tool_choice names a tool the request does not declare", Message: "which is not among the request's tools"},
			probe: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}}`},
		{Refusal: capabilities.Refusal{ID: "embedding-format", Endpoints: []string{"/v1/embeddings"},
			When: "encoding_format is neither float nor base64", Message: "is not one of"},
			probe: `{"model":"m","input":"a","encoding_format":"int8"}`},
		{Refusal: capabilities.Refusal{ID: "embedding-dimensions", Endpoints: []string{"/v1/embeddings"},
			When: "dimensions is below 1", Message: "dimensions must be at least 1"},
			probe: `{"model":"m","input":"a","dimensions":0}`},
		{Refusal: capabilities.Refusal{ID: "anthropic-max-tokens", Endpoints: []string{"/v1/messages"},
			When: "max_tokens is absent or not positive", Message: "max_tokens is required and must be positive"},
			probe: `{"model":"m","messages":[{"role":"user","content":"hi"}]}`},
		{Refusal: capabilities.Refusal{ID: "embedding-non-embedder", Endpoints: []string{"/v1/embeddings"},
			When: "the model is not an embedding model", Message: "is not an embedding model"}},
		{Refusal: capabilities.Refusal{ID: "unsupported-part", Endpoints: []string{"/v1/chat/completions"},
			When: "a content part of type input_audio", Message: "which this server does not take"},
			probe: `{"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{}}]}]}`},
		{Refusal: capabilities.Refusal{ID: "file-part-not-text", Endpoints: []string{"/v1/chat/completions"},
			When:    "a file or input_file content part whose data is not text (a data URL not of text/* or application/json, or a stored file that is a PDF or not UTF-8)",
			Message: "and this server reads no PDF"},
			probe: `{"model":"m","messages":[{"role":"user","content":[{"type":"file","file":{"file_data":"data:application/pdf;base64,JVBERi0=","filename":"a.pdf"}}]}]}`},
		{Refusal: capabilities.Refusal{ID: "document-block", Endpoints: []string{"/v1/messages"},
			When: "a document content block whose source is a PDF or a file", Message: "this server reads no PDF"}},
		{Refusal: capabilities.Refusal{ID: "image-non-vision", Endpoints: []string{"/v1/chat/completions", "/v1/messages"},
			When: "a picture for a model whose container carries no vision tower", Message: "does not accept images"}},
		{Refusal: capabilities.Refusal{ID: "image-fetch-off", Endpoints: []string{"/v1/chat/completions", "/v1/messages"},
			When:    "a picture named by a remote URL on a server that lists no host to fetch from",
			Message: "names a picture by a remote URL, and this server does not fetch"}},
		{Refusal: capabilities.Refusal{ID: "image-too-many", Endpoints: []string{"/v1/chat/completions", "/v1/messages"},
			When: fmt.Sprintf("more pictures than the server's limit (default %d)", DefaultImageMaxImages), Message: "a request carries at most"}},
		{Refusal: capabilities.Refusal{ID: "image-oversize", Endpoints: []string{"/v1/chat/completions", "/v1/messages"},
			When: "a picture over the byte or pixel limit, or a request's pictures over the request byte limit", Message: "over the limit of"}},
		{Refusal: capabilities.Refusal{ID: "decision-non-decider", Endpoints: []string{"/v1/systemone"},
			When: "the model is not a decision model", Message: "is not a decision model"}},
		{Refusal: capabilities.Refusal{ID: "decision-no-audio", Endpoints: []string{"/v1/systemone"},
			When: "a voice clip for a model whose container carries no audio tower", Message: "does not accept audio"}},
		{Refusal: capabilities.Refusal{ID: "decision-no-video", Endpoints: []string{"/v1/systemone"},
			When: "a video for a model whose container states no tower that reads one", Message: "does not accept video"}},
		{Refusal: capabilities.Refusal{ID: "decision-video-oversize", Endpoints: []string{"/v1/systemone"},
			When: "a request's video frames over the pixel limit (default 8 pictures of the picture limit)", Message: "over the limit of"}},
		{Refusal: capabilities.Refusal{ID: "decision-audio-format", Endpoints: []string{"/v1/systemone"},
			When:    "a file that is not a base64 data URL of a WAV of PCM (8, 16, 24 or 32 bits) or IEEE float (32 or 64 bits)",
			Message: "audio"}},
		{Refusal: capabilities.Refusal{ID: "api-think", Endpoints: []string{"/api/chat", "/api/generate"},
			When: "think is neither a bool nor high, medium or low", Message: "think is true, false"},
			probe: `{"model":"m","messages":[{"role":"user","content":"hi"}],"think":"max"}`},
		{Refusal: capabilities.Refusal{ID: "api-template", Endpoints: []string{"/api/generate"},
			When: "template is set", Message: "runs no template a request carries"},
			probe: `{"model":"m","prompt":"hi","template":"{{ .Prompt }}"}`},
		{Refusal: capabilities.Refusal{ID: "api-suffix", Endpoints: []string{"/api/generate"},
			When: "suffix is set", Message: "fill-in-the-middle is /infill's"},
			probe: `{"model":"m","prompt":"hi","suffix":"x"}`},
		{Refusal: capabilities.Refusal{ID: "api-context", Endpoints: []string{"/api/generate"},
			When: "context carries token ids", Message: "does not continue a list of token ids"},
			probe: `{"model":"m","prompt":"hi","context":[1]}`},
		{Refusal: capabilities.Refusal{ID: "api-option", Endpoints: []string{"/api/chat", "/api/generate"},
			When:    "an option the sampler has no stage for: tfs_z other than 1, penalize_newline true, or a name it does not know",
			Message: "is not an option this server's sampler has"},
			probe: `{"model":"m","messages":[{"role":"user","content":"hi"}],"options":{"no_such":1}}`},
		{Refusal: capabilities.Refusal{ID: "image-format", Endpoints: []string{"/v1/chat/completions", "/v1/messages"},
			When: "a picture that is not PNG, JPEG, WebP, GIF, BMP or TIFF", Message: "the pictures accepted are"}},
	}
}

// API is the server's half of the manifest, from the tables above and the
// generated ConnectRPC descriptors.
func API() capabilities.API {
	var a capabilities.API
	for _, r := range compatRoutes() {
		a.Endpoints = append(a.Endpoints, capabilities.Endpoint{Path: r.path, Methods: r.methods,
			Surface: r.surface, Note: r.note, Fields: fieldsOf(r.path, r.req)})
	}
	for _, r := range engineRoutes() {
		a.Endpoints = append(a.Endpoints, capabilities.Endpoint{Path: r.path, Methods: r.methods,
			Surface: "jitllm", Note: r.note})
	}
	for _, r := range refusalList() {
		a.Refusals = append(a.Refusals, r.Refusal)
	}
	a.Control = controlPlane()
	return a
}

// fieldsOf is a request struct's JSON fields, embedded structs flattened, in
// declaration order, each with its note.
func fieldsOf(path string, req any) []capabilities.Field {
	if req == nil {
		return nil
	}
	notes := fieldNotes()
	var out []capabilities.Field
	var walk func(t reflect.Type)
	walk = func(t reflect.Type) {
		for i := 0; i < t.NumField(); i++ {
			f := t.Field(i)
			if f.Anonymous && f.Type.Kind() == reflect.Struct {
				walk(f.Type)
				continue
			}
			name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
			if name == "" || name == "-" || !f.IsExported() {
				continue
			}
			out = append(out, capabilities.Field{Name: name, Type: wireType(f.Type), Note: notes[path][name]})
		}
	}
	walk(reflect.TypeOf(req))
	return out
}

// wireType names a Go field's JSON shape.
func wireType(t reflect.Type) string {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.String() == "json.RawMessage" {
		return "json"
	}
	switch t.Kind() {
	case reflect.String:
		return "string"
	case reflect.Bool:
		return "bool"
	case reflect.Int, reflect.Int32, reflect.Int64:
		return "integer"
	case reflect.Float32, reflect.Float64:
		return "number"
	case reflect.Slice:
		return "array"
	case reflect.Map, reflect.Struct:
		return "object"
	}
	return t.Kind().String()
}

// controlPlane lists the jitllm.v1 services and their methods from the
// descriptors the generated code registers (linked through the
// jitllmv1connect handlers Handler mounts).
func controlPlane() []capabilities.Service {
	var out []capabilities.Service
	protoregistry.GlobalFiles.RangeFilesByPackage("jitllm.v1", func(fd protoreflect.FileDescriptor) bool {
		ss := fd.Services()
		for i := 0; i < ss.Len(); i++ {
			s := ss.Get(i)
			svc := capabilities.Service{Name: string(s.FullName())}
			ms := s.Methods()
			for j := 0; j < ms.Len(); j++ {
				svc.Methods = append(svc.Methods, string(ms.Get(j).Name()))
			}
			out = append(out, svc)
		}
		return true
	})
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}
