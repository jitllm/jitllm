# Server reference

[Back to the README](../README.md)

## The server

`jitllmd serve` serves these surfaces on one address.

| Surface | Endpoints |
|---|---|
| OpenAI-compatible | `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `POST /v1/embeddings` (floats or base64), `/v1/files`, `/v1/batches` |
| Anthropic-compatible | `POST /v1/messages` (named SSE events) |
| The `/api` wire format | `POST /api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/show`, `/api/pull`, `/api/copy`; `DELETE /api/delete`; `GET /api/tags`, `/api/ps`, `/api/version` (newline-delimited JSON, see below) |
| Connect RPC | `ModelService`, `InferenceService` (`Generate`, `Complete`, `Cancel`, `Embed`), `SessionService`, `PlacementService`, `DeviceService`, `TelemetryService` |
| jitllm | `POST /v1/systemone` (a decision model's answers), `POST /v1/tag` and `POST /v1/redact` (a token classifier's labelled spans, by their bytes, and the text with them redacted), `GET /v1/capabilities` (the manifest, [capabilities.md](capabilities.md)), `GET /metrics` (Prometheus) |
| llama.cpp-compatible | `POST /completion`, `/infill`, `/tokenize`, `/detokenize`, `/apply-template`, `/embedding`; `GET /props`, `/slots` (see below) |
| Health | `GET /healthz` (plain text), `GET /health` and `GET /v1/health` (`{"status": "ok"}`, as llama-server answers) |

### llama.cpp's native API

The routes above are llama-server's own, so its clients run unmodified.
`/completion` and `/infill` build the same `GenerateOptions` as the OpenAI
routes and call the one generate path; `/embedding` calls the one embed path.
Responses carry llama-server's names: `content`, `tokens` (with
`return_tokens`, always in a stream), `stop`, `stop_type` (`eos`, `word`,
`limit`), `stopping_word`, `tokens_predicted`, `tokens_evaluated`,
`tokens_cached`, `timings`, `generation_settings`, `truncated`. A stream is
`data: {json}` frames with no `[DONE]`, the last carrying `stop: true`. Errors
are `{"error": {"code", "message", "type"}}`.

llama-server serves one model, so a request names none: it is the loaded model.
With several loaded, add a `model` field (an extension) holding an id from
`/v1/models`. Absent sampling fields take llama-server's defaults (temperature
0.8, top_k 40, top_p 0.95, min_p 0.05), not the OpenAI routes'. `prompt` is a
string, token ids, or strings and ids mixed; `grammar` and `json_schema`
constrain the output; `n_probs` reports the raw distribution (at most 20).
`/infill` needs a model with fill-in-the-middle tokens. `cache_prompt` is
accepted either way: the prefix cache is automatic and never changes the
output. `POST /props` answers 501, as llama-server does without `--props`.

A `prompt` array holding no token id is a list of prompts, as llama-server
reads it, and `n_cmpl` (or its alias `n`) asks for that many completions of
each: the answer is the results in llama-server's order, each prompt and then
its completions, indexed so, and a single result is the object itself. With a
`seed`, completion i of a prompt samples with seed+i. Streamed, every frame
carries its result's `index`, and with `timings_per_token` the timings so
far. `n_predict` 0 answers one token, `stop_type` `limit`, as llama-server
does (its README says none; the server samples one before it checks). Any
`id_slot` is taken: every slot reads the one prefix cache, so a slot changes
no answer, and the slot asked for is reported, wrapped by the slot count as
llama-server wraps it. A stream silent for `sse_ping_interval` seconds (30
unless set; -1 or 0 none) is sent an SSE comment, as llama-server sends one.
`t_max_predict_ms` ends the reply at its first token holding a newline once
that long has passed since decoding began, `stop_type` `limit`. `samplers`
(names with llama.cpp's aliases, or a string of their letters) is the stages
that run, as llama-server runs them: a list in the draw's order (penalties,
dry, top_n_sigma, top_k, typ_p, top_p, min_p, xtc, temperature) runs with the
stages it leaves out off, so a list without `temperature` draws at 1; `infill`
comes last, and runs llama.cpp's infill sampler over the survivors (the merge
of tokens whose pieces prefix one another, its thresholds, and the end-of-turn
token where nothing else is left) over at most the 64 most likely candidates,
a draw with no `top_k` or a larger one reading those 64. A prompt
`{"prompt_string": ..., "multimodal_data": [...]}` carries base64 pictures,
each standing where the text holds `<__media__>`, in order, wrapped in the
markers the model's container states, after the model's leading specials, as
llama-server's mtmd places them; the counts must agree. `n_indent` ends the
reply at a line, past its first newline, that starts with fewer spaces or tabs
than asked before its first other character, `stop_type` `limit`, that
character and what follows it cut from the answer as llama-server cuts them.
`t_max_prompt_ms` is taken to no effect, as llama-server takes it (its server
leaves it unimplemented). `return_progress` on a stream sends the prompt's
progress as llama-server does: a frame when the prompt begins, what the prompt
cache restored counted processed, and one after each chunk it runs, each with
no text and `prompt_progress` (`total`, `cache`, `processed`, `time_ms`); its
`tokens` is empty where llama-server's carries a 0 no step sampled. Without a
stream it is taken to no effect, as llama-server takes it.

A field the engine cannot honour is refused by name with a 400, at any value
but its neutral one: `lora`, and `image_data` or
`multimodal_data` beside the prompt (pictures go in
`prompt.multimodal_data`); an audio file in `prompt.multimodal_data` is
refused as a picture that does not decode.
`/embedding` reads `embd_normalize` as llama-server does (2, unit length, by
default; below 0 the pooled row as it is; 0 scaled into int16's range by its
largest magnitude; any other k its k-norm), each kind the composed readout's. The top-level
`multimodal_data` and `image_data` older llama-servers read are refused,
naming `prompt.multimodal_data`. A field llama.cpp does not define is
refused as unknown. On a
byte-level BPE vocabulary `/tokenize` with `parse_special: false` is refused
when the text contains a control token, because the tokenizer matches it either
way.

`/embeddings` is `/embedding` and `/models` is `/v1/models`, as llama-server
serves them. Not served: `/reranking`, `/lora-adapters`, slot
save/restore/erase, and llama-server's own `/metrics` names (`/metrics` stays
jitllm's).

A client checks what it is talking to before it relies on it:
`TelemetryService.GetServerInfo` returns the version and revision, the
control plane's compatibility version (`api_version`), the OS and
architecture, the models folder, every device, the capability manifest that
`GET /v1/capabilities` serves (`capabilities_json`, which also carries
`server_api`) and a list of named `features`. The API version changes only
when a field changes meaning or goes away; a client built for another number
refuses with a message naming both. `server/client.Discover` is that check
for a Go front end, and `internal/localserver.Probe` the same check over
`/v1/capabilities` for the root module's CLI.

Both compatible APIs stream and take `tools`: the tool list is rendered by the
model's own chat template, and calls come back as OpenAI `tool_calls` or
Anthropic `tool_use` blocks. `ignore_eos` on the OpenAI endpoints and the
Connect `GenerateRequest` (`jitllmd run -ignore-eos`) keeps generating past the
stop tokens until `max_tokens` or the end of the session's context. A request
with no `max_tokens` runs until the model ends its reply or fills the context;
either way a reply that reaches the end of the context finishes as `length`. Generates of one model placed wholly on one device, or wholly on the host,
decode together as rows of one step (`-max-batch`). A model's queue holds
`-max-queue` requests (64 by default) before it answers 429 with a
`Retry-After`. `-fairness 0-100` (100 by default) sets how they share the
steps: 0 serves them first come first served, each to its end; higher
time-slices running rows for waiting ones. Under a model's KV budget (`Engine.SetKVBudget`, an embedding
API with no flag yet) a generate parks idle sessions of the model, lowest
priority then least recently stepped, into its memory cache, and a parked
session resumes byte for byte at its next generate.

`logprobs` is OpenAI's on both endpoints: on chat `logprobs: true` with
`top_logprobs` 0..20 (`choices[].logprobs.content`), on `/v1/completions` an
alternative count 0..20 (`tokens`, `token_logprobs`, `top_logprobs`,
`text_offset`), streamed or not. The values are the model's raw distribution
-- the log-softmax of the logits, before temperature, the repeat penalty and
the top-k/top-p/min-p cuts -- which is what vLLM returns by default
(`logprobs_mode=raw_logprobs`); they do not move with the request's
temperature. The log-softmax and the top-N selection are generated kernels on
the host, where the logits of every sampled token are. `logprobs` with `echo`
sends the prompt's own log-probabilities after the echoed text, one per prompt
token and the first null, each from the row before it; the prompt then runs
as chunks of at most 64 rows that write every row's logits.

`n` (1..128) asks for several continuations of one prompt. The prompt is
prefilled once: the first choice seals its pages and final logits into a
request-scoped prompt store and every other choice restores them, so usage
counts the prompt once (`jitllm.prompt_restored` lists the positions each
choice restored). A seeded request's choice `i` uses `seed + i` and equals the
same request sent alone with that seed; an unseeded one draws distinct seeds
(`jitllm.seeds`). The choices decode one after another; streamed, each
choice's chunks carry its `index`, and the usage comes in a last chunk of its
own.

The Files and Batch APIs are OpenAI's: `POST /v1/files` (multipart, `purpose`
`batch`), `GET /v1/files[/{id}[/content]]`, `DELETE /v1/files/{id}`, and
`POST /v1/batches`, `GET /v1/batches[/{id}]`, `POST /v1/batches/{id}/cancel`.
A batch validates every line first (`custom_id`, `POST`, the batch's
`endpoint`: `/v1/chat/completions`, `/v1/completions` or `/v1/embeddings`),
then runs each line in the background through the same handler the live
route uses, one after another, and writes the output and error files as jsonl.
Files and batch records are kept under `.jitllm-batch` in the model directory
(`Config.BatchDir`), so they survive a restart; a batch the restart
interrupted is reported failed.

Structured output: OpenAI's `response_format` (`json_object`, or
`json_schema` with its `schema`) on `/v1/chat/completions` and
`/v1/completions`, and `json_schema` (JSON Schema 2020-12, compiled by
`grammar.FromJSONSchema`) on the Connect `GenerateRequest`; grammar text
(`grammar`) is taken by the compatibility endpoints alone.
Every sampled token keeps the reply inside the grammar and the reply ends
where the grammar does. A schema keyword the compiler does not build
(`uniqueItems`, a number's bounds, `multipleOf`, a oneOf whose branches may
overlap, ...) is a 400 naming it;
the supported subset is in
[model-correctness.md](../.notes/engineering-history/model-correctness.md),
"grammar". A constrained generate is a row of the step loop like any
other: its mask and its place in the grammar are its own, taken on the logits
its step reads back, beside rows that carry none. It decodes without
speculation, and under `ignore_eos` the reply does not end while the grammar
lets it go on.

Speculative decoding is off by default and asked for per request
(`speculation` on `GenerateRequest`, `jitllm_speculate` on the OpenAI
endpoints) or per session (`speculation` on `CreateSessionRequest`). It
drafts with the model's own prediction block where it carries one and by
prompt lookup otherwise, and verifies the drafts in one pass. It is for
greedy decoding: greedy output is plain greedy's token for token, while a
sampled request with prompt lookup drafts nothing. A speculative generate
prefills alone (not through the step loop or the session's prompt store), a
`continue_session` generate decodes plainly, and a session whose speculative
reply was cut by a stop string inside a round refuses `continue_session`.

Pictures: on a model whose container carries a vision tower, a chat request
may carry pictures -- OpenAI `image_url` content parts on
`/v1/chat/completions`, Anthropic `image` blocks on `/v1/messages`. PNG, JPEG,
WebP, GIF (its first frame), BMP and TIFF are decoded, inline as a `data:` URL
(`data:image/png;base64,...`) or an Anthropic `base64` source whose
`media_type` must match the bytes. The pictures keep the order the client sent
them and go where the model's own chat template puts its image markers (a
turn's pictures before its text); each is a span of the prompt, named by its
`ImageKey`, so the prefix cache names the rows after it as it names text. A picture is preprocessed and encoded by the model's tower exactly
as `jitllm run -image` does it.

| Limit | Default | `jitllmd serve` flag |
|---|---|---|
| encoded bytes per picture | 20 MiB | `-image-max` |
| pixels (width x height) per picture, read from the header before decoding | 4096 x 4096 | `-image-max-pixels` |
| pictures per request | 8 | `-image-max-count` |
| encoded bytes of all of a request's pictures | 64 MiB | `-image-max-request` |
| decoding one picture | 5 s | `-image-decode-timeout` |
| remote `http(s)` URLs | not fetched | `-image-fetch-allow host1,host2` |

Inline pictures -- `data:` URLs, Anthropic `base64` sources and Connect
bytes -- are always taken, under the limits above and nothing else. Remote
fetching is off unless the operator lists the hosts it may reach, because a
server that fetches what a request names is a proxy into its own network.
With `-image-fetch-allow` (`Config.Images.FetchAllow`) an `http(s)` image URL
or Anthropic `url` source is fetched only when:

- its host, lower-cased, in IDNA ASCII form and without a trailing dot, is
  on the list exactly, or under an entry `*.example.com` by exactly one label
  (nothing matches by suffix); the first URL and every redirect are checked;
- it is https (`-image-fetch-http` allows plain http), on port 443 or 80
  (`-image-fetch-ports`), with no userinfo and no IPv6 zone, and no redirect
  goes from https to http; at most three redirects are followed, through no
  proxy;
- the address each connection is about to be made to -- after resolution, so
  a name cannot pass a check with one address and connect to another -- is in
  none of the special-use ranges of the IANA IPv4 and IPv6 special-purpose
  registries: this network, private, shared, loopback, link-local, the IETF
  protocol blocks (Teredo), documentation, 6to4, benchmarking, multicast,
  reserved, broadcast, unspecified, IPv4-mapped, both NAT64 prefixes,
  discard-only and unique-local;
- fewer than `-image-fetch-concurrency` (4) fetches are running across the
  server, and it finishes within `-image-fetch-timeout` (10 s) with at most
  64 KiB of headers and the byte limits above.

Every refusal is a
400 naming the part (`messages[0].content[1].image_url ...`): a picture sent
to a model with no tower ("model X does not accept images"), an unsupported
or mismatched type, a picture over a limit, undecodable bytes, a remote URL
with fetching off (the message says how to turn it on), and an audio or file
part. The Connect API takes pictures as `ChatMessage.images` (`ChatImage`:
the bytes and an optional `media_type`, or a `url` that is a `data:` URL or an
`http(s)` URL under the fetch rules above) under the same limits;
`ApplyChatTemplate` refuses one. Pictures combine with `tools` (the template
renders the tool list, and a forced `tool_choice` runs under the tool
grammar), with `n` (the prompt, picture included, is prefilled once and the
other choices restore it), and with `continue_session` (the session's history
already holds its earlier pictures; the new turn's follow). A request with
pictures is a row of the step loop like any other: its prefix is restored by the
rows' names (a picture's by its `ImageKey`), and the rest is fed a chunk at a
time, a picture's rows never cut across two chunks.

With each other: `logprobs` on a constrained reply are the raw distribution's,
before the grammar's mask, as vLLM's default does; `n` with a grammar
constrains every choice; speculation with `logprobs` or with `n` is refused
by name (a round decides several tokens from one verification and reads back
no per-token distribution, and the choices of `n` prefill through a shared
prompt store a Speculator does not use).

| `jitllmd` verb | What it does |
|---|---|
| `serve` | run the daemon (`-addr`, `-api-key`, `-allow-origin`, `-tls-cert`, `-tls-key`, `-tls-self-signed`, `-models`, `-load`, `-id`, `-devices`, `-maxmem`, `-host-mem`, `-keep-free`, `-host-page-cache`, `-max-batch`, `-max-queue`, `-kv-cache`; `jitllmd serve -h` lists every flag) |
| `run` | stream a generation from a running daemon |
| `models` | list, describe, load and unload models (`-unload ID -force` closes sessions holding it instead of refusing) |
| `devices` | the hardware and the memory that is actually spendable |
| `sessions` | create, list, describe, reset and close sessions |
| `place` | read and move the CPU/device seam and the pager budget |
| `stats` | engine counters, once or streamed (`-watch`) |
| `service` | `install`, `uninstall`, `start`, `stop`, `status`: jitllmd as this person's background service |

Memory figures (`-maxmem`, `-host-mem`, `-keep-free`, the `-devices`
maximum and floor) are bytes (`8G`) or a percent of the device's total
memory (`50%`, `cuda:0=10%,cpu=5%`), as in `jitllm run`: a share of a card
is of the total its driver reports, a share of the host of the total the
server reads, which the cgroup and the NUMA node bound, each resolved once.
`jitllmd models -load ... -maxmem 50%` and `jitllmd place -maxmem 50%` send
the percent (`page_budget_percent`, `budget_percent`) and the server
resolves it against its own host. `jitllmd devices` prints each floor in
bytes and the percent asked beside it (`Device.keep_free_percent`); in the
library, `server.Config.HostBudget` and `gpu.KeepFree` take a `sched.Mem`.
Every model's tier spends a card through one pool registry, and every
model's instance keeps the host's floor through one `engine.PageFloor`, so a
card's floor and the host's are each kept once across the models: the
shortfall is divided between them, not given back by each.

### The `/api` wire format

A client of the `/api` routes (a model's name, its `messages` or `prompt`, an
`options` object) runs unmodified. Each route builds the same `GenerateOptions`
or `EmbedOptions` as the OpenAI routes and calls the one generate or embed path.

- **Streaming is the default** (`"stream": false` turns it off): one JSON object
  a line (`application/x-ndjson`, not SSE), each carrying `model`, `created_at`,
  `done` and a piece of `message.content` (`/api/chat`) or `response`
  (`/api/generate`). The last has `done: true`, `done_reason` (`stop` or
  `length`) and `total_duration`, `load_duration`, `prompt_eval_count`,
  `prompt_eval_duration`, `eval_count` and `eval_duration`, in nanoseconds.
  Errors are `{"error": "..."}`.
- **The draw.** A request that sets no option draws as the container states
  (what `jitllm run` draws), or, for a container stating none, at the format's
  documented defaults (temperature 0.8, top_k 40, top_p 0.9, repeat_penalty 1.1
  over 64 tokens). Each option replaces one field: `temperature`, `top_k`,
  `top_p`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n` (-1 the
  context, 0 off), `presence_penalty`, `frequency_penalty`, `mirostat`,
  `mirostat_tau`, `mirostat_eta`, `seed`, `num_predict` (-1 or -2: no limit) and
  `stop`. The options about resources (`num_ctx`, `num_batch`, `num_gpu`,
  `main_gpu`, `num_thread`, `num_keep`, `use_mmap`, `use_mlock`, `numa`,
  `low_vram`, `f16_kv`, `vocab_only`, `logits_all`, `embedding_only`) are
  accepted and not read: placement is the server's. `tfs_z` other than 1,
  `penalize_newline: true` and any other name are refused by name.
- **Prompts.** `/api/generate`'s prompt is a user turn of the model's own chat
  template, with `system` before it; `raw: true` sends it as it is, and a model
  with no template is prompted with the text as it is. `template` (the server
  renders the model's own), `suffix` (fill-in-the-middle is `/infill`'s) and
  `context` (send the conversation to `/api/chat`) are refused; the reply
  carries no `context`.
- **Reasoning.** `think: true` or `false` reaches the model's chat template as
  `enable_thinking`, and `"high"`, `"medium"` or `"low"` as `reasoning_effort`
  (any other value is refused). The reply's reasoning comes back apart from
  its answer, in `message.thinking` (`thinking` on `/api/generate`), as
  [Reasoning](#reasoning) describes.
- **Structure, tools and pictures.** `format: "json"` holds the reply to a JSON
  object and a JSON Schema object to the schema, as `response_format` does.
  `tools` (the OpenAI shape) go to the model's template and the calls come back
  as `message.tool_calls`, their `arguments` an object; a `tool` turn names its
  function with `tool_name`. `images` (base64, in a message or on
  `/api/generate`) reach the vision tower within the picture limits above.
- **Loading.** A request with no messages or an empty prompt loads the model
  (`done_reason: "load"`). `keep_alive` (`"5m"`, or seconds) unloads the model
  that long after the reply, `0` at once (`done_reason: "unload"` on an empty
  prompt), a negative value never; without it the model stays loaded, as every
  other route leaves it. `/api/ps` lists the loaded models with the bytes their
  instance holds on a device and when `keep_alive` unloads them.
- **The library.** `/api/tags` lists what a request may name (the `/v1/models`
  list, each alias an entry), with the container's size, weight type and
  parameter count; a name ending `:latest` also names the model without it.
  `/api/show` gives the default chat template (Jinja), the stated draw as
  `parameters`, the widths and the capabilities. `/api/copy` adds `destination`
  as an alias of `source`; `/api/delete` drops an alias, or, given a container's
  own name, unloads it and deletes the file from the models folder. `/api/pull`
  imports the model from the server's model stores (`-store`, below), again
  only when its layers changed, and answers `success`, or `success` for a model
  the server already has; a name neither holds is a 404: it downloads from no
  registry. `/api/tags` also lists what the stores hold and the folder does not
  yet, with the layers' size and `format: "gguf"`. `/api/embed` returns unit-length vectors,
  `/api/embeddings` the pooled row as it is.

## Who can reach it

The server is for the machine it runs on until told otherwise.

- **Address.** `-addr` defaults to `localhost:4242`, loopback only: the server
  listens on `127.0.0.1:4242` and `[::1]:4242` (the second where the host has IPv6), so
  a client that resolves `localhost` to either reaches it, and never on `0.0.0.0` or
  `::`. Clients dial `localhost` at its loopback addresses only. An address
  with no host (`:4242`) or a non-loopback one opens the server to the network;
  `serve` then prints a warning unless an API key is set, and another while
  the key would cross the network over plain HTTP.
- **TLS.** `-tls-cert cert.pem -tls-key key.pem` serves HTTPS with that
  certificate (chain) and key. `-tls-self-signed` makes a certificate at
  start, for `-addr`'s host (every address of the machine's interfaces when
  it names none) and the loopback names, and prints its SHA-256 fingerprint,
  as `openssl x509 -fingerprint -sha256` writes it, beside the URLs, which
  then read `https://`. A client trusts that certificate by adding it to its
  roots, or by pinning the fingerprint. The certificate is made again at
  every start, so a client that keeps one trusts a certificate from files.
  TLS 1.2 is the least version served. An OpenAI SDK that refuses to send a
  key over plain HTTP off loopback connects over this.
- **API key.** `-api-key KEY` (or `JITLLM_API_KEY`, which only the command
  reads) makes every route but `/healthz`, `/health` and `/v1/health` require
  `Authorization: Bearer KEY`; `/v1/messages` also takes `x-api-key: KEY`, as
  the Anthropic SDKs send it. The key is compared in constant time. A refusal
  is a 401 in each API's own error shape: `{"error": {"code": "invalid_api_key",
  ...}}` on the OpenAI routes, `{"type": "error", "error": {"type":
  "authentication_error", ...}}` on `/v1/messages`, and
  `{"code": "unauthenticated", ...}` on the Connect routes.
- **Host header.** Bound to loopback, the server answers only requests whose
  `Host` is its own address, `localhost`, `127.0.0.1` or `[::1]`: a web page that
  points its own DNS name at `127.0.0.1` (DNS rebinding) gets a 403.
- **Origin.** A browser sends an `Origin` header; a request whose origin is
  not a loopback one is refused with a 403 unless `-allow-origin` lists it
  (`-allow-origin https://app.example.com`), which also answers its CORS
  preflight. Clients that send no `Origin` (the SDKs, curl, the jitllm
  programs) are unaffected.

The clients send the key when they have one: `jitllm` and `jitllmd` verbs take
`-api-key` (default `JITLLM_API_KEY`); the window and the terminal app read
`service_key` (the key to ask a jitllmd with) and `api_key` (the key their own
API requires) from the settings file, and `JITLLM_API_KEY` for either. Both
settings screens have a masked field for each (with a show toggle); a blank field
is no key, and the file is written private (mode 0600). The settings file records
an address only when you type one: empty means the default.

## Reasoning

A reasoning model's chat template takes variables that set how it reasons:
Qwen3's `enable_thinking`, gpt-oss's `reasoning_effort`, and whatever else a
template reads. `/v1/chat/completions` hands `chat_template_kwargs` (an
object) and `reasoning_effort` to the template as its variables, as
`apply_chat_template` takes keyword arguments; `/api/chat` and
`/api/generate` hand it `think`, `/apply-template` takes the first two, and
the Connect API takes `ChatPrompt.template_vars`, a map of `TemplateValue`
(null, bool, int, float, string, list or map; a whole number stays whole, and a
value with no kind set is refused), beside `ChatPrompt.think`, the `Think`
enum (`THINK_ON` and `THINK_OFF` set `enable_thinking`, `THINK_LOW`,
`THINK_MEDIUM` and `THINK_HIGH` `reasoning_effort`). A template that reads
none of them renders as without them. A name the render binds itself
(`messages`, `tools`, `add_generation_prompt`, the special tokens) is
refused, and so is a variable given both ways with two values
(`reasoning_effort` and `chat_template_kwargs.reasoning_effort`, or `think`
and `template_vars`).

```sh
curl -s localhost:4242/v1/chat/completions -d '{"model": "Qwen3-0.6B-Q8_0",
  "messages": [{"role": "user", "content": "hi"}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

A reply's reasoning is the text between the marks the model's container
states (its tool form's `ThinkOpen` and `ThinkClose`, `<think>` and
`</think>` where it states none), found in the reply's raw text, so a mark
written in a control token is found too. A reply starts inside a block when
the rendered prompt opened one. The OpenAI route answers the reasoning in
`message.reasoning_content` (`delta.reasoning_content` when streaming) and
the answer alone in `content`; tool calls are read in the answer only, and
stop strings are matched in it. A prompt that writes the block already
closed (`enable_thinking: false`), or a template that writes none, leaves
the reply as it is. `/v1/completions`, `/v1/messages` and `/completion`
return the text as the model wrote it.

## The native API and the OpenAI routes

`InferenceService` carries everything the OpenAI routes do, so the CLI, the
window and the terminal app use the native API with every feature. The two are
one path: the OpenAI body and the Connect request build the same
`GenerateOptions` for `Engine.Generate`, and a request is read by the
functions the OpenAI route runs (`oaTools`, `oaToolChoice`,
`oaResponseFormat`, `oaChoiceSeeds`, the sampling check, the tool-call
reader), so a value one refuses the other refuses in the same words, as a 400
and as `InvalidArgument`. `server/parity_test.go` holds the mapping field by
field on a scripted backend, and `server/parity_model_test.go` sends
equivalent requests through both on stories260K and Qwen3-0.6B and requires
the same text, finish reason, usage, log-probabilities and tool calls.

| OpenAI | Connect (`InferenceService`) | Notes |
|---|---|---|
| `model`, `jitllm_session` | `GenerateRequest.model_id`, `session_id` | a model by id, file name or alias; loaded on demand |
| `messages[].role`, text parts | `ChatPrompt.messages[].role`, `content`; `system` | text parts of a turn are joined, on both |
| `image_url` parts (`data:` URL, `http(s)` URL) | `ChatMessage.images[]`: `data` (bytes) or `url` | the same `-image-*` limits and `-image-fetch-allow` policy; `data` and `url` together are refused |
| `tools` | `ChatPrompt.tools[]` (`name`, `description`, `parameters_json`, `strict`) | rendered by the model's own chat template |
| `tool_choice` `none`, `auto`, `required`, named | `ToolChoice.mode` `NONE`, `AUTO`, `REQUIRED`, `FUNCTION` + `name` | a named tool must be declared; `none` withholds the tools |
| `parallel_tool_calls: false` | `ToolChoice.single_call` | at most one call |
| assistant `tool_calls`, `tool` turns | `ChatMessage.tool_calls`, `tool_call_id`, `name` | |
| reply `tool_calls` | `GenerateToolCalls` events; `CompleteChoice.tool_calls` | each call is sent when its markup closes; the text carries none of it |
| `finish_reason` `stop`, `length`, `tool_calls` | `FinishReason` `STOP` or `EOS`, `MAX_TOKENS`, `TOOL_CALLS` | |
| `response_format` `text`, `json_object`, `json_schema` | `ResponseFormat.type`, `json_schema`, `name`, `strict` | `strict` is accepted and always so: the grammar always holds the reply; with `json_schema` or a forced tool call it is refused as one constraint each |
| `logprobs`, `top_logprobs` | `logprobs`, `top_logprobs` (0 to 20) | `GenerateToken.logprob`, `CompleteChoice.logprobs`; the raw distribution; with `echo_prompt`, also one per prompt token, the first null |
| `/v1/completions` `logprobs: N` | `logprobs: true`, `top_logprobs: N` | |
| `n` (1 to 128) | `n` | `GenerateResponse.choice`, `CompleteResponse.choices`; choice `i` samples with seed + `i` |
| `stop` | `stop` | |
| `seed` | `sampling.seed` | |
| `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` | `sampling.temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty` | validated by one function; `top_k: -1` disables |
| `presence_penalty`, `frequency_penalty` | `sampling.presence_penalty`, `frequency_penalty` | non-zero is refused by name on both; `repeat_penalty` is what the engine has |
| `max_tokens`, `max_completion_tokens` | `max_tokens` | |
| `ignore_eos`, `echo` | `ignore_eos`, `echo_prompt` | |
| `jitllm_speculate`, `jitllm_priority` | `speculation`, `priority` | |
| `chat_template_kwargs`, `reasoning_effort` | `ChatPrompt.template_vars`, `think` | a map of `TemplateValue`, the template's variables, and `/api/chat`'s `think` as a `Think`; `ApplyChatTemplateRequest.template_vars` and `think` render with them |
| reply `reasoning_content` | `reasoning_apart`; `GenerateToken.reasoning`, `CompleteChoice.reasoning` | the OpenAI route always sets it apart; a Connect request asks |
| `usage.prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens` | `CompleteResponse.usage`; a `GenerateUsage` event when `include_usage` is set | the prompt is counted once for `n` choices; per choice, `GenerateFinished.cached_tokens` |
| `/v1/models` `max_model_len`, `aliases`, `loaded` | `ModelInfo.default_max_seq`, `aliases`; `ListModels.loaded` and `files` | |
| (none) | `ModelInfo.capabilities`, `ModelFile.capabilities`, `context_length` | `completion`, `chat`, `tools`, `thinking` (the template reads `enable_thinking`: `think` on or off), `reasoning_effort` (it reads `reasoning_effort`: low, medium, high), `json_schema`, `logprobs`, `vision`, `embeddings`; an encoder has `embeddings` alone; a file's come from its header, without loading it |
| `/v1/embeddings` `input`, `dimensions` | `EmbedRequest.inputs`, `dimensions` | an empty input or a negative width is refused in the same words; the vectors are the same bytes |

Left to the surface they belong to: `encoding_format: "base64"` (a transport
choice; the Connect message already carries packed floats), a list of prompts
in one `/v1/completions` request (the Connect client sends one request per
prompt, and the step loop batches them), the Files and Batch APIs, and the
Anthropic content blocks. `GenerateRequest.add_generation_prompt` is the
native default of false where the chat route always sets it: a client sending
a chat sets it. Unlike the OpenAI route, a Connect request with `sampling`
unset runs the session's own sampler (greedy by default); the route's
temperature 1 default is the route's.

A named feature reaches a client through `ServerInfo.features`: `chat_tools`,
`response_format`, `logprobs`, `choices`, `image_url`, `stream_usage`,
`model_capabilities`, `model_placement` and `device_costs` join
`server_info`, `model_aliases`, `model_enable` and `on_demand_load`. `server/client.Conn.Has` asks for one.

## Models by name, loaded on demand

Every `.jlm` in the models folder (`-models`) is available by name: its file
name, with or without `.jlm`, or an alias. A request naming one that is not
loaded loads it, under its file name as its id, with `-devices` (auto by
default), `-gpu-layers` and `-sessions`; the folder is read at each lookup,
so a container converted into it is there for the next request. A model that
does not fit pages (that is the design); a load that fails answers with the
model, its size and the host budget it was opened against. `-on-demand=false`
turns this off. `GET /v1/models` lists the loaded models and then the
available ones (`"loaded": false`), each alias as an entry of its own.

Aliases and enable/disable live in the folder's `jitllm-models.json`, so they
survive a restart and move with the models:

```sh
jitllmd models -alias Qwen3-0.6B-Q8_0=qwen3,small   # several names, unique across the folder
jitllmd models -unalias Qwen3-0.6B-Q8_0=small
jitllmd models -disable qwen3   # listed, never loaded on demand; `models -load` still loads it
jitllmd models -enable qwen3
jitllmd models                  # loaded, then on disk with their aliases and state
```

A model store (`-store DIR`, repeatable, searched in order; default
`$JITLLM_STORES`, a path list) adds the models it holds: a request naming
`model:tag` that the folder does not hold and a store does imports it into the
folder, converted once as `jitllm import` does (the CLI's docs say what is
carried), and loads it. The first request waits for the conversion; later ones
find the container. `-on-demand=false` turns this off too.

The same is `ModelService.SetModelOptions` on the Connect API, and
`ListModels` carries each file's `aliases`, `disabled` and loaded `model_id`.
`jitllmd models -load` and `-unload` work as before.

## Models on the cards

The orchestrator gives the cards to the models that are generating: a
generate offers its model's blocks on the CPU to the model's cards, and when
they decline it demotes the least deserving idle models and offers again.
`jitllmd serve -orchestrate=false` turns it off.

A demoted model's blocks go to another device **its own load named**: first
a card of its own that the model being promoted does not hold -- with their
history, so the conversation carries on there -- and only then the CPU,
where its devices list it (its head and scratch go back to the card's pool
with them). No device is a default: a model loaded on cards alone
(`-devices cuda:0,cuda:1`, no `cpu`) is a victim like any other and gives up
the contended card for another of its own. Each victim is asked once per
promotion, because one demotion already takes its blocks off every card it
may leave. The move log names the device each move went to.

A history is a reason too. When a card cannot grow the history of a model
it holds, the orchestrator demotes the least deserving idle model on that
card, one at a time, before any of the talking model's own blocks leaves it.
This happens mid-answer as well as at a generate's start. A model demoted
this way stays where that move put it while the model it gave way to is
generating, so two models do not swap one card token by token. It comes back at its first
generate after that, or on `PlaceModel`. `Config.NoHistoryRoom`
(`jitllmd serve -history-room=false`) turns this off, and the talking
model's blocks then go to the CPU instead. A keep or a pin holds a model or
a session on its card against it.

A caller reaches the same moves by model, in Go on `server.Engine` and on
`PlacementService`:

| Go | Connect | `jitllmd` | What it does |
|---|---|---|---|
| `Engine.PlaceModel(id) (int, error)` | `PlaceModel` | `place -model M -promote` | places the model as a generate's promotion does, demoting less deserving models; returns the blocks on a device after |
| `Engine.DetachModel(id) (int, error)` | `DetachModel` | `place -model M -detach` | takes the model off every card, its head and the scratch it reserved there with its blocks; waits for its generates |
| `Engine.SetKeep(id, bool) error`, `LoadedModel.Keep()`, `LoadOptions.Keep` | `SetModelKeep`, `ModelInfo.keep`, `LoadModelRequest.keep` | `place -model M -keep`, `models -load F -keep` | the model is never a demotion victim: every session of it, those opened later among them, and a model with no session |
| `Session.Pin()`, `Unpin()`, `Pinned()` | `SetSessionPin`, `Session.pinned` | `place -session S -pin` | the session is never a demotion victim; `SetPlacement` and `RelocateBlocks` pin it too |

Both moves run for a model with no session: one that only decides, and an
encoder, which cannot have one. `Engine.SetDeviceBlocks(s, 0)` moves blocks
alone and leaves the head and the scratch on the card; `DetachModel` gives
the card back. Neither a keep nor a pin stops a promotion: a move takes only
the blocks whose place changes, so promoting a model already on its card
moves nothing. A load that names the CPU alone or caps its device blocks is
left where it is by the orchestrator; `PlaceModel` keeps its cap.
`LoadedModel.Pinned` is a different thing: a host page budget (`Engine.Pin`).

Each device carries what the estimator prices it with: `DeviceInfo.Hardware`
is the hardware model the cost table keys it on (a card's name without its
ordinal or architecture; the CPU's model, which is also the CPU entry's
name), and `DeviceInfo.Profile` its `cost.Profile`: the tune store's
measurement of the device where it holds one (`-tune-store`,
[devices.md](devices.md#measured-once-then-kept)), else the table's row, nil
where neither has one. `LoadedModel.Profiles()` is the same for the devices a
model runs on, the CPU first. On the wire they are `Device.hardware`,
`Device.cost_profile` and `ModelInfo.device_costs`; `jitllmd devices` and
`jitllmd models M` print them.

## The service

`jitllmd service install` runs `jitllmd serve -addr localhost:4242 -models
<the models folder>` in the background, now and at every login, restarted
after a crash and not after a clean stop. Loopback only: nothing is opened to
the network unless `-addr` says so. `jitllmd service install -api-key KEY`
(default `JITLLM_API_KEY`) writes the key into the service's arguments, in a
file only the user can read.

A service installed by an earlier release listens on `127.0.0.1:8080` and keeps
doing so: only `jitllmd service install` rewrites the unit. Clients that find
nothing on `localhost:4242` look at `127.0.0.1:8080` too, and use a jitllmd
that answers there (an open port is not enough: it must return the capability
manifest, or `ServerInfo`). They say once that the service runs on the old
port; `jitllmd service install` moves it to `localhost:4242`. An address given
with `-addr` or in the settings is never swapped for the old one.

| System | What runs it | Log |
|---|---|---|
| Linux | systemd user unit `~/.config/systemd/user/jitllm.service` | `journalctl --user -u jitllm` |
| macOS | launchd agent `~/Library/LaunchAgents/org.jitllm.service.plist` (the app's "start the server at login" writes the same one) | `~/Library/Logs/jitllm/jitllmd.log` |
| Windows | `%LOCALAPPDATA%\jitllm\jitllmd-login.vbs` under the user Run key (the installer's "start the server at login" calls `jitllmd service install`) | `%LOCALAPPDATA%\jitllm\jitllmd.log` |

`install.sh` installs the service on Linux when it installs jitllmd
(`--no-service` or `JITLLM_NO_SERVICE=1` skips it). `jitllmd service status`
shows whether it is installed, the address, the version, the models folder
and the loaded models. On Linux, `loginctl enable-linger` keeps it running
without a login session.

The Connect API is defined in [`proto/jitllm/v1`](../proto/jitllm/v1/).
