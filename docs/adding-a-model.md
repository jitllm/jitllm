# Adding a model

[Back to the README](../README.md)

jitllm has no code per model family. A family is described by a statement:
JSON files in `convert/` that say what its config keys mean, where its tensors
go and which ops its blocks run. The converter reads the statement and writes
it into the `.jlm` container. From there on, the engine runs ops, and never
asks which family it is running.

This page explains that design and walks through adding a model.

## Models are statements, not code

The usual way to support a model is to branch on its architecture name. Each
family gets a hand-written graph builder, and the forward pass checks which
family it is in to pick a norm, a rotary layout or a router. Every new family
adds a builder and a set of branches, and they spread through the loader, the
runtime and the kernels. Early versions of jitllm worked this way too, with a
Go block builder that built each family's graph. That builder has been
removed.

jitllm now works like this:

- **What a family's reference implementation does is data.** Its config keys,
  tensor names, tensor reshapes, block graph, the parts outside the blocks,
  its stop strings, its router and its rotary scaling are all written in the
  converter's JSON files.
- **Only the converter knows architecture names.** The container, `model/`,
  `engine/`, the devices and the composer never see one. The converter uses
  the name a source file gives to pick its statement, and that is all.
  `internal/srcgate.TestNoFamilyCode` enforces this. It fails when code under
  `model`, `engine`, `nn`, `composer`, `graph` or `backend` imports the
  converter or branches on a family's name, or is named for a family, and when
  `format/jlm` declares an architecture. A name is any the converter lists: an
  architecture, a projector's label or a safetensors class.
- **Adding a model means writing its statement**, plus any op it needs that
  the engine does not have yet. A missing op is a new generic op that every
  model can use, never code for one family.

This is what lets one engine generate kernels for every device, page and
relocate blocks, and batch sessions without knowing anything about the model.
All of that machinery works on ops, so it covers a new family as soon as the
family is stated.

## From statement to kernels

```mermaid
flowchart LR
    S[GGUF or safetensors] --> C[Converter]
    J[convert/*.json] --> C
    C --> M[.jlm: config, flags, block graphs]
    M --> O[model.Open: graphs of ops]
    O --> K[Composer: kernels per device, at placement]
```

1. **The converter** (`convert/`) picks the library file that states the
   source. It evaluates the file's expressions against the source's config,
   maps and reshapes the tensors, and builds each block's graph from the
   file's ops. It writes the container's config and flags, and every distinct
   block graph (`jlm.BlockGraphs`, each encoded with `graph.Encode`). The
   graph each name converts to is `convert.GraphOf(name)`.
2. **`model.Open`** reads only the container. It decodes each block's graph
   (`graph.Decode`) and builds the graphs of the head and the input rows from
   what the container states. If a block uses a feature the op language does
   not cover, it gets no graph, and `Model.Uncovered` says which feature, by
   name.
3. **The composer** (`composer/`) turns a model and its placement into the
   kernels each device runs and the plan that launches them. Each graph is
   split into primitives. Each primitive is generated as plain IR, rewritten
   by the composer's passes, and lowered by the device's backend: machine
   code on the CPU, and PTX, SPIR-V or MSL on CUDA, Vulkan or Metal. This
   happens when an instance is made, relocated or tuned, never during a token
   (see the JIT principle in [the runtime overview](runtime.md#the-five-principles)).

A container written before format v31 stores an architecture code. When it is
opened, that code is read as an opaque number and mapped to the statement it
stands for (`jlm.Stating`, `convert.LegacyStated`). Nothing after that step
uses the number.

## The statement files

Every file is embedded in the binary, so the built-in library needs no files
at run time.

| File | What it states |
|---|---|
| `convert/models/*.json` | Each file states some GGUF architectures or safetensors classes: their config, their tensors and, where the file has one, the block graph they run |
| `convert/models/*.jinja` | A chat template that a model file's `template` key names, for a release that ships none |
| `convert/front.json` | The parts outside the blocks, each a list of ops: `embed`, `head`, `outnorm`, `pool`, `given`, `pointer`, `predict_entry`, `mark`, `joint`, `tag` |
| `convert/projectors.json` | Vision towers, by `clip.projector_type`: preprocessing steps, the tower's entry, block and head as ops, and the picture markers. It also holds audio fronts and motion denoisers |
| `convert/towertensors.json` | Each projector's tensor names, and the tower tensors no graph reads, with the reason |
| `convert/tensornames.json` | GGUF tensor names and their roles in the container. A name it does not list is refused rather than skipped |
| `convert/rotary.json` | Rotary scaling methods (`linear`, `yarn`, `llama3`, `longrope`), each a divisor per rotary pair, written as an expression |
| `convert/generation.json` | Which GGUF keys hold the publisher's sampling defaults |
| `convert/readouts.json` | Decision models' readouts and the option-count bands they were fitted on |
| `convert/toolforms.json` | Tool-call formats, and the conditions under which a chat template uses each |
| `convert/tokenizers.json`, `convert/pretokenizers.json` | The tokenizer kind for each `tokenizer.ggml.model`, and options for pre-tokenizer names |

[docs/models.md](models.md) is generated from these lists. It shows every
architecture, class and projector that converts, and the graph each one
converts to.

## What a model file holds

| Key | Meaning |
|---|---|
| `describe` | The well-known models each name covers. `docs/models.md` prints this line (`convert.Descriptions`) |
| `classes` | The safetensors classes it states (`architectures` in `config.json`). These make up `convert.HFClasses` |
| `gguf` | The GGUF architectures (`general.architecture`) whose files its graph runs. These make up `convert.Architectures` |
| `container` | Per GGUF architecture: stop strings, graph flags, rotary layout, and tensor transforms for that GGUF's own tensor layout |
| `config` | How a safetensors `config.json` maps onto the container's keys: `arch`, `keys`, `vocab`, `head`, `activation`, `rope_scaling`, `window`, `flags`, plus the class's `defaults`, `gating` and `require` |
| `tensors` | Source tensor names mapped to container roles (`block_prefix`, `model`, `block`, `ignore`), with `fuse`, `experts` and the other tables a class needs |
| `graph` | The block as a list of ops (`block`), other files' graphs that some blocks take (`use`), and derived facts (`facts`) |
| `template` | A chat template file in `convert/models`, used when the release ships none |

Three keys guard against configs the reference would compute differently:

- **`defaults`** gives the class's own defaults for keys a `config.json` may
  leave out. A missing key never silently takes some other value.
- **`gating`** states a mixture's router function for the class (`softmax` or
  `sigmoid`). It is never guessed from a missing key.
- **`require`** lists conditions on the config. A config that fails one is
  refused with the reason given. From `kimi_linear.json`:

  ```json
  {"that": "(moe_router_activation_func ?? 'sigmoid') == 'sigmoid'", "else": "moe_router_activation_func is not sigmoid, and KimiLinear routes with a sigmoid"}
  ```

### Expressions

The `config` section uses a small expression language over `config.json`
(`convert/modelexpr.go`). It has paths into the config (`$.key` reads the
file's top level), arithmetic, comparisons, `c ? a : b`, and a few bounded
list functions. It has no loops. A missing key is `null`, and using `null` in
arithmetic is an error that names the key. So a default must be written out:

- `a ?? b` is `b` when `a` is missing or null.
- When both sides are plain config paths, `a ?? b` means one key spelled two
  ways. If both are present and disagree, the config is refused, since there
  is no way to know which one the weights were trained with.
- `a ?? (b)` uses `a`, and falls back to `b` only when `a` is missing. This is
  how a default is read from another key.

Expressions in `graph` and `container` are Jinja expressions. They read the
block's facts: `layer`, `embd`, `heads`, `kv_heads`, `head_dim`, `ffn`,
`rope_at`, `residual_scale`, `sliding` and others. They also read the source's
own keys as `src['...']`, and can check whether the block stores a tensor with
`stored('name')`.

## A worked example: `qwen3.json`

`convert/models/qwen3.json` states Qwen3's dense models: the safetensors
class, and two GGUF architectures. The excerpts below are copied from the
file.

**Who it covers.**

```json
"describe": {"qwen3": "Qwen3 dense; Qwen3-Embedding (pooled)", "qwen3vl": "Qwen3-VL dense text models", "Qwen3ForCausalLM": "Qwen3 dense"},
"classes": ["Qwen3ForCausalLM"],
"gguf": ["qwen3", "qwen3vl"],
```

**The config.** Each container key is computed from `config.json`. The value
after `??` is the class's default:

```json
"keys": {
  "block_count":                      {"uint": "num_hidden_layers ?? 32"},
  "attention.head_count_kv":          {"uint": "num_key_value_heads ?? (num_attention_heads ?? 32)"},
  "attention.key_length":             {"uint": "head_dim ?? 128"},
  "attention.layer_norm_rms_epsilon": {"float": "rms_norm_eps ?? 1e-6"},
  "rope.freq_base":                   {"float": "rope_parameters.rope_theta ?? rope_theta ?? 10000"}
},
"vocab": "vocab_size ?? 151936",
"head": {"tensor": "lm_head.weight", "tied": "tie_word_embeddings ?? false"},
"activation": "hidden_act ?? 'silu'",
```

**The tensors.** Each source name maps to the role the graph reads. Names
under `block` are relative to `block_prefix` plus the block's index:

```json
"block_prefix": "model.layers.",
"block": {
  "input_layernorm.weight":          "attn_norm.weight",
  "self_attn.q_proj.weight":         "attn_q.weight",
  "self_attn.q_norm.weight":         "attn_q_norm.weight",
  "self_attn.k_norm.weight":         "attn_k_norm.weight",
  "mlp.gate_proj.weight":            "ffn_gate.weight",
```

A role can also take a list of tensor primitives (`reshape`, `transpose`,
`slice` and others, in `convert/mjtransforms.go`). For example, `llama.json`
reorders the rotary rows of `q_proj` this way:

```json
"self_attn.q_proj.weight": {"role": "attn_q.weight", "do": [
  {"reshape": ["num_attention_heads ?? 32", 2, -1, "hidden_size ?? 4096"]},
  {"transpose": [0, 2, 1, 3]},
  {"reshape": [-1, "hidden_size ?? 4096"]}]},
```

**The block.** This is the graph. Each op names its inputs, its weights and
its output. A weight name ending in `?` is used only where the block stores
that tensor. An `if` keeps the op only in the blocks where it holds.

```json
{"op": "in",         "out": "x", "width": "embd"},
{"op": "norm",       "in": "x", "w": "attn_norm", "out": "n"},
{"op": "matvec",     "in": "n", "w": ["attn_q", "attn_q.bias?"], "rows": "heads * head_dim", "out": "q"},
{"op": "matvec",     "in": "n", "w": ["attn_k", "attn_k.bias?"], "rows": "kv_heads * head_dim", "out": "k"},
{"op": "matvec",     "in": "n", "w": ["attn_v", "attn_v.bias?"], "rows": "kv_heads * head_dim", "out": "v"},
{"op": "head_norm",  "in": "q", "w": "attn_q_norm", "out": "q"},
{"op": "head_norm",  "in": "k", "w": "attn_k_norm", "out": "k"},
{"op": "rope",       "if": "rope_at", "in": "q", "name": "q.rope", "out": "q"},
{"op": "rope",       "if": "rope_at", "in": "k", "name": "k.rope", "out": "k"},
{"op": "kv_append",  "in": ["k", "v"], "out": "kv"},
{"op": "attend",     "in": "q", "hist": "kv", "w": "attn_sinks?", "out": "att"},
{"op": "matvec",     "in": "att", "w": ["attn_output", "attn_output.bias?"], "rows": "embd", "out": "o"},
{"op": "add",        "in": ["x", "o"], "alpha": "residual_scale", "out": "h"},
```

The feed-forward half follows in the same way: `norm`, the `ffn_gate` and
`ffn_up` matvecs, `act`, the `ffn_down` matvec, `add` and `out`. Qwen3's
per-head norm on q and k, the main thing that separates it from a plain
pre-norm block, is just the two `head_norm` lines. Three more ops (a second
`in`, an `emit` and an `add`) are guarded by `layer < deep_taps`. They add
Qwen3-VL's vision taps to its first blocks, and wherever the guard is false
they are not part of the block at all.

The block step names are listed in `graphSteps` (`convert/blockgraph.go`).
They include `in`, `norm`, `layer_norm`, `head_norm`, `matvec`, `add`, `rope`,
`kv_append`, `attend`, `act`, `routed`, `each`, `concat` and `out`. The
`emit` step reaches any op of the graph language by its name (`kind`), so a
file can use an op that has no step of its own.

**The GGUF side.** A GGUF of architecture `qwen3` gets its own `container`
entry. It sets the stop strings and the graph flags, and splits a fused
`attn_qkv` tensor into the three roles, using sizes computed from the GGUF's
keys:

```json
{"role": "attn_k.weight", "do": [{"reshape": ["size.q + size.k + size.v", "embedding_length"]}, {"slice": [0, "size.q", "size.k"]}]},
```

```json
"flags": {"rope_neox": "true", "qk_norm": "true"}
```

## A new model that reuses existing ops

Often the ops already exist, and adding a model is only JSON.

- **A class whose graph is already stated** needs a file with `classes`,
  `config` and `tensors`, and no `graph`. `config.arch` names the GGUF
  architecture whose graph it converts to. `granite.json` is a whole example.
  Granite is a Llama-style block with four multipliers, and it states them as
  keys the existing graph already reads (`residual_scale` is the `alpha` of
  the block's `add`):

  ```json
  "arch": "granite",
  ...
  "attention.scale": {"float": "attention_multiplier ?? 1.0"},
  "embedding_scale": {"float": "embedding_multiplier ?? 1.0"},
  "residual_scale":  {"float": "residual_multiplier ?? 1.0"},
  "logit_scale":     {"float": "logits_scaling ?? 1.0"}
  ```

  `docs/models.md` shows that `GraniteForCausalLM` converts to the `mixtral`
  graph, which lists `granite` in its `gguf`.
- **A GGUF architecture that runs a stated graph** is its name added to that
  file's `gguf` list and `describe`, plus a `container` entry if its tensors
  or flags need one.
- **A model whose blocks differ** can take another file's graph for some of
  its blocks with `use`. From `classic.json`:

  ```json
  "use": [{"if": "layer >= trunk and layer < trunk + head_blocks", "graph": "prenorm_encoder"}],
  ```

You can try a statement before adding it to the library.
`jitllm convert -model-json my.json <source> out.jlm` converts with your file,
whichever format the source is. The model's own file is read too: for a
safetensors model that is the `model.json` in its directory; for a GGUF it is
named for the file, `<model>.gguf.model.json`, so a statement does not restate
every other GGUF sitting beside it. Both come ahead of the built-in library,
and a statement handed in is held to the same rules as a library file: a
class it states has to be one the `config.json` declares, a GGUF architecture
one the file declares, and a graph it `use`s has to be a graph of the set.

A projector is supplied the same way: `jitllm convert -projectors my.json ...`,
or a `projectors.json` in a safetensors model's own directory. Its entries
merge over the built-in library's rather than replacing it, so a file of one
entry adds one projector, and an entry under a name the library already states
replaces that one. A supplied file states `projectors`, `audio` and `motion`
and nothing else, and its entries state no `code` (that number is what a
container written before the projector's label carried in its place). A
statement naming a projector nothing states is refused at conversion, which
names the projectors that are stated.

## When an op is missing

If the model computes something the op language cannot express, the work is
a new generic op, not a branch for one family:

1. Add the op to the graph language (`graph/`). An op's meaning is fixed for
   a given `graph.Version`: a change of meaning needs a new op or a new
   version, never a reinterpretation of an old one.
2. Give it a step in `convert/blockgraph.go`, or reach it through `emit`.
3. Generate it on every device, starting with a basic generated kernel. That
   means the CPU and each GPU backend, because a feature that reaches only
   one tier takes the model off the others. Nothing is ever computed by a Go
   fallback (the "No Go compute" principle).
4. Gate the kernel against the Go reference in `internal/oracle`, which only
   tests may import.

Until the op exists, the model is refused by name, at conversion or at
`model.Open`. It never runs on a slower path.

## Adding a model, step by step

The bar is [AGENTS.md](../AGENTS.md), RULE 7. Adding an architecture to the
list is a maintainer decision, so open an issue to propose one before you
write a large statement. In outline:

1. **The statement.** Add the model file, or add entries to an existing one.
   Put any family literal its reference hard-codes into the container (a key,
   a flag or a `require`), never into the engine.
2. **A fixture and a golden from the family's own reference**, meaning the
   Python class its `config.json` names in `architectures`. Randomise every
   parameter and every buffer, because a buffer left at zero is often the
   identity and hides a missing feature. The `scripts/*gold.py` scripts build
   fixtures and record goldens. `scripts/hfgold.py` covers the safetensors
   classes, and a new class goes into `engine.TestSafetensorsMatchTransformers`.
3. **A features-are-load-bearing gate.** Remove each feature that sets the
   graph apart, and the gate must fail. Compare values past position 0,
   because a rotation at position 0 is the identity.
   `engine.TestGPTJFeaturesAreLoadBearing` and
   `engine.TestMoEFamilyFeaturesAreLoadBearing` are examples.
4. **Every tier.** Run the CPU on amd64 and arm64, and CUDA, Vulkan and Metal
   with every block on the card, compared against the CPU. Also run a partial
   split that leaves some blocks on the CPU (AGENTS.md, RULE 11c).
   `engine.TestEveryModelRunsGenerated` runs every available model's
   single-token, prompt and batched paths, so a shape with no kernel fails.
5. **The five principles' gates**, with the model added to each gate's list.
   [The runtime overview](runtime.md#the-five-principles) lists the
   principles, and AGENTS.md names their gates.
6. **The census.** `engine.TestTheCensusCoversEveryFeature` fails until a
   model it runs uses every feature the library can state: each op, each
   container field, each projector.
7. **A real checkpoint**, teacher-forced against a reference run, wherever one
   fits on a machine.
8. **Regenerate the generated docs.** CI fails while they are out of date
   (`internal/srcgate.TestModelsDocIsGenerated`,
   `internal/srcgate.TestCapabilitiesDocIsGenerated`):

   ```sh
   go run ./scripts/genmodels docs/models.md
   (cd server && go run ./cmd/gencapabilities)
   ```

[docs/testing.md](testing.md) explains how tests find models, fixtures and
the reference scripts' environment. [docs/checks.md](checks.md) explains how
to find and run the checks a change needs (`go run ./scripts/checks <paths>`).

### What a refusal looks like

A source that no file states is refused at conversion, and the refusal names
what is missing and lists what is stated. A GGUF architecture or a projector
with no statement wraps `convert.ErrUnstated` ("no library file states it"),
which a sweep reads as `convert.ErrNotImplemented`:

```
convert: GGUF architecture "<name>": its graph is not stated over ops in convert/models (stated: ...): no library file states it
```

A safetensors class with no statement is refused the same way, naming the
classes in `architectures` and the classes the library does state. In each
case the fix is a statement to write, not code.

## Tokenizers

Tokenizers are data too. `convert/tokenizers.json` maps a GGUF's
`tokenizer.ggml.model` to a tokenizer kind. Pre-tokenizer pipelines live in
`tok/pretok/table.go`, which `go run ./scripts/gentok tok/pretok/table.go`
generates from each model's own `tokenizer.json`. A `tokenizer.ggml.pre` name
the table does not hold is refused at load. Passing `-tokenizer
tokenizer.json` to `jitllm run` (or `tok.WithTokenizer` in Go) replaces the
named pre-tokenizer with the one in that file, parsed at run time by
`pretok.ParsePreTokenizer`. A chat template is rendered from the model's own
Jinja template, and `jitllm convert -chat-template` can store the
publisher's template in its place.
