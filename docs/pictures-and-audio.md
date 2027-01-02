# Pictures and audio

[Back to the README](../README.md)

A picture or a voice clip is a span of the prompt, not a second model. The
ops that decode it, resize and normalise it, gather its patches or frames
and project them into the language model's width are the model's own, and
the blocks its rows cross page and place like every other block, on the CPU
or a GPU. All of it is generated code, on AVX2, SSE and NEON and on the
cards, held to each family's reference processor.

## Pictures

A model that accepts images is one container: the language model and its
mmproj file convert together.

| Projector | Families |
|---|---|
| `idefics3` | SmolVLM, Idefics3 |
| `mlp` | LLaVA-style models (CLIP or SigLIP encoder and a two-layer MLP) |
| `qwen2vl_merger` | Qwen2-VL |
| `qwen2.5vl_merger` | Qwen2.5-VL |
| `qwen3vl_merger` | Qwen3-VL |
| `glm4v` | GLM-4.1V, GLM-4.5V, GLM-4.6V |
| `kimivl` | Kimi-VL (MoonViT) |
| `hunyuanvl` | HunyuanVL, HunyuanOCR |
| `gemma3` | Gemma 3 |
| `gemma3nv` | Gemma 3n (MobileNet-V5) |
| `gemma4v` | Gemma 4 |
| `internvl` | InternVL 2.5 / 3 (InternViT-300M) |
| `resampler` | MiniCPM-V 2.6, 4.0, 4.5 |
| `janus_pro` | Janus-Pro |
| `pixtral` | Pixtral, Mistral 3 |
| `phi4` | Phi-4-reasoning-vision |
| `llama4` | Llama 4 |

```sh
./jitllm convert -o models smolvlm-256m-instruct models/smolvlm.jlm
./jitllm run -image picture.png -n 128 models/smolvlm.jlm "What is in this image?"

# Your own GGUF pair: the model and its mmproj become one container.
./jitllm convert model.gguf mmproj.gguf models/model.jlm
```

## Audio

An audio projector rides the mmproj beside the picture projector and
converts with it ([models.md](models.md) lists them). From Go, a RIFF WAV
file is read with `engine.ReadWAV` and becomes a span of the prompt with
`Model.ClipSpan`, as a picture does with `Model.PictureSpan`. The server and
the CLI take pictures only; an audio file sent as a picture is refused.
