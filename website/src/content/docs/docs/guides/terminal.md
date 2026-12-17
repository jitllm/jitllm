---
title: The terminal app
description: Chat with a model, choose one, download one and move its blocks between the CPU and the GPU, all from a terminal.
---

The terminal app is the desktop app's screens in a terminal: chat, models, discover, the engine and settings, over the same engine as `jitllm` and `jitllmd`. It runs the engine in its own process, works over SSH, and shares its settings and saved chats with the [desktop app](/docs/guides/desktop/), so a chat started in one is in the other's list.

## Install and run

Install it with the [install script](/docs/install/#from-a-script):

```sh
curl -fsSL https://jitllm.org/install.sh | sh -s -- tui
jitllm-tui models/qwen3.jlm
```

On Windows, set `$env:JITLLM_PROGRAMS = "tui"` before the PowerShell line. Its archive, `jitllm-tui_<version>_<os>_<arch>`, is also on the [latest release](https://github.com/jitllm/jitllm/releases/latest). It is a separate Go module; to build it from source:

```sh
cd jitllm/tui
go build -o "$(go env GOPATH)/bin/jitllm-tui" .
```

With no model it opens on the Models screen. The flags override a setting for this run only:

| Flag | Default | What it sets |
|---|---|---|
| `-chat` | the setting | apply the model's chat template; `-chat=false` is a raw completion |
| `-device SPEC` | the setting | where to run, in the [device grammar](/docs/guides/devices/#the-device-grammar) |
| `-ctx N` | the setting | the context length |
| `-models DIR` | the configured folders | list this folder instead |
| `-mouse` | off | scroll with the mouse wheel; the terminal's own text selection then needs shift |

The app paints its own background, so it looks the same whatever your terminal's theme is. Use a terminal with 24-bit colour.

## Getting around

`F1` to `F5` (or `alt+1` to `alt+5`) switch between Chat, Models, Discover, Engine and Settings, and `esc` goes back to the chat. `ctrl+k` opens the command palette: type to filter every action the app has, including switching or closing an open model and moving the seam. The bottom line always lists the keys the current screen takes. `ctrl+c` quits.

## Chat

<img src="/shots/tui-chat.png" width="1430" height="880" alt="The terminal app's Chat screen: a reply with its reasoning folded, and the engine panel with the decode rate, the blocks and memory" />

The saved chats, the transcript, the prompt, and at the right the engine: the open models, the decode rate, which blocks run where and how full each memory is. Above, Qwen3-30B-A3B, a 30B mixture of experts, answers on a laptop with a 4 GB GPU: one block on the card, the other 47 on the CPU, its experts paged from disk.

| Key | Does |
|---|---|
| `enter` | send |
| `ctrl+j` or `alt+enter` | a new line in the prompt |
| `↑` `↓` | earlier and later prompts |
| `esc` | stop the reply, or clear the prompt |
| `ctrl+t` | show or fold the reasoning |
| `ctrl+y` | copy the last reply |
| `ctrl+n` | a new chat |
| `ctrl+↑` `ctrl+↓`, or `⌥↑` `⌥↓` (`alt`) | the previous and next chat; on macOS, where Mission Control takes `ctrl+↑`, use Option |
| `pgup` `pgdn` | scroll the transcript |

A prompt starting with `/` is a command, completed with `tab`:

| Command | Does |
|---|---|
| `/new`, `/delete` | start a chat, delete this one |
| `/chat`, `/completion` | the chat template on or off |
| `/system <text>` | set the system prompt |
| `/temp <value>` | set the sampling temperature |
| `/seam <blocks>` | put that many blocks on the device |
| `/think`, `/copy` | fold the reasoning, copy the last reply |
| `/models`, `/engine` | open that screen |
| `/quit` | leave |

## Models

<img src="/shots/tui-models.png" width="1430" height="880" alt="The terminal app's Models screen: the converted models with their quantization and size, and the selected model's details" />

The `.jlm` files in your model folders and the GGUF and safetensors files beside them, with what each is, its quantization and size, and which are open. The selected file's details are read from its header without loading it: architecture, blocks, width, context, vocabulary, page size, and whether it carries a chat template and a vision segment. `enter` loads a container, converts a source into one, or rebuilds a container an older version wrote; `ctrl+x` unloads it. Several models stay loaded at once, each tagged **loaded** here and marked in the chat's sidebar; loading another unloads nothing, and only `ctrl+x` (or **Unload** in the command palette, which also offers **Chat with** for each) removes one. Type to filter.

## Discover

<img src="/shots/tui-discover.png" width="1430" height="880" alt="The terminal app's Discover screen: the catalog ranked for this machine, with whether each model fits on the GPU or in memory" />

The [catalog](/docs/reference/models/#the-catalog), ranked for this machine after the app measures it: whether each model fits on the GPU, fits in memory or pages from disk, and the speed to expect. `<` and `>` move the ranking from fastest to smartest. `enter` downloads a model and converts it into a `.jlm`, or loads it when it is already on disk.

## Engine

<img src="/shots/tui-engine.png" width="1430" height="880" alt="The terminal app's Engine screen: every block of the model, which runs on the GPU and which on the host, the decode rate over time, memory and the pager" />

Every block of the open model and where it runs, the decode rate over the last seconds with its bandwidth and bytes per token, how full each memory is, and what the pager has read. `→` moves one more block onto the device and `←` brings one home; `home` puts every block on the host and `end` every block on the device. The conversation keeps going across a move: the KV cache and any recurrent state move with the blocks. See [Devices and placement](/docs/guides/devices/) and [Memory and paging](/docs/guides/memory/).

## The relocation demo

`jitllm-tui demo relocate` connects to a running `jitllmd` and shows, while a reply streams, a column for the host and one for each device the model was loaded on, with the model's blocks in the column they run in and a bar on each for the history it holds. Moving blocks makes them slide to their new column; a banner reports what the service said about the move (blocks, history moved, the pause between two tokens, the path, whether the output projection followed) and how many prompt rows were recomputed, which is the growth of the session's `tokens_prefilled` across the call.

```sh
jitllmd serve -load model.jlm -devices cuda:0,vulkan:1
jitllm-tui demo relocate -model model.jlm
```

`m` moves every device block to the next device, `h` brings them home, `1`-`9` move one ninth of the blocks, `a` streams a long reply and moves at tokens 80 and 160, `g` streams one without moving, `s` stops it. A move to or from the host waits for the reply to end, as the service takes the session for it.

## Settings

The same settings as the desktop app, in the same file: sampling, the seed, the chat template, the system prompt, the prompt cache on disk, the devices, the context and the model folders (the first is where conversions go). `tab` and `shift+tab` move between fields, `enter` on the last field saves, and `esc` throws the changes away.

## Which engine

Like the desktop app, the terminal app uses a `jitllmd` that answers at the service address first (the settings file's, the login service's `localhost:4242` by default) and runs its own engine only when none does. `--connect addr` connects to that address and nothing else; `--embedded` always runs the app's own engine.

The right end of the bottom line always says which: `Service · localhost:4242 (jitllmd 0.9.0)`, `Embedded · API off` or `Embedded · API on :4242`. The command palette (`ctrl+k`) lists it too, and opens Settings from it. A service that stops answering turns the badge red with `not answering` and the palette offers to reconnect; the app never switches to an engine of its own.

Turning the API on where a `jitllmd` already answers is refused, naming the `--connect` address instead, and running embedded beside a `jitllmd` says that the two share the GPU's memory.

The screenshots on this page are the app running Qwen3-30B-A3B for real, in a 130-column terminal.
