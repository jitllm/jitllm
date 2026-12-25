# Memory and placement

[Back to the README](../README.md)

## Memory and placement

A model's full size does not have to fit in RAM or VRAM. jitllm keeps what is
needed resident and re-reads what it evicted from the container.

```sh
# Every GPU, with the CPU running the blocks that are not placed.
./jitllm run -devices all -chat models/smollm2.jlm "Hello"

# A 4 GiB host weight budget.
./jitllm run -devices cpu -maxmem 4G models/model.jlm "Hello"

# A budget per device; jitllm hardware lists the device ids.
./jitllm run -devices cuda:0=3G,vulkan:1=8G models/model.jlm "Hello"

# Stream every block (*) through cuda:0's slots (~); ! would pin it instead.
./jitllm run -devices cuda:0=2G -placement '*=cuda:0~' models/model.jlm "Hello"

# Two devices, each holding a range of blocks. Name both in -devices; a block
# (its attention, KV history and FFN) runs on one device. The terminal chat
# (Settings, "Block placement") and the desktop app (Devices, "Block
# placement") take the same map.
./jitllm run -devices cuda:0,vulkan:0 -placement 0-15=cuda:0,16-31=vulkan:0 models/model.jlm "Hello"

# Reuse the KV cache of earlier prompts that share a prefix.
./jitllm run -chat -kv-cache models/kv-cache -n 128 models/smollm2.jlm "Explain a solar panel."
```

| Flag | Meaning |
|---|---|
| `-maxmem MEM` | host weight residency budget (default: what the cgroup or the machine has, less headroom) |
| `-vram MEM`, `-devices dev=MEM` | device weight budgets (default: what each device reports free, less headroom) |
| `-keep-free FLOOR` | memory to leave free: one figure for every device and the host (`2G`, `10%`), or per device (`cuda:0=2G,cpu=5%`); `-devices cuda:0=12G/2G` (or `=80%/10%`) gives one card a maximum and a floor, `cpu=/4G` the host a floor |
| `-host-page-cache SIZE` | host memory kept for pages no instance holds (default `auto`; `off`, bytes, or a percent of the host); `$JITLLM_HOST_PAGE_CACHE` |
| `-placement MAP` | where each block and the head run, per block or range |
| `-gpu-layers N` | cap the blocks offered to the devices |
| `-gpu-grow` | start on the CPU and move blocks onto the device while serving |
| `-relocate` | when the device cannot grow the context, hand its last block to the host |
| `-tune-seam` | measure whether fewer device blocks are faster, and move the seam |
| `-kv-cache DIR`, `-kv-cache-max BYTES` | the prefix cache and its size (default 8 GiB) |

Every memory figure (`MEM`, `FLOOR`) is bytes (`3G`, `512M`) or a percent of
that device's total memory (`80%`, `12.5%`). A percent is resolved once, when
the device opens, against the total its driver reports, and for the host
against the total the engine reads, which the cgroup and the NUMA node bound;
from then on everything is compared in bytes. A bare percent is per device,
so `-keep-free 10%` keeps a tenth of each card and of the host free. A
maximum or a floor of 100% or more is refused, and so is a percent of a device
that reports no total memory.

`-maxmem` is every weight byte the host holds, not only the paged blocks: a
model's embedding, output projection and norms are read once and stay, and
they come off the budget before any block page does. On a model with a large
vocabulary they are a sizeable share of it -- 217.8 MB on
Llama-3.2-1B-Q4_K_M, against 38.9 MB a block page -- so a budget inside them
leaves the blocks one frame and reads every one of them on every token.

A floor is memory the device does not have: its budget is planned from what
it has free less the floor, and a maximum caps that. While the model runs,
jitllm reads each floored device's free memory every second. When another
process takes memory and a card drops below its floor, the card's budget
falls and its blocks move to the CPU, or page through the card when the CPU
is not listed. When the host drops below its floor, its page budget falls and
pages are evicted. When the memory comes back, the budgets rise again and the
blocks return to the card. A card is one floor however many models spend
it: `jitllmd` opens every model's tier with one `gpu.PoolRegistry`, so the
card's free memory is read once a second and the shortfall, or the memory
that came back, is divided between the models in proportion to what each
holds. A library caller putting several tiers on one card passes them the
same registry (`gpu.WithPoolRegistry`); without it each tier reads the card
alone and gives back the whole shortfall. A tier a second model is given on
a tier's devices (`gpu.GPU.ForModel`) keeps its parent's floors and shares
its cards' pools, so it is part of the same plan. The host is one floor the
same way: `jitllmd` gives every model's instance one `engine.PageFloor`, so
the host's free memory is read once a second and the shortfall divided
between the models' page budgets in proportion to the frames each holds. A
library caller holding several instances passes them the same one
(`engine.WithPageFloor`); without it each instance reads the host alone and
gives back the whole shortfall. `jitllm doctor -keep-free ...` and `jitllmd devices`
show each floor and the budget it gives, in bytes, with the percent asked
beside it where it was one.

## The host page cache

A page no instance holds -- a block a card took, a page an instance's budget
evicted, the working set of an instance that closed -- stays in host memory
when there is room for it, so a card refilling its slots, a later instance
or a second model takes it back without reading the file. There is one cache
for the process, shared by every model and whatever devices each lists,
`-devices` without `cpu` included: it is the process's memory, not the CPU
device's.

Its size is `-host-page-cache` (jitllm `run`, `$JITLLM_HOST_PAGE_CACHE`;
`jitllmd serve`, and at run time the `SetHostPageCache` call): `auto`, the
default, is the room the host's weight budget leaves past what the
instances hold and the devices reserve; `off` is none. A page stays by its
heat, how often a token, a picture or a selection used it, halved every
minute so an idle model's pages cool; when the cache is full, a page comes in
only over a colder one. It gives way before anything else: an instance's
page-in past the host's budget takes the cache's pages first, and below a
`-keep-free` floor the cache gives its memory back before any instance's
page budget moves, and grows back last. Where a card's backend imports host
memory (CUDA), the cache's expert pages stay page-locked for it. `jitllm run`
prints the cache's line after the pages line; `jitllmd stats` reports it as
`host_page_cache`.

```sh
# Keep 2 GiB free on every card and 4 GiB on the host while serving.
./jitllm run -keep-free 2G,cpu=4G models/model.jlm "Hello"
# At most 12 GiB of cuda:0, and never less than 2 GiB of it free.
./jitllm run -devices cuda:0=12G/2G,cpu models/model.jlm "Hello"
# A tenth of every card and 5% of the host free; cuda:0 at most 80% full.
./jitllm run -keep-free 10%,cpu=5% -devices cuda:0=80%,cpu models/model.jlm "Hello"
```

When a conversation's history outgrows a card that nothing else on it can
give way to, room is made one of two ways: blocks move to the CPU with their
history, or the history's oldest pages go to host memory and are read back
in passes at every step. By default the first shortage times a few decode
steps under each and keeps the faster, blocks unless history in host memory
is faster by 5%; the answer is kept in the tune store for that card, the CPU
beside it and the model's shape, and history in host memory is timed again
whenever its pages there have doubled. Either way the instance settles: a
block comes back only for room nothing sent home to make. `jitllmd -outgrow
cpu|home|measured` and `JITLLM_OUTGROW` for `jitllm` force the choice
(`engine.WithHistoryRoom`).

Shared CPU/GPU memory (an integrated GPU, Apple silicon) is counted once.
Paging trades memory for reads, so a fast SSD helps when weights exceed RAM.
