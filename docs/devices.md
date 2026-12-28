# Supported devices

[Back to the README](../README.md)

## Devices

| Target | What runs |
|---|---|
| x86-64 with AVX2, FMA and F16C | 256-bit generated kernels; AVX-VNNI where the CPU has it |
| x86-64 with SSE4.1 and SSSE3 only | 128-bit legacy-encoded kernels (Atom-class CPUs); below that tier a model is refused by name |
| ARM64 (NEON) | generated A64 kernels, including the SDOT dot product |
| NVIDIA (CUDA) | PTX kernels, tensor-core matrix multiply, captured decode graphs |
| Vulkan | SPIR-V kernels (a software Vulkan device is declined) |
| Apple (Metal) | MSL kernels on unified memory |
| AMD (native, `hip:N`) | AMDGPU kernels generated from the IR, assembled through ROCm's comgr; found when ROCm is installed, **not yet tested on AMD hardware** ([#34](https://github.com/jitllm/jitllm/issues/34)). An AMD GPU also runs through Vulkan with only its driver. |

GPU libraries are loaded at run time through
[`cfunc`](https://github.com/samyfodil/jit) and
[`goffi`](https://github.com/go-webgpu/goffi), with no cgo. One card seen by two
backends is one device (matched by its UUID). `-devices auto` (the default)
measures which backend's device is best and takes it and every other card of
that backend, with the CPU beside them: a model is placed on the fewest cards
that hold it, so one that fits a card stays on it. `all` (or a bare `gpu`) uses
every distinct device, and a bare `cuda` or `vulkan` every device of that
backend, the fastest filled first; `cuda:1`, `vulkan:1`, `hip:1` or `gpu:1`
pins one; `metal` is the system's Metal device; `cpu` uses none. Releases are
built for Linux, macOS and Windows on x86-64 and ARM64.

## Measured once, then kept

jitllm measures each device it uses the first time it meets it, and keeps the
measurement in its tune store. The host CPU is measured at its first
composition, in about 5 s on a Xeon E5-2680 v4. Every card a tier opens is
measured at the open, in about 6.5 s on a V100, all the cards at once. The CPU
is never measured at the same time as a card. The start that measures prints
one line naming what it measures and where it saves it, and later starts read
the measurement. The estimator prices a device from its own measurement ahead
of the hardware table compiled into the build. The table is still used for a
device never measured, and for pricing hardware the machine does not have: a
device is paired with a row by what its runtime states of it -- its
architecture, its multiprocessors, the threads it holds resident, its subgroup
and its memory rate -- and never by its product name, which two different
parts share.

A device the table holds no row of is priced from what it states of itself and
what its architecture's vendor documents: its resident threads, its memory rate
from its memory clock over its bus (or from the host's, where it shares the
host's memory), each class's throughput, and its caches. Such a profile says
`derived` where a measurement says `probe`, and it carries no figure only a
measurement gives -- what a launch costs, what a kernel holds the device for
beyond its work, the caches' rates.

No device is refused. Where a runtime states no memory clock and no bus at all
-- a discrete card under Vulkan, which states neither in core Vulkan nor in
either vendor extension -- the rate its memory serves is measured once and kept
under the card's UUID, with no API and no driver beside it: one physical device
under two backends is one device, so the Vulkan view of a card the CUDA backend
already measured reads that measurement rather than taking another. Where
nothing has measured it and the store measures nothing, the host's rate stands
in until it is, and the profile says so. `jitllm probe` prints where each
profile came from -- a measurement, a documented figure, or a figure standing
in -- and under it the figures the device's runtime states none of.

The store also keeps the tuners' answers: the streamed fill's group count,
page-locked half and direct-send threshold on each card; the seam tuner's
block count when `-tune-seam` decides one; and, in `jitllmd`, how each
model's decode steps compared with their price on each device. Each answer is
kept by device (a card's UUID, a Metal device's IORegistry path; the CPU by
its model, instruction set and workers), by driver (Metal's is the macOS
build), and by the model's or the step's shape. An entry made on another
device or under another driver is never read, and the next measurement
replaces it. A file that does not parse is read as empty. Processes that
share the store take turns measuring, so two starting at once measure the
machine once.

| | |
|---|---|
| `JITLLM_TUNE_STORE=DIR` | where `jitllm` keeps it; unset, `jitllm` under the user's cache directory (`~/.cache/jitllm` on Linux) |
| `JITLLM_TUNE_STORE=off` | keep nothing, measure nothing, and price every device from the table |
| `jitllm probe` | measure the host and every card again, and print what was measured |
| `jitllmd serve -tune-store DIR` | the same for the server (`off` keeps nothing on disk, and measures only a host CPU the table holds no row of, at each start; the default is `JITLLM_TUNE_STORE`, then the cache directory). A library server given no `Config.TuneStore` does as `off` does |
| `JITLLM_GPU_TUNE=1` | measure the cards a tier opens again; `0` measures nothing and keeps the order the devices were given |

In Go, `tune.Open(dir)` is the store, and `engine.WithTuneStore`,
`gpu.WithTuneStore` and `server.Config.TuneStore` pass it in. A nil store
keeps nothing, which is the libraries' default. Give each arm of an A/B its
own directory, so that one arm's answers do not tune the other.

## Composed once, then kept

The kernels jitllm composes for a device are kept for the next process, so
a model loaded again on the same machine reads its kernels rather than
composing them again (a first load of a 7B mixture composes for about 25
CPU-seconds). An entry is named by the build that composed it (the
toolchain, the module, its dependencies and the build settings, the
revision among them), the device it was composed for (the CPU's
architecture, instruction set and model; a card's API, UUID, driver and
architecture) and everything the kernel was composed from, so another
build, device or model never reads it. A build that names no revision, or
was built from a modified tree, keeps nothing. Every entry is checked
whole -- its name, its length and a checksum -- before it is read, and one
that is not is removed and composed again. Writes are atomic, and the
directory is bounded in bytes, the kernels read longest ago going first.
The entries are code jitllm runs, so a directory another user may write is
refused and nothing is kept.

| | |
|---|---|
| `JITLLM_KERNEL_CACHE=DIR` | where `jitllm` keeps them; unset, `jitllm/kernels` under the user's cache directory |
| `JITLLM_KERNEL_CACHE=off` | keep nothing: every process composes every kernel |
| `JITLLM_KERNEL_CACHE_SIZE=BYTES` | the bytes kept (1 GiB unset) |
| `jitllmd serve -kernel-cache DIR -kernel-cache-size BYTES` | the same for the server |

In Go, `kcache.Open(dir)` is the cache, and `engine.WithKernelCache`,
`gpu.WithKernelCache` and `server.Config.KernelCache` pass it in; nil keeps
nothing, the libraries' default. An A/B of the composer gives each arm its
own directory, or none.
