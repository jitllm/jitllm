// Command jitllm is the jitllm CLI.
//
// One command serves CPU and GPU; device selection is a flag, not a build tag:
//
//	jitllm run -devices auto|all|cpu|gpu[:N]|cuda:0|vulkan:1[=BYTES],... [-vram BYTES] model.jlm prompt...
//
// engine/device/gpu is imported unconditionally. The drivers are dlopen'd rather than
// linked, which is what keeps the build free of cgo.
//
// The verify subcommand decodes the same prompt on both tiers, compares token
// ids, and runs the paired A/Bs.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"image"
	_ "image/gif" // a GIF's first frame, which image.Decode returns
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"runtime/pprof"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jitllm/jitllm/engine/device/cpudev"

	"github.com/jitllm/jitllm/internal/cmd/goheap"
	"github.com/jitllm/jitllm/internal/localserver"
	"github.com/jitllm/jitllm/sched"

	"github.com/jitllm/jitllm/dev/bench"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/tok"
)

// alignGOMAXPROCS tells the Go runtime how wide this engine intends to be.
//
// sched.DecodeCores picks the physical P-cores and the pool starts one worker
// each, while GOMAXPROCS defaults to NumCPU. Several places size work off
// GOMAXPROCS (jlm's reader fan-out, composer/kernels/pack.go,
// engine/device/gpu/tier.go), so the two must agree.
//
// It is set here rather than in sched because GOMAXPROCS is process-global and
// a library must not take that decision from whatever embeds it. An explicit
// GOMAXPROCS in the environment wins.
func alignGOMAXPROCS() {
	if os.Getenv("GOMAXPROCS") != "" {
		return
	}
	// The decode pool's width. A prefill pool wider than it
	// (cpu.WithPrefillCPUs) raises GOMAXPROCS for its own phase and puts it
	// back (cpu.Pool.BeginPrefill).
	if n := len(sched.DecodeCores(schedOptions()...)); n > 0 {
		runtime.GOMAXPROCS(n)
	}
}

// numaNodes is the node list a model's weight memory is interleaved over: every
// node this process runs on, when there is more than one and nobody chose a
// policy already (numactl, a parent). JITLLM_NUMA=off leaves placement to the
// kernel's first touch. nil means no interleave.
func numaNodes() []int {
	if os.Getenv("JITLLM_NUMA") == "off" {
		return nil
	}
	if nodes := sched.NUMANodes(); len(nodes) > 1 && sched.MemPolicyDefault() {
		return nodes
	}
	return nil
}

// buildVersion is the release version the module was built at, "dev" for a
// build from an untagged tree.
func buildVersion() string {
	if bi, ok := debug.ReadBuildInfo(); ok && bi.Main.Version != "" && bi.Main.Version != "(devel)" {
		return bi.Main.Version
	}
	return "dev"
}

func main() {
	// speed -ttft's load row counts from here, the process's start.
	procStart := time.Now()
	// A Vulkan driver held for the process's life keeps the ICDs loaded while
	// devices open and close (vulkan.Driver); nil where there is no loader.
	keep := vulkanDriver(os.Args[1:])
	defer func() {
		if keep != nil {
			(<-keep).Close()
		}
	}()
	alignGOMAXPROCS()
	// Page frames and the dense region live off the Go heap; JITLLM_OFFHEAP=0
	// puts them back on it (gcPlan).
	if os.Getenv("JITLLM_GCSTATS") == "1" {
		defer gcSummary()
	}
	// These subcommands take no model: they describe the machine, the build
	// or the catalogue rather than a file (doctor's container is optional).
	if len(os.Args) < 2 || (len(os.Args) < 3 && os.Args[1] != "hardware" && os.Args[1] != "library" && os.Args[1] != "version" &&
		os.Args[1] != "capabilities" && os.Args[1] != "doctor" && os.Args[1] != "probe") {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "version":
		fmt.Println(buildVersion())
	case "hardware":
		err = hardware()
	case "capabilities":
		err = capabilitiesCmd(os.Args[2:], os.Stdout)
	case "doctor":
		os.Exit(doctorCmd(os.Args[2:]))
	case "probe":
		err = probeCmd(os.Args[2:])
	case "info":
		err = info(os.Args[2], len(os.Args) > 3 && os.Args[3] == "-kv")
	case "bench":
		err = benchCmd(os.Args[2:])
	case "run":
		err = runCmd(os.Args[2:])
	case "batch":
		err = batchCmd(os.Args[2:])
	case "share":
		err = shareCmd(os.Args[2:])
	case "speed":
		err = speedCmd(procStart, os.Args[2:])
	case "verify":
		err = verifyCmd(os.Args[2:])
	case "tokenize":
		err = tokenizeCmd(os.Args[2:])
	case "convert":
		err = convertCmd(os.Args[2:])
	case "upgrade":
		err = upgradeCmd(os.Args[2:])
	case "import":
		err = importCmd(os.Args[2:])
	case "library":
		err = libraryCmd(os.Args[2:])
	case "embed":
		err = embedCmd(os.Args[2:])
	case "decide":
		err = decideCmd(os.Args[2:])
	case "tag":
		err = tagCmd(os.Args[2:], false)
	case "redact":
		err = tagCmd(os.Args[2:], true)
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, `usage:
  jitllm version
  jitllm hardware
  jitllm capabilities [-json]   what this build converts, runs and serves (docs/capabilities.json)
  jitllm doctor [-json] [model.jlm]   can this machine and build run; exit 0 ok, 2 missing, 1 error
  jitllm probe [-host=false] [-cards=false]   measure this machine into the tune store again (JITLLM_TUNE_STORE)
  jitllm info <model.gguf>
  jitllm tokenize [-tokenizer FILE] <model.jlm> <text...>
  jitllm run [flags] <model.jlm> <prompt...>
  jitllm embed [-ids] [-lines] <model.jlm> <text...>   an embedding model's normalised vector
  jitllm decide [-lines] <model.jlm> <request.json|->       a decision model's answers to a /v1/systemone body
  jitllm tag [-lines] [-labels L] [-none] <model.jlm> <text...>   a token classifier's labelled spans, JSON
  jitllm redact [-form F|-mask C] <model.jlm> <text...>      the text with those spans redacted
  jitllm bench [-tokenizer FILE] <model.jlm>
  jitllm speed [-devices SPEC] [-p N] [-n N] [-r N] <model.jlm>   prompt and decode rates (pp/tg), warmed
  jitllm batch [-devices SPEC] [-batch N] [-n N] <model.jlm> <prompt...>
  jitllm share [-devices SPEC] [-arms Q,Q] [-rounds N] [-rate R] <model.jlm>...   models sharing one device: token SLO attainment by lease policy
  jitllm verify [flags] <model.jlm>
  jitllm upgrade <model.jlm>...   bring containers from an older jitllm to this build's version, in place
  jitllm convert [-o DIR] [-chat-template FILE] [-config FILE] [-head mtp.gguf] <model.gguf|model-dir|URL|NAME> [mmproj.gguf|URL] [out.jlm]
  jitllm import [-o DIR] <store-dir> <model:tag>   convert a model store's model into the models folder, named model:tag
  jitllm library [-refs]   the models convert fetches by NAME

run flags:
  -devices SPEC          where to run the blocks (default auto). SPEC is a comma-separated
                         list of:
                           auto       the device measured best, every other card of its backend
                                      and the CPU; a model takes the fewest cards that hold it;
                                      a machine with no GPU is a CPU machine, not an error (the default)
                           all        every distinct device on this host, fastest first
                           cpu        no device; the host runs the whole model
                           gpu        every GPU, as all
                           gpu:N      the Nth of the GPUs jitllm hardware lists
                           cuda       every CUDA device, fastest first
                           cuda:ORD   one CUDA device by driver ordinal
                           vulkan     every Vulkan GPU, fastest first
                           vulkan:S   one Vulkan device by index or name substring
                           metal      the system default Metal device
                         a bare backend name is every device of it, and jitllm places the
                         blocks fastest first, using as many as the model needs; a
                         selector (:N) pins one. Any entry may carry =BYTES (3G, 512M,
                         800000000) to budget each device it names: -devices cuda:0=3G,vulkan:1=8G
  -gpu-layers N          cap the blocks offered to the device; -1 fits as many as the card holds
  -gpu-grow              start on the CPU and migrate blocks to the device while serving
  -vram BYTES            device weight budget; 0 (the default) asks each device what it has
                         free and keeps an eighth of it, at least 256 MiB, as headroom
                         (at most 256 MiB on CUDA and on Vulkan, where the driver's growth
                         was measured, and 1 GiB elsewhere; JITLLM_HEADROOM=<bytes> states
                         it). Every
                         category the budget went to, and the memory the driver took
                         beyond it, is the "vram" lines printed after a run.
                         JITLLM_GPU_PROMPT_ROWS=<rows> narrows the prompt chunk a card
                         reserves its scratch for: more expert slots, a slower prefill.
                         a block that does not fit runs on the host unless -placement streams
                         it (N=DEV~): a page-in crosses the link at 3.19 GB/s where the host
                         reads DRAM at ~37, so streaming a decode pays only when the model does
                         not fit host memory either. JITLLM_ARENA=<bytes> bounds the
                         host-resident packed copy a page-in is a DMA from; unset, a streaming
                         placement sizes it itself.
  -maxmem BYTES          host weight residency budget (default: the cgroup limit
                         or MemAvailable, whichever is smaller, less headroom); a
                         percent (50%) is of the host's total, as the cgroup bounds it
  -keep-free FLOOR       memory to leave free on every device and the host (2G, or 10%
                         of each one's total), or per device (cuda:0=2G,cpu=5%);
                         -devices cuda:0=12G/2G (or =80%/10%) gives one card a maximum
                         and a floor. The budgets are planned with it, and while
                         the model runs, memory another process takes below a floor moves
                         blocks off that device (and pages the host's frames out); they
                         come back when the memory does
  -n N                   tokens to generate; 0 (the default) runs until the model ends its reply
  -depth N               pad the prompt to N tokens, so decode is measured at that context length
  -tune-seam             measure whether fewer device blocks are faster, and relocate
  -no-gpu-fallback       fail instead of finishing on the host when the device breaks
  -relocate              when the device cannot grow the context, hand its last block to
                         the host and keep the rest, rather than failing or demoting every
                         block. On by default wherever -devices admits the host (auto, or
                         a list with cpu); -relocate=false turns it off
  -image FILE            image to place in the prompt; the container must carry a
                         vision tower (jitllm convert model.gguf mmproj.gguf out.jlm)
  -tokenizer FILE        a HuggingFace tokenizer.json whose pre-tokenizer replaces the one
                         tokenizer.ggml.pre names -- the GGUF still supplies the vocabulary
  -kv-cache DIR          keep the prompt's KV cache in DIR and reuse it when a later prompt
                         shares a prefix, matched in 16-position chunks (a shared prefix
                         under 16 tokens misses). A hybrid model restores only a prompt it
                         saw whole, at its end
  -kv-cache-max BYTES    what that directory may occupy before the least recently used pages
                         are evicted (default 8 GiB; 0 is unbounded)
  -placement MAP         where blocks and the head run: 0=host,1-7=cuda:0,8=host!,
                         9-15=vulkan:1~,head=vulkan:1 -- a block, a range, head or * (every block
                         not named), then host or a device -devices names; a trailing ! pins it
                         (seam moves, relocation and a device budget shrink leave it alone) and a
                         trailing ~ streams it: its weights swap through the device's slots, so a
                         card smaller than the blocks it is given runs all of them, moving a
                         block's weights per token. Unnamed blocks are the engine's: resident on
                         the device while they fit, the host after. A block is the unit: its
                         attention and FFN run on one device. Name every device in -devices:
                           -devices cuda:0,vulkan:0 -placement 0-15=cuda:0,16-31=vulkan:0
                         Default empty: the engine places. A bad map or an unopened device is an error.
  -placement-strict      fail when an entry cannot be met, instead of placing that block elsewhere
  -kv-budget BYTES       KV history this session may hold in memory; older pages spill to
                         the -kv-cache directory and come back when attention reads them
                         (default 0: unbounded)

convert reads TWO source formats and writes one container. A GGUF is one file; a
safetensors model is a DIRECTORY, because config.json and tokenizer.json beside the
weights are where the rest of the model is, and sharded models come through
model.safetensors.index.json:
  jitllm convert models/SmolLM2-360M-Instruct out.jlm     a HuggingFace model directory
  jitllm convert model.safetensors                        a single-shard model
An mmproj is GGUF's two-file contract and is refused for a safetensors model, whose
vision tower lives in the same directory.

A GGUF's chat template is whatever its converter copied, and a publisher's own is
often newer (Mistral-7B-Instruct-v0.3's GGUF has no system role; Mistral's current
template does). -chat-template stores another in its place:
  -chat-template FILE    a tokenizer_config.json, a chat_template.json, a .jinja file or
                         a model directory; named templates (tool_use, rag) come along.
                         A file with no template, or one that does not compile, is refused
  jitllm convert -chat-template Mistral-7B-Instruct-v0.3/tokenizer_config.json \
      Mistral-7B-Instruct-v0.3-Q4_K_M.gguf

A GGUF can drop what its model's config.json states: MiniCPM-V's text GGUF
carries no LongRoPE factors, LFM2-VL's mmproj names no resampling filter, and
moondream2's names nothing of the processor that prepares its pictures.
-config reads them from the publisher's files (config.json, whose class names
the processor, and the preprocessor_config.json beside it); a GGUF that names
LongRoPE and carries no factors is refused without it:
  -config FILE           a config.json or the model directory holding one

It also takes a HuggingFace reference, which is downloaded first:
  hf://OWNER/REPO/FILE.gguf            the short form; @REV pins a branch, tag or sha
  hf://OWNER/REPO                      the repo's only GGUF, or a refusal listing them
  https://huggingface.co/OWNER/REPO/resolve/REV/FILE.gguf   the download link
  https://huggingface.co/OWNER/REPO/blob/REV/FILE.gguf      the address bar
A download resumes, is checked against the Hub's sha256, and is skipped when the file
is already here and complete. It lands beside the models you already have -- see -o:
  -o DIR                 where a downloaded GGUF lands (JITLLM_MODELS sets the default)
  HF_TOKEN               a token for a private or gated repo; HUGGING_FACE_HUB_TOKEN
                         and ~/.cache/huggingface/token are read too

sampling:
  -temp F                sampling temperature; 0 = greedy (default)
  -top-k N               keep only the k most likely tokens; 0 = off
  -top-p F               nucleus sampling; 0 or 1 = off
  -min-p F               keep tokens above min-p * p(best); 0 = off
  -repeat-penalty F      penalise recently seen tokens; 1 = off
  -repeat-last-n N       how far back repeat-penalty looks (default 64)
  -seed N                RNG seed for sampling

verify flags:
  -devices SPEC          which device(s) to verify, in run's grammar (default auto)
  -n N                   tokens to generate (default 32)
  -dlogit F              largest per-logit CPU/device difference accepted; 0 = no check
  -migrate               move the CPU/GPU seam during the teacher-forced diff
  -prefill N             gate the batched device prefill over N tokens
  -registers             report every compiled kernel's registers, spill and occupancy
  -json                  with -registers, print the report as JSON
  -vram BYTES            device weight budget; 0 asks the device
  -maxmem BYTES          host weight residency budget; 0 works it out
  -ab ARM                run a paired A/B instead of verifying
  -rounds N              A/B rounds (default 21)
  -depth N               context depth to run an -ab arm at`)
	os.Exit(2)
}

// benchmark measures one-core decode on the generated kernels as a fraction of
// a memory wall measured in this same process (AGENTS.md RULE 1).
func benchmark(path string, topts []tok.Option) error {
	if err := bench.Guard(os.Getenv("JITLLM_NO_GUARD") != ""); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n(set JITLLM_NO_GUARD=1 to measure anyway; the numbers will be wrong)\n", err)
		return err
	}
	mo, io := loadOpts(topts, 0)
	m, err := model.Open(path, mo...)
	if err != nil {
		return err
	}
	defer m.Close()

	fmt.Printf("memory wall  1 thread %.1f GB/s   %d threads %.1f GB/s   (Go-side, scalar, unpinned)\n",
		bench.MemWall(1)/1e9, bench.Cores(), bench.MemWall(bench.Cores())/1e9)

	// Decode, one token at a time.
	ids := m.Vocab.Encode("The capital of France is", true)
	st, err := engine.NewInstance(m, len(ids)+8, io...)
	if err != nil {
		return err
	}
	defer st.Close()
	var logits []float32
	for _, id := range ids {
		if logits, err = st.Forward(id); err != nil {
			return err
		}
	}
	threads := st.Workers()
	const nTok = 3
	start := time.Now()
	for i := 0; i < nTok; i++ {
		tok, err := st.Sample(nil, logits)
		if err != nil {
			return err
		}
		if logits, err = st.Forward(tok); err != nil {
			return err
		}
	}
	el := time.Since(start)

	perTok := m.BytesPerToken()
	fmt.Println(bench.Report(fmt.Sprintf("decode, %d core(s), %s", threads, engine.CPUForm()), perTok*nTok, el, threads))
	fmt.Printf("             %.3f tok/s   %d B/token\n", nTok/el.Seconds(), perTok)
	if line := opSplit(st); line != "" {
		fmt.Printf("             per-op:%s\n", line)
	}
	return nil
}

// opSplit is st's per-op time as shares of their sum (Instance.OpProfile),
// "" where nothing counted any: the profile is off (JITLLM_PROFILE).
func opSplit(st *engine.Instance) string {
	names, ns := st.OpProfile()
	var tot int64
	for _, v := range ns {
		tot += v
	}
	if tot <= 0 {
		return ""
	}
	var b strings.Builder
	for i, n := range names {
		if ns[i] > 0 {
			fmt.Fprintf(&b, "  %s %.1f%%", n, 100*float64(ns[i])/float64(tot))
		}
	}
	return b.String()
}

// printOpSplit prints st's per-op split of a phase to stderr, as run does.
func printOpSplit(st *engine.Instance, phase string) {
	if line := opSplit(st); line != "" {
		fmt.Fprintf(os.Stderr, "per-op %s:%s\n", phase, line)
	}
}

// chatSpec is -chat and -system together; nil is raw completion, which is the
// default and what every board row measures.
//
// repl is the interactive conversation `jitllm run model.jlm` holds when no
// prompt is given and stdin is a terminal (repl.go).
type chatSpec struct {
	system string
	repl   bool
}

// systemErr names -system when the model's chat template has no system role,
// so the refusal points at the flag that sent the message.
func systemErr(err error) error {
	var sr *model.SystemRoleError
	if errors.As(err, &sr) {
		return fmt.Errorf("-system: %w", err)
	}
	return err
}

func run(path, prompt string, n, depth int, devSpec string, gpuLayers int, vram sched.Mem, maxmem uint64, keep gpu.KeepFree, grow, tuneSeam, noFallback, relocate bool, sm *engine.Sampler, media mediaSpec, topts []tok.Option, chat *chatSpec, kvCacheDir string, kvCacheMaxBytes, kvBudget uint64, place *engine.Placement, specOpts []engine.SpecOption, open ...engine.Option) error {
	if v := os.Getenv("JITLLM_N"); v != "" {
		if p, err := strconv.Atoi(v); err == nil {
			n = p
		}
	}
	// The budget is resolved once, before anything is allocated.
	// sched.MemBudget reads MemAvailable, so asking again after the weights are
	// resident counts the engine's own footprint and shrinks the page pool of a
	// model that fits.
	asked := maxmem
	if maxmem == 0 {
		maxmem = gcPlan().Budget()
	}
	// A floor on the host's memory lowers the budget, never raises it, and
	// the engine's watch keeps it while the model runs (engine.WithKeepFree),
	// once across every instance the command makes (engine.WithPageFloor).
	// A share is of the total sched.HostFree reports, resolved here once.
	floorFig, err := gpu.HostFloor(devSpec, keep)
	if err != nil {
		return err
	}
	hostFloor, err := hostBytes("-keep-free", floorFig)
	if err != nil {
		return err
	}
	if hostFloor > 0 {
		if _, total := sched.HostFree(); total > 0 && hostFloor >= total {
			return fmt.Errorf("-keep-free: keeping %.2f GiB of the host's memory free leaves it nothing: it has %.2f GiB",
				float64(hostFloor)/(1<<30), float64(total)/(1<<30))
		}
		maxmem = min(maxmem, gcPlan().BudgetLeaving(sched.Bytes(hostFloor)))
		open = append(open[:len(open):len(open)], engine.WithKeepFree(sched.Bytes(hostFloor)), engine.WithPageFloor(engine.NewPageFloor()))
	}
	goheap.Cap()
	idle := goheap.Loading()
	mo, opts := loadOpts(topts, maxmem)
	if place != nil {
		opts = append(opts, engine.WithPlacement(*place))
	}
	// A -devices list without cpu (or auto) keeps every block on its devices,
	// paging where they do not hold the model.
	opts = append(opts, engine.WithDevices(perfMapSpec(devSpec)))
	// A run without -spec has its cards form nothing a speculation needs.
	opts = append(opts, engine.WithSpeculation(specOpts != nil))
	opts = append(opts, open...)
	t0 := time.Now()
	m, err := model.Open(path, mo...)
	opened := time.Since(t0)
	// The meter starts at Open, not after placement: on a streamed model
	// admission is the largest read, and starting later leaves it uncounted.
	// See engine.PhaseRow.
	var ph *engine.PhaseMeter
	if m != nil {
		ph = engine.NewPhaseMeter(m)
	}
	if err == nil && asked == 0 && m.DirectIO() {
		// Direct reads leave no page-cache shadow copy, so the budget may
		// claim more than sched.MemBudget's eight tenths. Nine tenths, not all:
		// the KV cache and the pool's scratch are anonymous, and goheap.Cap
		// keeps the collector a gigabyte under the same ceiling.
		//
		// The raise is also capped by the plan's Cap: page frames are
		// permanently live, and a budget near the heap goal makes the
		// collector run back to back (AGENTS.md RULE 2f).
		if lim := sched.MemLimit(); lim > 0 {
			raised := lim / 10 * 9
			if cap := gcPlan().Cap(); cap > 0 && cap < raised {
				raised = cap
			}
			if raised > maxmem {
				maxmem = raised
			}
			if hostFloor > 0 {
				maxmem = min(maxmem, gcPlan().BudgetLeaving(sched.Bytes(hostFloor)))
			}
		}
	}
	if err != nil {
		return err
	}
	defer m.Close()
	c := m.Cfg
	fmt.Fprintf(os.Stderr, "L=%d d=%d heads=%d/%d head_dim=%d ffn=%d vocab=%d\n",
		c.NLayer, c.NEmbd, c.NHead, c.NKVHead, c.HeadDim, c.NFFN, c.NVocab)

	if m.Vocab == nil {
		return fmt.Errorf("%s: %w", path, m.TokErr)
	}
	// The host budget is settled before the devices open: a device whose
	// memory is the host's is carved out of it (gpu.WithHostBudget).
	// A speculating session's verification is a ragged step of a few rows:
	// its scratch is reserved at placement, or a card the blocks filled
	// refuses it and the rows run padded to the prompt width.
	stepRows := 0
	if specOpts != nil {
		stepRows = engine.SpecRows()
	}
	// The devices open beside the instance's composition below, which reads
	// none of them.
	devices := openDevicesBeside(devSpec, vram, maxmem, m.StreamGroups(), stepRows, gpu.WithKeepFree(keep))
	defer func() {
		if o := devices(); o.err == nil {
			o.close()
		}
	}()

	// -chat is opt-in. The default stays raw completion because every board
	// row and the baseline comparisons are completions of a bare prompt.
	ids := m.Vocab.EncodeSpecial(prompt, true)
	replying := chat != nil && chat.repl
	if replying {
		if media.any() || specOpts != nil || depth > 0 {
			return fmt.Errorf("the interactive chat takes neither -image, -video, -spec nor -depth; give a prompt to use them")
		}
		ids = nil
	} else if chat != nil {
		if !m.HasChatTemplate() {
			return fmt.Errorf("-chat: %s carries no chat template; it is a base model.\n"+
				"  Run it without -chat and it completes the prompt instead.", path)
		}
		var msgs []model.ChatMessage
		if chat.system != "" {
			msgs = append(msgs, model.ChatMessage{Role: "system", Content: chat.system})
		}
		msgs = append(msgs, model.ChatMessage{Role: "user", Content: prompt})
		// ChatIDs renders AND tokenizes, because the two cannot be paired
		// wrongly: the rendered text carries its own specials and must be
		// encoded with addSpecial=false. See model.ChatPrompt.
		if ids, err = m.ChatIDs(msgs, model.ChatOptions{AddGenerationPrompt: true}); err != nil {
			return systemErr(err)
		}
	}
	// -depth measures decode at a context length, where attention grows with
	// position and weight traffic does not. The padding repeats the prompt's
	// own tokens, so for a DENSE model only the length matters.
	if depth > len(ids) {
		if len(ids) == 0 {
			return fmt.Errorf("cannot pad an empty prompt to depth %d", depth)
		}
		base := len(ids)
		for i := 0; len(ids) < depth; i++ {
			ids = append(ids, ids[i%base])
		}
		// A mixture routes every copy of a token to the same experts, so a
		// padded prompt holds its expert cache at a hit rate real text never
		// reaches and reads several times the prefill rate: on
		// Qwen4-35B-A3B at this depth, 789 tok/s against the 168 real text
		// gives on the same card. The length is not the only thing that
		// matters there, and the figure is not comparable to anything.
		if m.Cfg.NExpert > 0 {
			fmt.Fprintf(os.Stderr, "-depth padded the prompt to %d by repeating %d token(s): this model routes %d experts, "+
				"so the padding reuses the same ones and the PREFILL rate below is not comparable to real text of this length\n",
				depth, base, m.Cfg.NExpert)
		}
	}
	// A picture is a span of the prompt where the chat template puts its image
	// part, which the prefill encodes through the model's tower.
	var spans []model.Span
	extra := 0
	if media.any() {
		if spans, err = mediaSpans(m, media, prompt, chat); err != nil {
			return err
		}
		extra = model.SpanPositions(spans, m.Cfg.NEmbd) - len(ids)
	}
	// Whether the pool spins or parks between regions is decided per token by
	// the engine, by whether the token paged anything in (engine.Instance.forward);
	// JITLLM_SPIN_US still fixes it.
	// No -n: generate until the model ends its reply, in a session as long as
	// the model's context, as the server's sessions are by default. KV pages
	// are committed as the context grows, so the length costs nothing up front.
	replyCap := n
	if replying {
		// The conversation grows into the model's whole context.
		n = m.Cfg.NCtx - 1
	} else if n <= 0 {
		if n = m.Cfg.NCtx - len(ids) - extra - 1; n <= 0 {
			return fmt.Errorf("the prompt is %d positions and fills the model's context of %d", len(ids)+extra, m.Cfg.NCtx)
		}
	}
	// JITLLM_WARMUP_PROMPT gives the warm-ups (JITLLM_WARMUP, below) a text
	// of their own, so what they leave in the caches is not the measured
	// prompt's; the session is sized for the longer of the two.
	var wids []int32
	if wp := os.Getenv("JITLLM_WARMUP_PROMPT"); wp != "" {
		wids = m.Vocab.EncodeSpecial(wp, true)
	}
	var dev nn.LayerDevice
	var devName string
	device := sync.OnceValue(func() error {
		o := devices()
		if o.err != nil {
			return o.err
		}
		dev, devName = o.dev, o.name
		// A device a block streams through needs the packed arena, or every
		// page-in repacks, which is slower than the upload it schedules. The
		// arena gets what the host budget has left after the weights; a model
		// too big for the host lands on zero and repacks. JITLLM_ARENA, when
		// set, wins.
		if g, ok := dev.(*gpu.GPU); ok && place.Streams() && os.Getenv("JITLLM_ARENA") == "" {
			if maxmem > m.WeightBytes() {
				g.SetArena(maxmem - m.WeightBytes())
			}
		}
		return nil
	})
	// The instance places its blocks itself, the devices coming up beside the
	// CPU's composition (engine.WithAttach), unless a KV store or budget is
	// to be attached before the device is chosen or the blocks grow in while
	// serving.
	attached := !grow && kvCacheDir == "" && kvBudget == 0
	t1 := time.Now()
	// run's instances share one CPU device, so a generation instance
	// (generationInstance) takes the model's forms and frames st formed.
	cd, err := engine.OpenCPU(opts...)
	if err != nil {
		return err
	}
	defer cd.Close()
	opts = append(opts, engine.WithCPU(cd))
	iopts := opts
	if attached {
		open := func() (nn.LayerDevice, error) {
			err := device()
			return dev, err
		}
		iopts = append(slices.Clip(opts), engine.WithAttach(open, gpuLayers))
	}
	st, err := engine.NewInstance(m, max(len(ids)+extra, len(wids))+n+1, iopts...)
	if err != nil {
		return err
	}
	defer st.Close()
	// run leases its instance as every entry point does: a pool serves it,
	// and the prompt and its tokens are a session's, which leases it for
	// the prompt and again for the generation.
	leases := engine.NewPool()
	if err := leases.Serve(st, 1); err != nil {
		return err
	}
	defer leases.Unserve(st)
	// The generation instance, where one is made, closes after the session
	// whose history it holds and before st.
	var gen *engine.Instance
	defer func() {
		if gen != nil {
			leases.Unserve(gen)
			gen.Close()
		}
	}()
	sess, err := leases.NewSession(st.MaxSeq())
	if err != nil {
		return err
	}
	defer sess.Close()
	made := time.Since(t1)
	// The CPU device's frames exist from the instance on: what they map is
	// off the Go heap, and the preload, when asked, reads into them.
	cfr := st.FramesOn(nn.CPU)
	if err := preloadWait(cfr); err != nil {
		return err
	}
	goheap.OffHeap(maxmem, m.MappedBytes(cfr))
	// The pager's chunk size is stored in the container (jlm.chunkFor). It is
	// printed at load because the pages line below only appears when frames
	// are short.
	if n := m.ChunkBytes(cfr); n > 0 {
		fmt.Fprintf(os.Stderr, "pager     %d KiB chunks, %d stream group(s)\n",
			n>>10, m.StreamGroups())
	}
	var kvStore *engine.FileStore
	// The KV store is attached before the device is chosen. The namespace
	// names the model; everything else that must match (geometry, layout,
	// element width) is hashed into every page key by the engine.
	if kvCacheDir != "" {
		// Bounded by default, because nothing in a KV cache expires;
		// -kv-cache-max 0 makes it unbounded.
		fsStore, err := engine.NewFileStoreLimit(kvCacheDir, kvCacheMaxBytes)
		if err != nil {
			return err
		}
		sess.SetKVStore(fsStore)
		kvStore = fsStore
		// Not the basename alone: many containers are named model.jlm, and the
		// geometry hash cannot separate two fine-tunes of one architecture.
		// Size and mtime separate them without reading the file.
		ns := "jlm/" + filepath.Base(path)
		if fi, err := os.Stat(path); err == nil {
			ns = fmt.Sprintf("jlm/%s/%d-%d", filepath.Base(path), fi.Size(), fi.ModTime().UnixNano())
		}
		if err := sess.SetCacheKey(ns); err != nil {
			return err
		}
	}
	// A resident KV cap spills the oldest pages into the store and fetches them
	// back on use; without a store it would drop history, so it is refused.
	if kvBudget > 0 {
		if err := sess.SetKVBudget(kvBudget); err != nil {
			return fmt.Errorf("-kv-budget needs -kv-cache: %w", err)
		}
	}
	// newState clamps a request to the model's trained context. Say so
	// rather than letting generation stop early without explanation.
	if asked, got, clamped := st.ContextClamped(); clamped {
		fmt.Fprintf(os.Stderr,
			"context  %d positions requested, %d granted -- the model's trained context is %d\n",
			asked, got, m.Cfg.NCtx)
	}

	// The host budget is always reported: a model several times its budget
	// looks stuck, and the numbers say why.
	if maxmem > 0 {
		w := m.BytesPerToken()
		// The KV cache is reserved, not resident: Go takes a large span from
		// mmap without zeroing it, so pages commit only as the context reaches
		// them.
		// The instance's own figure, not every layer's: a recurrent layer holds no
		// history a position, so counting all of them reads 4x high on a hybrid
		// whose every fourth layer attends (KVBytesPerToken skips them).
		kv := uint64(st.MaxSeq()) * uint64(st.KVBytesPerToken())
		fmt.Fprintf(os.Stderr, "memory   budget %.2f GiB   weights %.2f GiB   kv %.2f GiB reserved (-n %d, commits as the context grows)   touches %.2f GiB of weights a token",
			float64(maxmem)/(1<<30), float64(m.WeightBytes())/(1<<30),
			float64(kv)/(1<<30), n, float64(w)/(1<<30))
		if m.WeightBytes() > maxmem {
			fmt.Fprintf(os.Stderr, "   ★ OVER BUDGET by %.2f GiB",
				float64(m.WeightBytes()-maxmem)/(1<<30))
		}
		fmt.Fprintln(os.Stderr)
		// Over budget on a mixture of experts is the case jitllm can do something
		// about: keep the experts the router keeps asking for, drop the rest.
		// The full budget: Instance.SetMemBudget takes what a device on the host's
		// memory holds off it itself, once the device has placed its blocks and
		// whenever they move -- so an embedder that never reads HostReserved
		// still cannot double-spend the machine. See Instance.systemBudget.
		st.SetMemBudget(maxmem)
		if _, bud := st.Resident(); bud > 0 {
			fmt.Fprintf(os.Stderr, "         managing expert residency: %.2f GiB of expert budget\n",
				float64(bud)/(1<<30))
		}
	}

	var sourcedAtLoad int64
	if err := device(); err != nil {
		return err
	}
	if dev != nil {
		if grow {
			// Start on the CPU and migrate in while serving: preparing the
			// device up front costs more than the first tokens are worth, so
			// adopt one block per token instead.
			if err := st.SetDeviceLayers(dev, 0); err != nil {
				return err
			}
			target := c.NLayer
			if gpuLayers >= 0 {
				target = gpuLayers
			}
			st.PrewarmGPU(target)
			st.SetGPUTarget(target)
		} else if !attached {
			if err := st.SetDeviceLayers(dev, gpuLayers); err != nil {
				return err
			}
		}
		st.SetSeamTuning(tuneSeam)
		st.SetDeviceFallback(!noFallback)
		st.SetRelocate(relocate)
		if !grow && specOpts == nil {
			if gen, err = generationInstance(m, st, dev, gpuLayers, maxmem, leases, opts); err != nil {
				return err
			}
			if gen != nil {
				gen.SetDeviceFallback(!noFallback)
				gen.SetRelocate(relocate)
				fmt.Fprintf(os.Stderr, "generation %d/%d blocks on %s, an instance of its own: the prompt's instance holds %d with room for a prompt chunk\n",
					gen.GPULayers(), c.NLayer, devName, st.GPULayers())
			}
		}
		fmt.Fprintf(os.Stderr, "device %s: %d/%d blocks", devName, st.GPULayers(), c.NLayer)
		// With no block placed, print the tier's own reason, so a capability
		// gap does not read as a memory gap.
		if st.GPULayers() == 0 {
			if g, ok := dev.(*gpu.GPU); ok {
				if why := g.Err(); why != "" {
					fmt.Fprintf(os.Stderr, " -- %s", why)
				}
			}
		}
		if st.HeadOnDevice() {
			fmt.Fprint(os.Stderr, " + the output projection")
		}
		if grow {
			fmt.Fprint(os.Stderr, " (growing toward the card's limit while serving)")
		}
		if s := deviceStats(dev); s != "" {
			fmt.Fprintf(os.Stderr, ", %s", s)
		}
		// What the cards copied out of the host's frames before a token ran:
		// the end-of-run total alone reads as per-token traffic, and a
		// placement's copies dwarf a decode's.
		if g, ok := dev.(*gpu.GPU); ok {
			sourcedAtLoad, _ = g.HostSourced()
		}
		fmt.Fprint(os.Stderr, deviceBudgets(dev))
		fmt.Fprintln(os.Stderr)
		// Account for every block the device declined, by reason.
		for _, d := range st.DeviceDeclines() {
			fmt.Fprintf(os.Stderr, "         %3d block(s) declined: %s\n", d.Blocks, d.Why)
		}
	} else {
		fmt.Fprintf(os.Stderr, "device %s\n", devName)
	}
	// After placement, because the host's page count is NLayer minus what the
	// devices took. Outside the device branch, so a CPU-only run gets a budget.
	setPageBudget(m, st, dev, maxmem)
	// With the device attached, SystemBudget has taken off what an integrated GPU
	// holds; say what the host works to when that moved it.
	if maxmem > 0 && st.SystemBudget() != maxmem {
		fmt.Fprintf(os.Stderr, "memory   host budget in force %.2f GiB: devices on the HOST's own "+
			"memory hold %.2f GiB of it (an integrated GPU spends the same bytes)\n",
			float64(st.SystemBudget())/(1<<30), float64(hostReserved(dev))/(1<<30))
	}

	phRead(ph, m)
	// Where a cold load went: the container's open, and the instance --
	// its composition, the devices' placement and their uploads.
	fmt.Fprintf(os.Stderr, "load     open %.1f s, instance %.1f s, then %.1f s to here",
		opened.Seconds(), made.Seconds(), time.Since(t1.Add(made)).Seconds())
	if n, peak := st.RunsPlaced(); n > 0 {
		fmt.Fprintf(os.Stderr, "; %d block(s) placed in runs, %d card(s) at once", n, peak)
	}
	fmt.Fprintln(os.Stderr)
	ph.Mark("load")
	if replying {
		// The conversation waits on its first turn.
		idle()
		if err := repl(m, sess, sm, chat.system, replyCap, kvCacheDir != "", os.Stdin, os.Stdout); err != nil {
			return withDeviceErr(err, dev)
		}
		return nil
	}

	ctx := context.Background()
	in, err := sess.Hold(ctx, engine.PhasePrefill)
	if err != nil {
		return withDeviceErr(err, dev)
	}
	leased := in
	defer func() {
		if leased != nil {
			sess.Unhold(leased)
		}
	}()
	// -spec drafts with the model's own prediction block and verifies the
	// drafts in one pass. The draft session attaches to the device the trunk
	// is on. An image arrives as embeddings and a cached prefix skips the
	// rows the draft must also see, so neither combines with it.
	var sp *engine.Speculator
	if specOpts != nil {
		if media.any() || kvCacheDir != "" {
			return fmt.Errorf("-spec combines with neither -image, -video nor -kv-cache: the prediction block " +
				"reads the trunk's hidden state at every prompt position, which an image's embeddings " +
				"and a restored prefix do not produce")
		}
		if sp, err = in.Speculate(specOpts...); err != nil {
			return err
		}
		defer sp.Close()
	}

	// JITLLM_ACCOUNT=1 prints where the timed prompt's and decode's time
	// went, from the card's counters around each (runaccount.go).
	acct := newRunAccount(dev)
	// JITLLM_WARMUP=k runs the prompt and -n greedy tokens k times on this
	// Instance, untimed, and resets it before the run that is measured: the
	// expert caches fill and the tuners settle as a server's would. The
	// device's counters printed at the end include the warm-ups.
	if k, _ := strconv.Atoi(os.Getenv("JITLLM_WARMUP")); k > 0 && sp == nil && !media.any() && kvCacheDir == "" {
		t0 := time.Now()
		if wids == nil {
			wids = ids
		}
		for i := 0; i < k; i++ {
			lg, err := in.Prefill(wids)
			if err != nil {
				return withDeviceErr(err, dev)
			}
			tok := int32(0)
			for j := range lg {
				if lg[j] > lg[tok] {
					tok = int32(j)
				}
			}
			for j := 1; j < n; j++ {
				if tok, err = in.ForwardGreedy(tok); err != nil {
					return withDeviceErr(err, dev)
				}
			}
			in.Reset()
		}
		fmt.Fprintf(os.Stderr, "warm-up  %d untimed run(s) of the prompt and %d tokens in %.1fs, then reset\n",
			k, n, time.Since(t0).Seconds())
	}
	acct.promptStarts()
	start := time.Now()
	// Batched: the prompt is processed PrefillChunk tokens at a time, so the
	// weights are read once per chunk instead of once per token. Prefill falls
	// back to a Forward loop by itself when the batch cannot pay.
	var logits []float32
	restored := 0
	specFirst := int32(-1)
	if spans != nil {
		sm.PrimeSpans(spans)
	} else {
		sm.Prime(ids)
	}
	switch {
	case spans != nil && kvCacheDir != "":
		logits, err = in.PrefillCachedMixed(spans...)
		restored = sess.KVRestored()
	case spans != nil:
		logits, err = in.PrefillMixed(spans...)
	case kvCacheDir != "":
		logits, err = in.PrefillCached(ids)
		// A hybrid's recurrent summaries are stored beside its KV pages under
		// the same key, so every architecture reuses a prefix.
		restored = sess.KVRestored()
	case sp != nil:
		// The prompt through the trunk and the prediction block; the first
		// token comes back decided, so the loop below starts from it.
		var first int32
		if first, err = sp.Start(ids, sm); err == nil {
			specFirst = first
		}
	default:
		logits, err = in.Prefill(ids)
	}
	if err != nil {
		return withDeviceErr(err, dev)
	}
	prefill := time.Since(start)
	phRead(ph, m)
	ph.Mark("prefill")
	// So the profile below describes DECODE, not the prompt that preceded it.
	st.ResetProfile()
	pool := cpudev.PoolOf(st.Devices())
	var par0, ser0 int64
	if pool != nil {
		par0, ser0 = pool.Regions()
	}

	ignoreEOS := os.Getenv("JITLLM_IGNORE_EOS") == "1"
	var forced []int32
	for _, f := range strings.FieldsFunc(os.Getenv("JITLLM_FORCE_IDS"), func(r rune) bool { return r == ',' || r == ' ' }) {
		v, err := strconv.ParseInt(f, 10, 32)
		if err != nil {
			return fmt.Errorf("JITLLM_FORCE_IDS: %q is not a token id", f)
		}
		forced = append(forced, int32(v))
	}
	top := 0
	if v := os.Getenv("JITLLM_TOP"); v != "" {
		top, _ = strconv.Atoi(v)
	}
	out := make([]int32, 0, min(n, 4096))
	// Stream the completion as it decodes. The suffix is recomputed from the
	// whole id sequence each step, because neither tokenizer is per-token
	// decodable: a BPE token can split a rune, and SPM's leading space depends
	// on position. The quadratic cost is negligible against a token.
	//
	// The prompt is echoed only for a completion; under -chat the model saw
	// the rendered template, and the reply is a separate turn.
	if chat == nil {
		fmt.Print(prompt)
	}
	// Each new id is decoded once (tok.ChatStream); a rune a token leaves
	// unfinished waits in held for the token that completes it.
	cs, decoded, held := m.Vocab.NewChatStream(), 0, ""
	emitOf := func(out []int32) {
		for _, id := range out[decoded:] {
			held += cs.Next(id)
		}
		decoded = len(out)
		if k := tok.Complete(held); k > 0 {
			fmt.Print(held[:k])
			held = held[k:]
		}
	}
	// Printing runs beside the next token, off the GPU's critical path. One
	// print at a time, in order; out is passed by value and only ever appended
	// to, so the goroutine reads a prefix that nothing writes.
	var printing chan struct{}
	emit := func() {
		if printing != nil {
			<-printing
		}
		done, o := make(chan struct{}), out
		printing = done
		go func() {
			emitOf(o)
			close(done)
		}()
	}
	// JITLLM_PAGE_SHRINK=<bytes> retargets every device's weight budget after
	// the first decoded token. It is a test hook: a demotion must change where
	// a block's weights are, never the ids.
	shrink := uint64(0)
	if v := os.Getenv("JITLLM_PAGE_SHRINK"); v != "" {
		if b, e := gpu.ParseBytes(v); e == nil {
			shrink = b
		}
	}
	// A greedy decode asks for the token, not the logits: with the head on a
	// device the argmax runs there and four bytes come home. -top needs the
	// logits, so it keeps the other path.
	greedy := sm.Temp <= 0 && top == 0
	pending := int32(-1)
	acct.decodeStarts(os.Stderr, len(ids)+extra, prefill)
	start = time.Now()
	sess.Unhold(leased)
	leased = nil
	if in, err = sess.Hold(ctx, engine.PhaseGenerate); err != nil {
		return withDeviceErr(err, dev)
	}
	leased = in
	if sp != nil {
		// A round decides several tokens; the Speculator observes each into
		// the sampler itself.
		queue := []int32{specFirst}
		for len(out) < n {
			if len(queue) == 0 {
				if queue, err = sp.Next(sm); err != nil {
					return withDeviceErr(err, dev)
				}
			}
			next := queue[0]
			queue = queue[1:]
			if m.Vocab.IsEOG(next) {
				break
			}
			out = append(out, next)
			if len(queue) == 0 {
				emit()
			}
		}
		emit()
		n = 0 // the plain loop below has nothing left to do
	}
	for i := 0; i < n; i++ {
		if shrink > 0 && i == 1 {
			if g, ok := dev.(*gpu.GPU); ok {
				// The budget moves blocks off the card under no session's
				// lease, as a server's watch moves them between steps.
				sess.Unhold(leased)
				leased = nil
				kept, err := g.SetBudget(shrink)
				if err != nil {
					return err
				}
				if in, err = sess.Hold(ctx, engine.PhaseGenerate); err != nil {
					return withDeviceErr(err, dev)
				}
				leased = in
				fmt.Fprintf(os.Stderr, "\n★ shrinking every device budget to %d bytes mid-generation; %d block(s) keep their weights\n",
					shrink, kept)
			}
			shrink = 0
		}
		next := pending
		if next < 0 {
			if next, err = in.Sample(sm, logits); err != nil {
				return err
			}
		}
		// JITLLM_FORCE_IDS decodes the given token ids in place of the
		// sampled ones (teacher forcing), so two arms of an A/B whose
		// rounding differs still decode the same text.
		if i < len(forced) {
			next = forced[i]
		}
		sm.Observe(next)
		if top > 0 {
			// The margin at each step is the thing to look at when jitllm and
			// a reference disagree: a near-tie is float reassociation, a wide gap
			// is a bug.
			fmt.Fprintf(os.Stderr, "step %2d:", i)
			for _, c := range engine.TopK(logits, top) {
				fmt.Fprintf(os.Stderr, "  %q %.4f", m.Vocab.Text(c.ID), c.Logit)
			}
			fmt.Fprintln(os.Stderr)
		}
		// JITLLM_IGNORE_EOS=1 decodes all -n tokens past an end of
		// generation, as a fixed-length benchmark does.
		if m.Vocab.IsEOG(next) && !ignoreEOS {
			break
		}
		out = append(out, next)
		emit()
		if greedy {
			if pending, err = in.ForwardGreedy(next); err != nil {
				return withDeviceErr(err, dev)
			}
		} else if top == 0 {
			// No logits are printed, so the token alone is wanted: a device
			// holding the head selects the sampler's candidates.
			if pending, err = in.ForwardSample(next, sm); err != nil {
				return withDeviceErr(err, dev)
			}
		} else if logits, err = in.Forward(next); err != nil {
			return withDeviceErr(err, dev)
		}
	}
	if printing != nil {
		<-printing
	}
	decode := time.Since(start)
	sess.Unhold(leased)
	leased = nil
	phRead(ph, m)
	ph.Mark("decode")
	fmt.Println()
	if sp != nil {
		printSpec(os.Stderr, sp)
	}
	if grow && dev != nil {
		fmt.Fprintf(os.Stderr, "seam grew to %d/%d blocks\n", st.GPULayers(), c.NLayer)
	}
	if n := 0; n > 0 {
		fmt.Fprintf(os.Stderr, "%d block(s) moved onto a later device so the context fits there\n", n)
	}
	if r := st.Relocations(); r > 0 {
		fmt.Fprintf(os.Stderr, "-relocate moved %d block(s) to the host so the context fits; the device "+
			"ends with %d of %d\n", r, st.GPULayers(), m.Cfg.NLayer)
	}
	if d := st.DeviceDemotions(); d > 0 {
		// Include the tier's reason for the demotion.
		why := ""
		if g, ok := dev.(*gpu.GPU); ok && g.Err() != "" {
			why = ": " + g.Err()
		}
		ev := st.Evacuations()
		fmt.Fprintf(os.Stderr,
			"★ the device refused %d time(s) (%d fault, %d decline) and its blocks moved to the CPU device%s; this rate is NOT comparable with a run that kept the card\n",
			d, ev.DemotedFault, ev.DemotedDecline, why)
	}
	if n := st.Evacuations().BuildRefused; n > 0 {
		fmt.Fprintf(os.Stderr, "★ %d call(s) ended because a kernel did not build on the device; nothing was moved\n", n)
	}
	// Placement is not execution. The load banner says what each device holds;
	// this says what each device ran and read back (gpu.Stats.Blocks counts
	// only submissions whose output came back). It is printed for one device
	// too, because a pager can place every block and still decline to compute.
	if g, ok := dev.(*gpu.GPU); ok {
		per := g.DevStats()
		held := 0
		for i, n := range g.Placed() {
			served, _ := per[i].ServedPart(nn.EveryPart)
			held += n
			// The history each card ended the run holding. The load banner's
			// figure is read before the first row is written, where a paged
			// history is zero by construction (deviceStats); this one is read
			// after the tokens, so a zero here is a card that really held
			// none -- the blocks' history went to host memory, or the blocks
			// that attend are not on this card.
			fmt.Fprintf(os.Stderr, "device %-44s %d block(s) placed, %d run, %d composed part step(s), history %.2f GiB of a %.2f GiB pool%s\n",
				per[i].Device, n, per[i].Blocks, served,
				float64(per[i].KVBytes)/(1<<30), float64(per[i].KVPoolBytes)/(1<<30), historyHome(per[i]))
		}
		if held != st.GPULayers() {
			fmt.Fprintf(os.Stderr, "★ the cards hold %d block(s) and this instance runs %d on them: a block held "+
				"and not run is memory spent on nothing\n", held, st.GPULayers())
		}
		fmt.Fprintf(os.Stderr, "device %-44s %d block(s) of %d, whatever no device took\n",
			nn.CPU, c.NLayer-st.GPULayers(), c.NLayer)
		// Device KV paging over the whole run. A history that outgrew the pool
		// is attended through staged kernels in passes of the pool's free ids,
		// which is a different attention path from the flash form a fitting
		// history runs: a rate alone cannot tell the two apart, and the
		// narrowest pass says what the streaming cost.
		if ds := g.Stats(); ds.KVEvictions > 0 || ds.KVStreamPasses > 0 {
			fmt.Fprintf(os.Stderr,
				"history cost: %d KV page(s) sent home, %d brought back, %d at home now; %d streamed pass(es), "+
					"narrowest %d page(s) a pass, deepest prefix %d of the %d the pool reserves for\n",
				ds.KVEvictions, ds.KVPagesBack, ds.KVHomePages, ds.KVStreamPasses,
				ds.KVStreamWidth, ds.KVStreamDeepest, gpu.StreamPasses)
		}
		printVRAM(os.Stderr, g.VRAM())
		// Whether a hybrid's set boundaries cost a submission each. Chained,
		// the runs are segments of one submission and the residual stays on
		// the card (chain.go); declined, each run is its own submission, read
		// back and uploaded again -- which is the same cost as a change of
		// device and is what the load banner's set-change count is about.
		// Read after the tokens: the banner's copy of this would be zero
		// whatever happened, because nothing has run when it is printed.
		if sc := g.SetChanges(); sc > 0 {
			ds := g.Stats()
			why := ""
			for i, n := range ds.ChainDeclines {
				if n > 0 {
					why += fmt.Sprintf("; %d declined: %s", n, gpu.ChainDeclineName(i))
				}
			}
			fmt.Fprintf(os.Stderr,
				"submissions: %d scratch-set change(s) per token, %d chained submission(s) over %d run(s)%s\n",
				sc, ds.Chains, ds.ChainRuns, why)
		}
		// The four terms of a page-in, summed over the whole run. TLayer is the
		// device's own compute: page-in happens in submit(), outside
		// layersOnce, so TLayer bounds what overlapping a page-in with compute
		// could buy.
		if ds := g.Stats(); ds.TPack > 0 || ds.TUpload > 0 || ds.TLayer > 0 {
			sec := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1e6 }
			fmt.Fprintf(os.Stderr,
				"device cost: pack %.2f s, upload %.2f s, block compute %.2f s  (%.2f GiB landed on the card)\n",
				sec(ds.TPack), sec(ds.TUpload), sec(ds.TLayer), float64(ds.PageBytes)/(1<<30))
			// Chains against Submits says whether a token's runs went as one
			// submission or one by one: chainable() declines before anything
			// runs, so a declined model reads alike in every other figure.
			fmt.Fprintf(os.Stderr, "chaining: %d chain(s) over %d run(s) of several scratch sets\n",
				ds.Chains, ds.ChainRuns)
			// The stream line splits a streamed mixture's suspension by wall
			// (drain, host read, upload); a CPU profile cannot, because the
			// reads overlap. The rotary line says which arm built the table.
			if ds.Submits > 0 {
				us := func(d time.Duration) float64 { return float64(d.Microseconds()) / float64(ds.Submits) }
				fmt.Fprintf(os.Stderr, "host per submission: stage %.1f us, submit %.1f us (issue and the waits inside it; %.1f of it %d capture(s)), read %.1f us over %d (%d replayed, %d issued)\n",
					us(ds.TSubStage), us(ds.TSubLaunch), us(ds.TCapture), ds.Captures, us(ds.TSubRead), ds.Submits,
					ds.Replays, ds.Submits-ds.Replays)
			}
			if ds.TStreamRead > 0 || ds.TStreamPut > 0 || ds.TStreamWait > 0 {
				fmt.Fprintf(os.Stderr,
					"stream cost: drain %.2f s, host read %.2f s, upload %.2f s "+
						"over %d fill(s), %d overlapped read(s), %d expert(s) warmed\n",
					sec(ds.TStreamWait), sec(ds.TStreamRead), sec(ds.TStreamPut),
					ds.StreamFills, ds.StreamOverlaps, ds.StreamWarmed)
				fmt.Fprintf(os.Stderr,
					"stream upload: sheet lookup %.2f s, gather %.2f s, host-to-device %.2f s for %.2f GiB (%.2f GiB/s); "+
						"%d plane(s) direct (%d from page-locked frames, %d through page-locked halves), %d gathered; groups %d, half %d KiB, direct from %d KiB; "+
						"tuned over %d fill(s), %d at a challenger rung, %d below a start, %d descent(s)\n",
					sec(ds.TStreamSheet), sec(ds.TStreamCopy), sec(ds.TStreamH2D),
					float64(ds.StreamBytes)/(1<<30), float64(ds.StreamBytes)/(1<<30)/max(sec(ds.TStreamH2D), 1e-9),
					ds.StreamDirect, ds.StreamFromFrame, ds.StreamPinned, ds.StreamGathered, ds.StreamGroupsTuned,
					ds.StreamPinHalfTuned>>10, ds.StreamDirectTuned>>10,
					ds.StreamTuneFills, ds.StreamTuneChal, ds.StreamTuneBelow, ds.StreamTuneDescents)
			}
			if copied, handed := g.HostSourced(); copied > 0 || handed > 0 || ds.StreamStaged > 0 || ds.HostLocked > 0 {
				fmt.Fprintf(os.Stderr, "host experts: %.2f GiB copied to the cards from the host's frames (%.2f GiB of it placing the blocks, "+
					"%.2f GiB in the tokens), %.2f GiB of what the cards read kept there; "+
					"%.2f GiB staged on the host before a send; %.2f GiB of the host's frames page-locked for the cards\n",
					float64(copied)/(1<<30), float64(sourcedAtLoad)/(1<<30), float64(copied-sourcedAtLoad)/(1<<30),
					float64(handed)/(1<<30), float64(ds.StreamStaged)/(1<<30), float64(ds.HostLocked)/(1<<30))
			}
			if ds.StreamCacheHits+ds.StreamCacheMisses > 0 || ds.StreamCacheShort > 0 {
				fmt.Fprintf(os.Stderr, "expert cache: %d sheet(s) a block, %d hit(s), %d miss(es) (%.1f%% hit), %d block(s) without room for one\n",
					ds.StreamCacheSize, ds.StreamCacheHits, ds.StreamCacheMisses,
					100*float64(ds.StreamCacheHits)/max(float64(ds.StreamCacheHits+ds.StreamCacheMisses), 1), ds.StreamCacheShort)
			}
			if ds.BlockPieces > 0 {
				fmt.Fprintf(os.Stderr, "wide chunks: %d piece(s) of prompt chunks wider than a submission ran a block at a time\n", ds.BlockPieces)
			}
			if ds.MissUploads[0]+ds.MissUploads[1]+ds.MissHosted[0]+ds.MissHosted[1] > 0 {
				up1, host1 := ds.MissRates(0)
				upN, hostN := ds.MissRates(1)
				fmt.Fprintf(os.Stderr, "missed experts: steps uploaded %d one-row, %d prompt; run on the host %d one-row, %d prompt "+
					"(%d would have run on the host and uploaded: split not offered); %d step(s) split, %d expert(s) kept on the card, %d run on the host, "+
					"%d step(s) running the card's banks while the host ran its share; measured one-row upload %.2f GiB/s, host %.2f GiB/s; prompt upload %.2f GiB/s, host %.2f GiB/s\n",
					ds.MissUploads[0], ds.MissUploads[1], ds.MissHosted[0], ds.MissHosted[1], ds.MissUnoffered[0]+ds.MissUnoffered[1],
					ds.SplitSteps, ds.SplitHits, ds.SplitMisses, ds.SplitAhead, up1/(1<<30), host1/(1<<30), upN/(1<<30), hostN/(1<<30))
			}
			if ds.PeerPages+ds.PeerExpertPages+ds.PeerBusy > 0 {
				fmt.Fprintf(os.Stderr, "page sources: tensors %d from the host, %d from a card; experts %d from the host, %d from a card; "+
					"%d holder(s) passed over busy, %.2f s asking holders for their locks\n",
					ds.HostPages, ds.PeerPages, ds.HostExpertPages, ds.PeerExpertPages, ds.PeerBusy, sec(ds.TPeerLock))
			}
			if at, tw := g.CacheCoverage(); len(at) > 0 {
				q := func(v []float64) string {
					w := append([]float64(nil), v...)
					slices.Sort(w)
					return fmt.Sprintf("%.0f/%.0f/%.0f%%", 100*w[0], 100*w[len(w)/2], 100*w[len(w)-1])
				}
				fmt.Fprintf(os.Stderr, "cache coverage: the hottest experts a cache holds carry %s of a block's selections (min/median/max over %d blocks); twice the slots %s\n",
					q(at), len(at), q(tw))
			}
		}
	}
	// Say whether blocks paged, even when they did not: the slot count and
	// page-in count separate a model that fits from one streaming through a
	// few slots, which otherwise look identical from outside.
	if g, ok := dev.(*gpu.GPU); ok {
		if st := g.Stats(); st.Slots > 0 && (st.PageIns > 0 || st.PageOuts > 0 || st.Blocks > 0) {
			// Zero page-ins with a streamed block means either the model fits
			// or the budget is below the slot floor and blocks were declined;
			// the two are told apart by st.Declined.
			how := " (no block streams; -placement N=DEV~ streams one through the device)"
			if place.Streams() {
				how = " -- nothing had to move: every block fits"
				if st.Declined > 0 {
					// DeclineWhy rather than LastErr: LastErr is last-writer-wins
					// across subsystems.
					why := st.DeclineWhy
					if why == "" {
						why = st.LastErr
					}
					how = fmt.Sprintf(" -- and %d tensor(s) were DECLINED rather than paged: %s",
						st.Declined, why)
				}
			}
			if st.PageIns > 0 || st.PageOuts > 0 {
				// Where the page-ins came from: arena hits are a DMA, Packs are
				// repacks outside the arena, which are slower.
				as := g.ArenaStats()
				how = fmt.Sprintf(", %d served from the packed arena and %d repacked "+
					"(JITLLM_ARENA=<bytes> retains packs; %.2f MiB of %.2f used)",
					as.Hits, st.Packs, float64(as.Bytes)/(1<<20), float64(as.Limit)/(1<<20))
			}
			fmt.Fprintf(os.Stderr,
				"paging %d block slot(s), %d page-in(s), %d page-out(s), %.2f GiB moved%s\n",
				st.Slots, st.PageIns, st.PageOuts, float64(st.PageBytes)/(1<<30), how)
		}
	}
	if g, ok := dev.(*gpu.GPU); ok {
		if as := g.ArenaStats(); as.Limit > 0 || as.Packs > 0 {
			fmt.Fprintf(os.Stderr,
				"arena %d packs, %d page-ins served, %.2f MiB retained of %.2f\n",
				as.Packs, as.Hits, float64(as.Bytes)/(1<<20), float64(as.Limit)/(1<<20))
		}
		// On unified memory the tier imports the arena's own pointer, so the
		// weights are never copied or charged; only this counter shows it.
		if st := g.Stats(); st.Imports > 0 {
			fmt.Fprintf(os.Stderr,
				"imports %d tensor(s) wrapped in place, %.2f GiB not copied and not charged "+
					"(unified memory: the device reads the arena's own bytes)\n",
				st.Imports, float64(st.ImportBytes)/(1<<30))
		}
	}
	if tuneSeam && dev != nil {
		if b, settled := st.SeamTuned(); settled {
			fmt.Fprintf(os.Stderr, "seam tuned to %d/%d blocks\n", b, c.NLayer)
		} else {
			fmt.Fprintf(os.Stderr, "seam tuning did not settle (needs about %d tokens); left at %d/%d\n",
				32+3*4*24, st.GPULayers(), c.NLayer)
		}
	}
	// The prompt is the text ids plus whatever an image spliced in (marker
	// tokens and one embedding per projected patch group).
	ptok := len(ids) + extra
	fmt.Fprintf(os.Stderr, "\nprompt %d tok in %v (%s)   decode %d tok in %v (%s)\n",
		ptok, prefill.Round(time.Millisecond), rateOf(ptok, prefill),
		len(out), decode.Round(time.Millisecond), rateOf(len(out), decode))
	acct.decodeEnds(os.Stderr, len(out), decode)
	if pool != nil && len(out) > 0 {
		par, ser := pool.Regions()
		fmt.Fprintf(os.Stderr, "cpu pool %.1f parallel and %.1f serial region(s) a decoded token\n",
			float64(par-par0)/float64(len(out)), float64(ser-ser0)/float64(len(out)))
	}
	if nodes, aff := cpudev.PoolOf(st.Devices()).NUMA(); nodes > 1 {
		fmt.Fprintf(os.Stderr, "numa     %d nodes, %d region(s) read node-affine\n", nodes, aff)
	}
	// Report what the KV cache did, including zero: a working cache and a
	// silently dead one look identical on a first run.
	if kvCacheDir != "" {
		// A prompt holding a picture is its spans' positions, not its ids.
		positions := len(ids)
		if spans != nil {
			positions = model.SpanPositions(spans, m.Cfg.NEmbd)
		}
		pct := 0.0
		if positions > 0 {
			pct = 100 * float64(restored) / float64(positions)
		}
		fmt.Fprintf(os.Stderr, "kv cache %d of %d prompt position(s) reused (%.0f%%)",
			restored, positions, pct)
		if f := st.KVStoreFailures(); f > 0 {
			fmt.Fprintf(os.Stderr, "   %d STORE WRITE FAILURE(S)", f)
		}
		if m := st.KVStoreMismatches(); m > 0 {
			fmt.Fprintf(os.Stderr, "   %d stale page(s) dropped", m)
		}
		if d := st.KVDeviceSyncFailures(); d > 0 {
			fmt.Fprintf(os.Stderr, "   %d placed block(s) would not hand their history back, "+
				"so nothing was cached for them", d)
		}
		if u := st.KVPrefixUnmigratable(); u > 0 {
			// Neutral wording: the counter covers both a tier that refused the
			// migration and a hybrid whose recurrent summary does not cover
			// the fill the pages were found at.
			fmt.Fprintf(os.Stderr, "   prefix given up (%d): the history could not be "+
				"restored at the position the pages were found, so the prompt was "+
				"prefilled in full", u)
		}
		// model.sealTail stores the partial page a prompt ends inside, so a
		// miss here means the prefix genuinely differs.
		fmt.Fprintln(os.Stderr)
		stored, fetched, evicted := st.KVPageStats()
		fmt.Fprintf(os.Stderr, "         %d page(s) stored, %d fetched back, %d evicted from memory",
			stored, fetched, evicted)
		if kvStore != nil {
			if total, err := kvStore.Total(); err == nil {
				fmt.Fprintf(os.Stderr, "   the store holds %d page file(s), %d deleted to stay under -kv-cache-max",
					total, kvStore.Evicted())
			}
		}
		fmt.Fprintln(os.Stderr)
	}
	// Say whether pages faulted: a run fully resident and one a page short
	// are different measurements.
	// evict, not out: `out` is the generated token slice in this scope.
	if fr, in, evict := m.PageStats(cfr); fr > 0 {
		// Read requests, not page-ins, are what a partial page-in costs. The
		// chunk size is the File's own, so this reports what the pager did.
		fmt.Fprintf(os.Stderr, "pages    %d frame(s), %d page-in(s), %d eviction(s), %d fresh frame(s), %.2f GiB read in %d request(s) at %d KiB chunks\n",
			fr, in, evict, m.FreshFrames(cfr), float64(m.BytesRead(cfr))/(1<<30), m.PagerReads(), m.ChunkBytes(cfr)>>10)
		fmt.Fprintf(os.Stderr, "         %s\n", st.PageCache().Stats())
		// The same total split by phase: the whole-run figure is dominated by
		// admission on a streamed model. Each phase's rate is over its own
		// wall, which includes compute, so it is a floor.
		for _, r := range ph.Rows() {
			per := ""
			switch r.Name {
			case "decode":
				if len(out) > 0 {
					per = fmt.Sprintf(", %s B/token", commas(r.PerToken(len(out))))
				}
			case "prefill":
				if len(ids) > 0 {
					per = fmt.Sprintf(", %s B/prompt token", commas(r.PerToken(len(ids))))
				}
			}
			unit := "of wall"
			if r.OverRead() {
				unit = "reading"
			}
			fmt.Fprintf(os.Stderr, "  %-8s %6.2f GiB in %6d request(s), %4d fault(s), %5.2f GiB/s %s%s\n",
				r.Name, float64(r.Bytes)/(1<<30), r.Reads, r.Faults,
				r.Rate()/(1<<30), unit, per)
		}
		// The routed expert reads on their own line, whole-run: they are the
		// only part of the read that cannot be predicted a token ahead.
		if w, io, rd, by, calls := m.ExpertIO(); calls > 0 {
			fmt.Fprintf(os.Stderr, "  experts  %6.2f GiB in %6d request(s) over %d layer-step(s), %s blocked of which %s is I/O\n",
				float64(by)/(1<<30), rd, calls, w.Round(time.Millisecond), io.Round(time.Millisecond))
		}
	} else if pc := st.PageCache(); pc != nil && m.Container != nil {
		// No block page on the host's own frames (every block on a card, the
		// CPU unlisted): the cards page through the process's cache, and its
		// figures are what the file was read for.
		fmt.Fprintf(os.Stderr, "pages    %.2f GiB read in %d request(s); %s\n",
			float64(m.Container.ReadBytes())/(1<<30), m.PagerReads(), pc.Stats())
	}
	fmt.Fprintf(os.Stderr, "ids %v\n", append(append([]int32{}, ids...), out...))
	// The op split, when asked for; useful at long context, where attention is
	// the one O(S) op.
	if line := opSplit(st); line != "" {
		fmt.Fprintf(os.Stderr, "per-op:%s\n", line)
	}
	return nil
}

// tokenize runs a model's tokenizer over some text. It reads the container,
// because that holds the tokenizer as conversion resolved it, which is what the
// engine runs.
func tokenize(path, text string, topts []tok.Option) error {
	c, err := jlm.Open(path)
	if err != nil {
		return err
	}
	defer c.Close()
	v, err := tok.New(c.Vocab(), topts...)
	if err != nil {
		return err
	}
	ids := v.EncodeSpecial(text, true)
	fmt.Printf("%d tokens: %v\n", len(ids), ids)
	for _, id := range ids {
		fmt.Printf("  %6d -> %q\n", id, strings.ReplaceAll(v.Text(id), "\u2581", " "))
	}
	if got := v.Decode(ids); strings.TrimPrefix(got, " ") != text {
		fmt.Printf("round trip differs: %q\n", got)
	}
	return nil
}

// memWall is the DRAM read bandwidth of the development machine's P-cores.
// Every throughput number is reported as a fraction of a wall, never on its
// own: "85 tok/s" is unfalsifiable, "85 tok/s = 45.3 GB/s = 81% of the wall"
// can be checked with a calculator (AGENTS.md RULE 1).
const memWall = 55.71e9

func info(path string, showKV bool) error {
	f, err := gguf.Open(path, gguf.WithoutWarm(os.Getenv("JITLLM_NO_WARM") != ""))
	if err != nil {
		return err
	}
	defer f.Close()

	tb := f.TensorBytes()
	fmt.Printf("file      %s\n", path)
	fmt.Printf("gguf      v%d   %d tensors   %d kv   alignment %d\n",
		f.Version, len(f.Tensors), len(f.KV), f.Alignment)
	// A split model's mapping is part 1's alone while TensorBytes covers every
	// part, so a trailing figure from the two underflows -- it read
	// 18446744062189293568 on a two-part model. The parts are reachable only
	// through the join's Fetch, so their sizes cannot be summed here: say how
	// many parts there are instead of printing a number that is not one.
	parts := uint64(1)
	if v, ok := f.KV["split.count"]; ok {
		if n, ok := v.Uint(); ok {
			parts = n
		}
	}
	rest := fmt.Sprintf("%d parts (no trailing figure: this file is part 1 of them)", parts)
	if parts <= 1 {
		rest = fmt.Sprintf("trailing %d", f.Size()-f.DataStart-tb)
	}
	fmt.Printf("layout    data_start %d (%#x)   tensor bytes %s   %s\n", f.DataStart, f.DataStart, commas(tb), rest)

	// -kv prints the header verbatim, for keys the summary below does not know.
	if showKV {
		keys := make([]string, 0, len(f.KV))
		for k := range f.KV {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		fmt.Println("kv")
		for _, k := range keys {
			fmt.Printf("          %-46s %s\n", k, f.KV[k].Short())
		}
	}

	arch := f.Arch()
	name, _ := f.KV["general.name"].String()

	// An mmproj keeps its geometry under clip.vision.*, while meta.File.Key
	// only prefixes the arch, so add the "vision." segment.
	kp := ""
	if arch == "clip" {
		kp = "vision."
	}
	nLayer := f.UintKey(kp+"block_count", 0)
	embd := f.UintKey(kp+"embedding_length", 0)
	heads := f.UintKey(kp+"attention.head_count", 0)
	kvHeads := f.UintKey(kp+"attention.head_count_kv", heads) // absent => MHA
	headDim := f.UintKey(kp+"attention.key_length", 0)
	if headDim == 0 && heads != 0 {
		headDim = embd / heads
	}
	fmt.Printf("arch      %s %q\n", arch, name)
	fmt.Printf("          L=%d  d=%d  ffn=%d  heads=%d/%d  head_dim=%d  n_rot=%d\n",
		nLayer, embd, f.UintKey(kp+"feed_forward_length", 0), heads, kvHeads, headDim,
		f.UintKey("rope.dimension_count", headDim))
	if arch == "clip" {
		// A vision tower has no rope and no context; the projector decides
		// whether jitllm can run it.
		proj, _ := f.KV["clip.projector_type"].String()
		img := f.UintKey(kp+"image_size", 0)
		patch := f.UintKey(kp+"patch_size", 0)
		side := uint64(0)
		if patch != 0 {
			side = img / patch
		}
		fmt.Printf("          projector=%q  scale_factor=%d  image=%d  patch=%d  -> %d patches\n",
			proj, f.UintKey(kp+"projector.scale_factor", 0), img, patch, side*side)
		fmt.Printf("          layer_norm_eps=%g\n",
			f.FloatKey(kp+"attention.layer_norm_epsilon", 0))
	} else {
		fmt.Printf("          ctx=%d  rms_eps=%g  rope_base=%g\n",
			f.UintKey("context_length", 0),
			f.FloatKey("attention.layer_norm_rms_epsilon", 0),
			f.FloatKey("rope.freq_base", 10000))
	}

	fmt.Println("types")
	for _, c := range f.TypeHistogram() {
		pct := 100 * float64(c.Bytes) / float64(tb)
		fmt.Printf("          %-8s %4d  %14s  %6.2f%%\n", c.Type, c.Count, commas(c.Bytes), pct)
	}

	// Intra-block order is converter-dependent and differs between every model
	// family seen so far. Printing it is how you notice before a kernel does.
	if roles := blockRoles(f); len(roles) > 0 {
		fmt.Printf("block 0   %s\n", strings.Join(roles, " "))
	}
	if nLayer > 0 {
		fmt.Println("layers    (offsets relative to data_start; each block is one contiguous run)")
		for l := uint64(0); l < nLayer && l < 3; l++ {
			off, size, ok := f.LayerRange(int(l))
			if !ok {
				continue
			}
			fmt.Printf("          blk.%-3d [%12d, %12d)  %12s\n", l, off, off+size, commas(size))
		}
		if nLayer > 3 {
			fmt.Printf("          ... %d more\n", nLayer-3)
		}
	}

	// Decode traffic: every weight is read once per token except the embedding
	// table, of which exactly one row is read. A tied token_embd is also the
	// output projection and is read in full, so it is subtracted only when
	// output.weight exists. This mirrors model.BytesPerToken.
	perTok := tb
	if e, ok := f.Get("token_embd.weight"); ok && len(e.Dims) > 0 {
		row := e.Dims[0] / e.Type.BlockElems() * e.Type.BlockBytes()
		if _, untied := f.Get("output.weight"); untied {
			perTok = tb - e.NBytes + row
		} else {
			perTok = tb + row // counted once as lm_head, plus the row lookup
		}
	}
	// A mixture reads NExpertUsed of NExpert: a 3-D tensor is an expert bank,
	// scaled as model.BytesPerToken scales it.
	if nUsed := int(f.UintKey("expert_used_count", 0)); nUsed > 0 {
		if nExp := int(f.UintKey("expert_count", 0)); nExp > nUsed {
			var bank uint64
			for _, t := range f.Tensors {
				if len(t.Dims) >= 3 {
					bank += t.NBytes
				}
			}
			perTok -= bank - bank/uint64(nExp)*uint64(nUsed)
		}
	}
	// Sized at f32, the widest KV cache either tier allocates.
	kvPerPos := 2 * nLayer * kvHeads * headDim * 4
	fmt.Printf("decode    %s B/token weights   %s B/position kv\n", commas(perTok), commas(kvPerPos))
	fmt.Printf("roofline  %.1f tok/s at the %.1f GB/s 6P wall (upper bound, weights only)\n",
		memWall/float64(perTok), memWall/1e9)
	return nil
}

func blockRoles(f *meta.File) []string {
	var out []string
	for i := range f.Tensors {
		if n := f.Tensors[i].Name; strings.HasPrefix(n, "blk.0.") {
			out = append(out, strings.TrimSuffix(n[6:], ".weight"))
		}
	}
	return out
}

func commas(v uint64) string {
	s := fmt.Sprint(v)
	if len(s) <= 3 {
		return s
	}
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	return b.String()
}

// runCmd parses run's flags and hands off. Device selection lives here rather
// than in a second binary; see the package comment.
func runCmd(args []string) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	dev := fs.String("devices", deviceDefault("run"), "auto|all|cpu|gpu[:N]|(cuda|vulkan|metal)[:DEVICE][=BYTES], comma-separated")
	layers := fs.Int("gpu-layers", -1, "cap the blocks offered to the device; -1 fits as many as the card holds")
	grow := fs.Bool("gpu-grow", false, "start on the CPU and migrate blocks to the device while serving")
	tuneSeam := fs.Bool("tune-seam", false, "measure whether fewer device blocks are faster, and relocate")
	noFallback := fs.Bool("no-gpu-fallback", false, "fail instead of finishing on the host when the device breaks")
	relocate := fs.Bool("relocate", true, "move blocks to the host when the device cannot grow the context, rather than demoting every block; on wherever -devices admits the host (auto, or a list with cpu)")
	// 0 means "ask the device": free memory less headroom, per device, rather
	// than one constant for every card on every machine. See tier.budgetFor.
	vram := memoryFlag(fs, "vram", "device weight budget, bytes or 3G/512M, or a percent of each device's total (80%); 0 asks each device what it has free")
	// 0 means "work it out": the cgroup limit or MemAvailable, whichever binds.
	maxmem := memoryFlag(fs, "maxmem", "host weight residency budget, bytes or 3G/512M, or a percent of the host's total (50%)")
	keepFree := fs.String("keep-free", "", "memory to leave free, kept while the model runs: one figure for every device and the host (2G, or 10% of each one's total), or per device (cuda:0=2G,cpu=5%)")
	hostCache := fs.String("host-page-cache", os.Getenv("JITLLM_HOST_PAGE_CACHE"),
		"host memory kept for pages no instance holds, so a card or a later instance takes them back without a read: auto (the default, the room the host's budget leaves), off, bytes (64G) or a share of the host's memory (25%); $JITLLM_HOST_PAGE_CACHE")
	n := fs.Int("n", 0, "tokens to generate; 0 runs until the model ends its reply or fills its context")
	chat := fs.Bool("chat", false, "wrap the prompt in the model's own chat template (instruct models)")
	system := fs.String("system", "", "a system message, with -chat")
	depth := fs.Int("depth", 0, "pad the prompt to this many tokens before generating, so decode is measured at that context length")
	// Sampling. temp 0 is greedy and is the default: every correctness test in the tree
	// compares argmax, and a sampler on by default would make them fail
	// randomly rather than loudly.
	temp := fs.Float64("temp", 0, "sampling temperature; 0 = greedy (default)")
	topK := fs.Int("top-k", 0, "keep only the k most likely tokens; 0 = off")
	topP := fs.Float64("top-p", 0, "nucleus sampling; 0 or 1 = off")
	minP := fs.Float64("min-p", 0, "keep tokens above min-p * p(best); 0 = off")
	repPen := fs.Float64("repeat-penalty", 1, "penalise recently seen tokens; 1 = off")
	repN := fs.Int("repeat-last-n", 64, "how far back repeat-penalty looks")
	seed := fs.Int64("seed", 0, "RNG seed for sampling")
	// No -mmproj: the vision tower is in the container.
	imgPath := fs.String("image", "", "image to place in the prompt; the container must carry a vision tower")
	videoDir := fs.String("video", "", "a directory of a video's frames, in name order, to place in the prompt after -image; the model's tower must read a video")
	videoFps := fs.Float64("video-fps", 0, "-video's frames a second; 0 is the model's default")
	tokJSON := fs.String("tokenizer", "", "a HuggingFace tokenizer.json whose pre-tokenizer replaces the one tokenizer.ggml.pre names")
	// The cache namespace is not a flag: the engine hashes the geometry into
	// every page key and names the model from the container path.
	kvCache := fs.String("kv-cache", "",
		"directory holding the KV cache of earlier prompts; a prompt sharing a prefix of 16 or more positions with one skips it (a hybrid model restores only a whole prompt it saw before)")
	kvCacheMax := bytesFlag(fs, "kv-cache-max", 8<<30,
		"bytes the KV page cache may occupy before the least recently used pages are evicted; 0 is unbounded")
	placement := fs.String("placement", "",
		"where blocks and the head run, e.g. 0=host,1-7=cuda:0,8=host!,9-15=vulkan:1,head=vulkan:1; "+
			"a trailing ! pins the entry, and a device must be one -devices names")
	placeStrict := fs.Bool("placement-strict", false,
		"fail when a -placement entry cannot be met, instead of letting the engine place that block")
	kvBudget := bytesFlag(fs, "kv-budget", 0,
		"bytes (or 3G/512M) of KV history this session may hold in memory; older pages spill to -kv-cache and come back on use. 0 is unbounded")
	// A profile separates generated kernels, pool spin and pager reads, which
	// top shows as one number.
	cpuProf := fs.String("cpuprofile", "",
		"write a CPU profile here; `go tool pprof` then separates the generated "+
			"kernels from the pool's spin and from the pager's reads")
	spec := addSpecFlags(fs)
	addr := fs.String("addr", localserver.DefaultAddr,
		"the jitllmd a model NAME is run through when one answers there (see -embedded)")
	apiKey := fs.String("api-key", "", "the API key the jitllmd wants, if it has one (default: $JITLLM_API_KEY)")
	embedded := fs.Bool("embedded", false,
		"run in this process even when a jitllmd answers; a path, or any flag about this process's engine, does too")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	keep, err := gpu.ParseKeepFree(*keepFree)
	if err != nil {
		return err
	}
	cacheSize, err := engine.ParsePageCache(*hostCache)
	if err != nil {
		return fmt.Errorf("-host-page-cache: %w", err)
	}
	hostMax, err := hostBytes("-maxmem", *maxmem)
	if err != nil {
		return err
	}
	specOpts, err := spec.options()
	if err != nil {
		return err
	}
	topts, closeTok, err := tokenizerOption(*tokJSON)
	if err != nil {
		return err
	}
	defer closeTok()
	prompt := strings.Join(fs.Args()[1:], " ")
	interactive := false
	switch {
	case fs.NArg() == 0:
		usage()
	case fs.NArg() == 1 && stdinIsTerminal():
		// No prompt and a person at the keyboard: a conversation, through the
		// model's own template (repl.go).
		interactive = true
	case fs.NArg() == 1:
		// No prompt on the command line and stdin a pipe or file: that is it.
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		if prompt = strings.TrimRight(string(b), "\r\n"); prompt == "" {
			usage()
		}
	}
	sm := &engine.Sampler{Temp: *temp, TopK: *topK, TopP: *topP, MinP: *minP,
		RepeatPen: *repPen, RepeatLastN: *repN, Seed: *seed}
	var cs *chatSpec
	if *chat || interactive {
		cs = &chatSpec{system: *system, repl: interactive}
	} else if *system != "" {
		return fmt.Errorf("-system needs -chat: without a template there is no system turn to put it in")
	}
	svc, path, err := runTarget(context.Background(), fs.Arg(0), *addr, keyOf(*apiKey), *embedded, engineFlags(fs, remoteFlags()), os.Stderr)
	if err != nil {
		return err
	}
	if svc != nil {
		r := newRemoteRun(svc.Addr, keyOf(*apiKey), fs.Arg(0), *n, *system, fs, samplingFlags{temp: *temp, topP: *topP,
			minP: *minP, repPen: *repPen, topK: *topK, seed: *seed})
		if interactive {
			return r.repl(os.Stdin, os.Stdout)
		}
		return r.once(*chat, prompt, os.Stdout)
	}
	// -relocate is on by default: without it, a card that cannot grow its
	// history demotes every block to the host rather than one. A -devices list
	// without the host keeps it off, and asking for it there is an error.
	explicit := false
	fs.Visit(func(f *flag.Flag) { explicit = explicit || f.Name == "relocate" })
	if err := relocatable(*dev); err != nil {
		if explicit && *relocate {
			return err
		}
		*relocate = false
	}
	if *cpuProf != "" {
		f, err := os.Create(*cpuProf)
		if err != nil {
			return err
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			return err
		}
		defer pprof.StopCPUProfile()
	}
	var place *engine.Placement
	if *placement != "" {
		p, err := engine.ParsePlacement(*placement, *placeStrict)
		if err != nil {
			return err
		}
		place = &p
	} else if *placeStrict {
		return fmt.Errorf("-placement-strict needs -placement")
	}
	// One cache for the process: every model and instance this command opens
	// pages through it.
	pc := engine.NewPageCache(cacheSize)
	defer pc.Close()
	return run(path, prompt, *n, *depth, *dev, *layers, *vram, hostMax, keep, *grow, *tuneSeam, *noFallback, *relocate, sm, mediaSpec{image: *imgPath, video: *videoDir, fps: *videoFps}, topts, cs, *kvCache, *kvCacheMax, *kvBudget, place, specOpts, append(regionLabels(*cpuProf != ""), engine.WithPageCache(pc))...)
}

// tokenizerOption turns a -tokenizer path into the tok.Option it names, plus the
// closer for the file it opened. An empty path is no option and a no-op closer,
// so every caller is one shape.
//
// The file stays open across the load: tok.WithTokenizer takes a reader and
// parses it inside tok.New.
func tokenizerOption(path string) ([]tok.Option, func(), error) {
	if path == "" {
		return nil, func() {}, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, func() {}, err
	}
	return []tok.Option{tok.WithTokenizer(f)}, func() { f.Close() }, nil
}

// loadOpts turns the tokenizer options into load options and adds the page
// budget, which has to be known at Open because it decides how many block pages
// the container may hold. Zero means "ask the process".
// preloadWait holds the run until the background preload has read every page
// when JITLLM_PRELOAD_WAIT=1: a warm measurement whose model fits the budget
// then faults nothing in, as an engine that copies its weights to RAM before
// its first token does. Unset, the prompt starts beside the reads.
func preloadWait(fr *jlm.Frames) error {
	if os.Getenv("JITLLM_PRELOAD_WAIT") != "1" || fr == nil {
		return nil
	}
	t0 := time.Now()
	err := fr.WaitPreload()
	fmt.Fprintf(os.Stderr, "preload   waited %.1fs for every page\n", time.Since(t0).Seconds())
	return err
}

// perfMapSpec is device spec spec with the CPU device writing its perf map
// when JITLLM_PERFMAP is set: perfmap among the cpu entry's variants, a cpu
// entry beside auto, and a spec of cards alone left as it is -- the CPU runs
// nothing there.
func perfMapSpec(spec string) string {
	if os.Getenv("JITLLM_PERFMAP") == "" {
		return spec
	}
	es := strings.Split(spec, ",")
	auto := strings.TrimSpace(spec) == ""
	for i, e := range es {
		t := strings.ToLower(strings.TrimSpace(e))
		switch {
		case t == "cpu":
			es[i] = "cpu:perfmap"
			return strings.Join(es, ",")
		case strings.HasPrefix(t, "cpu:"):
			es[i] = strings.TrimSpace(e) + "+perfmap"
			return strings.Join(es, ",")
		case t == "auto":
			auto = true
		}
	}
	if auto {
		return strings.TrimSpace(spec + ",cpu:perfmap")
	}
	return spec
}

// loadOpts is a command's options: the model's for Open (its vocabulary
// and where its weights live), and the instances' for every instance it
// makes (their knobs and devices).
func loadOpts(t []tok.Option, budget uint64) ([]model.Option, []engine.Option) {
	mo := make([]model.Option, 0, len(t)+5)
	var o []engine.Option
	for _, x := range t {
		mo = append(mo, model.WithTokenizerOption(x))
	}
	mo = append(mo, model.WithGCPlan(gcPlan()))
	if budget > 0 {
		o = append(o, engine.WithPageBudget(sched.Bytes(budget)))
	}
	if p := poolOptions(); len(p) > 0 {
		o = append(o, engine.WithPool(p...))
	}
	// JITLLM_CHUNK pins a prompt chunk's rows on the CPU device
	// (engine.WithPrefillChunk).
	if n, err := strconv.Atoi(os.Getenv("JITLLM_CHUNK")); err == nil && n >= 1 {
		o = append(o, engine.WithPrefillChunk(n))
	}
	// JITLLM_PERFMAP=1 has the CPU device write /tmp/perf-<pid>.map, so perf
	// resolves generated code by name (cpu:perfmap); a command with a device
	// spec of its own states it there (perfMapSpec).
	if os.Getenv("JITLLM_PERFMAP") != "" {
		o = append(o, engine.WithDevices(perfMapSpec("auto")))
	}
	// JITLLM_HUGEPAGES=0 leaves the frames on the kernel's default page size.
	if os.Getenv("JITLLM_HUGEPAGES") == "0" {
		mo = append(mo, model.WithHugePages(false))
	}
	// JITLLM_SH_OVERLAP=0 runs a mixture's shared experts after its routed
	// read instead of behind it.
	// JITLLM_EXPERTS=host|card places every mixture block's routed experts
	// off the card (engine.WithExperts); -placement's %cpu / %card per block.
	if e := os.Getenv("JITLLM_EXPERTS"); e != "" {
		o = append(o, engine.WithExperts(e))
	}
	// JITLLM_NO_EXPERT_PAGES=1 holds every mixture block whole: one no card
	// holds whole runs on the CPU (engine.WithExpertPages).
	if os.Getenv("JITLLM_NO_EXPERT_PAGES") == "1" {
		o = append(o, engine.WithExpertPages(false))
	}
	// JITLLM_MISSED_PICKS=1 has the host half of a split step run each missed
	// pick alone over the card's selection (engine.WithMissedPicks).
	if os.Getenv("JITLLM_MISSED_PICKS") == "1" {
		o = append(o, engine.WithMissedPicks(true))
	}
	// JITLLM_FUSE=0 runs decode one pool region per op (engine.WithBlockFusion).
	if os.Getenv("JITLLM_FUSE") == "0" {
		o = append(o, engine.WithBlockFusion(false))
	}
	// JITLLM_SERVING_SPLIT=0 keeps a prefill beside a decoding session on the
	// P and E cores (engine.WithServingSplit).
	if os.Getenv("JITLLM_SERVING_SPLIT") == "0" {
		o = append(o, engine.WithServingSplit(false))
	}
	// JITLLM_FUSE_GROUPS=0 keeps a fused run's matvecs a phase each
	// (engine.WithMatVecGroups).
	if os.Getenv("JITLLM_FUSE_GROUPS") == "0" {
		o = append(o, engine.WithMatVecGroups(false))
	}
	// JITLLM_FUSE_RESID=1 folds the residual add into the o and down groups
	// (engine.WithResidualFold).
	if os.Getenv("JITLLM_FUSE_RESID") == "1" {
		o = append(o, engine.WithResidualFold(true))
	}
	if os.Getenv("JITLLM_SH_OVERLAP") == "0" {
		o = append(o, engine.WithSharedOverlap(false))
	}
	// JITLLM_ROUTE_TRACE=<file> appends every routed call's selection on the
	// CPU device to file (routeTrace).
	rt, err := routeTraceOpts()
	if err != nil {
		fmt.Fprintf(os.Stderr, "jitllm: JITLLM_ROUTE_TRACE: %v\n", err)
		os.Exit(2)
	}
	o = append(o, rt...)
	// JITLLM_TAIL_ROWS=0 runs a prompt's few-row chunk batched rather than as
	// a ragged step of its rows (engine.WithTailRows).
	if os.Getenv("JITLLM_TAIL_ROWS") == "0" {
		o = append(o, engine.WithTailRows(false))
	}
	// JITLLM_RUNS_SIDE_BY_SIDE=0 offers a placement's blocks one card after
	// another (engine.WithRunsSideBySide).
	if os.Getenv("JITLLM_RUNS_SIDE_BY_SIDE") == "0" {
		o = append(o, engine.WithRunsSideBySide(false))
	}
	if n := numaNodes(); n != nil {
		mo = append(mo, model.WithInterleave(n))
	}
	if c := pagerChunk(); c > 0 {
		mo = append(mo, model.WithChunk(c))
	}
	// JITLLM_PRELOAD=n keeps n pages in flight behind Open (model.WithPreload),
	// 0 reads each page when a token faults it in. 4 when unset.
	preload := 4
	if v := os.Getenv("JITLLM_PRELOAD"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			preload = n
		}
	}
	mo = append(mo, model.WithPreload(preload))
	// JITLLM_DEVICE_SAMPLE=on|off forces where a sampled token
	// is drawn (engine.WithDeviceSample); unset or auto draws on the device
	// wherever it serves.
	switch os.Getenv("JITLLM_DEVICE_SAMPLE") {
	case "on":
		o = append(o, engine.WithDeviceSample(engine.DeviceSampleOn))
	case "off":
		o = append(o, engine.WithDeviceSample(engine.DeviceSampleOff))
	}
	return mo, append(o, modelOptions()...)
}

// regionLabels labels the model's CPU regions for a CPU profile, which
// attributes generated code by them (sched.WithRegionLabels); nothing when on
// is false.
func regionLabels(on bool) []engine.Option {
	if !on {
		return nil
	}
	return []engine.Option{engine.WithPool(cpu.WithSched(sched.WithRegionLabels(true)))}
}

// gcPlan is where the weights live and what their budget leaves the Go
// collector: JITLLM_OFFHEAP=0 puts them on the heap, the control arm for a
// measurement, with the collector reserve JITLLM_GC_RESERVE states
// (goheap.Reserve).
func gcPlan() sched.GCPlan {
	return sched.GCPlan{OnHeap: os.Getenv("JITLLM_OFFHEAP") == "0", Reserve: goheap.Reserve()}
}

// modelOptions turns the graph tier's environment variables into model.Options.
// They are read here and nowhere else; see jitOptions.
func modelOptions() []engine.Option {
	o := []engine.Option{engine.WithTuneStore(tuneStore())}
	if os.Getenv("JITLLM_PROFILE") != "" {
		o = append(o, engine.WithProfile(true))
	}
	// JITLLM_EXPERT_PROFILE=1 seeds a mixture's expert counts from the
	// profile its last run saved and saves this run's (engine.WithExpertProfile).
	if os.Getenv("JITLLM_EXPERT_PROFILE") == "1" {
		o = append(o, engine.WithExpertProfile(true))
	}
	// JITLLM_PREFILL_FORWARD=n runs a prompt of up to n tokens a token at a
	// time (engine.WithPrefillForwardRows).
	if v := os.Getenv("JITLLM_PREFILL_FORWARD"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			o = append(o, engine.WithPrefillForwardRows(n))
		}
	}
	if os.Getenv("JITLLM_NO_HEAD_PLACE") != "" {
		o = append(o, engine.WithHeadPlacement(false))
	}
	// JITLLM_NO_PREDICT_PLACE=1 places a prediction block at the first
	// speculation rather than with the trunk (engine.WithPredictionPlacement).
	if os.Getenv("JITLLM_NO_PREDICT_PLACE") == "1" {
		o = append(o, engine.WithPredictionPlacement(false))
	}
	// JITLLM_NO_REOFFER=1 keeps the blocks the card declined for room at the
	// attach on the CPU when room comes back (engine.WithReoffer).
	if os.Getenv("JITLLM_NO_REOFFER") == "1" {
		o = append(o, engine.WithReoffer(false))
	}
	if v := os.Getenv("JITLLM_KV_F16"); v != "" {
		o = append(o, engine.WithKVF16(v == "1"))
	}
	// JITLLM_OUTGROW=measured|cpu|home is what makes room for a history that
	// outgrows its card (engine.WithHistoryRoom).
	if v := os.Getenv("JITLLM_OUTGROW"); v != "" {
		h, err := engine.ParseHistoryRoom(v)
		if err != nil {
			fmt.Fprintf(os.Stderr, "jitllm: JITLLM_OUTGROW: %v\n", err)
			os.Exit(2)
		}
		o = append(o, engine.WithHistoryRoom(h))
	}
	// The cache's format by name (f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl,
	// q5_0, q5_1); it overrides JITLLM_KV_F16.
	if v := os.Getenv("JITLLM_KV_TYPE"); v != "" {
		t, err := model.ParseKVType(v)
		if err != nil {
			fmt.Fprintf(os.Stderr, "jitllm: JITLLM_KV_TYPE: %v\n", err)
			os.Exit(2)
		}
		o = append(o, engine.WithKVType(t))
	}
	if os.Getenv("JITLLM_GROW_DEBUG") != "" {
		o = append(o, engine.WithGrowDebug(true))
	}
	if os.Getenv("JITLLM_PREFILL_STREAM_DEBUG") != "" {
		o = append(o, engine.WithPrefillStreamDebug(true))
	}
	n := func(k string) int {
		v, _ := strconv.Atoi(os.Getenv(k))
		return v
	}
	if w, r, q := n("JITLLM_SEAM_WARMUP"), n("JITLLM_SEAM_RUN"), n("JITLLM_SEAM_ROUNDS"); w > 0 || r > 0 || q > 0 ||
		os.Getenv("JITLLM_SEAM_DEBUG") != "" {
		o = append(o, engine.WithSeamTuneSchedule(w, r, q, os.Getenv("JITLLM_SEAM_DEBUG") != ""))
	}
	return o
}

// poolOptions turns the CPU device's workers' environment variables into
// cpu.PoolOptions. They are read here and nowhere else: the libraries read no
// environment, so an embedded caller can set every knob through options.
func poolOptions() []cpu.PoolOption {
	var o []cpu.PoolOption
	if s := schedOptions(); len(s) > 0 {
		o = append(o, cpu.WithSched(s...))
	}
	if v := os.Getenv("JITLLM_PREFILL_CORESET"); v != "" {
		o = append(o, cpu.WithPrefillCPUs(sched.CoreSet(v)))
	}
	if n, err := strconv.Atoi(os.Getenv("JITLLM_PART")); err == nil && n >= 1 {
		o = append(o, cpu.WithParticipants(n))
	}
	return o
}

// benchCmd parses bench's flags. It takes -tokenizer for the same reason run
// does: the prompt has to become ids before anything can be measured.
func benchCmd(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	tokJSON := fs.String("tokenizer", "", "a HuggingFace tokenizer.json whose pre-tokenizer replaces the one tokenizer.ggml.pre names")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: jitllm bench [-tokenizer FILE] <model.jlm>")
	}
	topts, closeTok, err := tokenizerOption(*tokJSON)
	if err != nil {
		return err
	}
	defer closeTok()
	return benchmark(fs.Arg(0), topts)
}

// tokenizeCmd parses tokenize's flags. With -tokenizer it shows how a caller's
// pre-tokenizer diverges from the container's own.
func tokenizeCmd(args []string) error {
	fs := flag.NewFlagSet("tokenize", flag.ExitOnError)
	tokJSON := fs.String("tokenizer", "", "a HuggingFace tokenizer.json whose pre-tokenizer replaces the one tokenizer.ggml.pre names")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	if fs.NArg() < 2 {
		usage()
	}
	topts, closeTok, err := tokenizerOption(*tokJSON)
	if err != nil {
		return err
	}
	defer closeTok()
	return tokenize(fs.Arg(0), strings.Join(fs.Args()[1:], " "), topts)
}

// setPageBudget derives how many block pages fit in HOST memory and hands the
// container that number.
//
// Pages are derived from the memory budget, not dialled: the count depends on
// the page size, which devices are in play, how many blocks they took, and what
// an integrated device carved out of the same RAM. A budget that holds every
// host block is the fully resident configuration; paging simply never fires.
func setPageBudget(m *model.Model, st *engine.Instance, dev nn.LayerDevice, maxmem uint64) {
	cfr := st.FramesOn(nn.CPU)
	page := m.PageSize()
	if page == 0 {
		return // not a container; nothing is paged
	}
	// What the host may spend on WEIGHTS: the budget, less the KV cache this
	// run will commit, less the dense weights, which never page. The vision
	// tower needs no term of its own: its pages are pages of this container and
	// come out of this budget like any other. What a device living in host
	// memory holds is not subtracted here: the instance takes it off its quota,
	// and again whenever placement moves it (Instance.SetPageBudget).
	avail := maxmem
	// The instance's own figure, not every layer's: a recurrent layer holds no
	// history a position, so counting all of them reads 4x high on a hybrid
	// whose every fourth layer attends (KVBytesPerToken skips them).
	kv := uint64(st.MaxSeq()) * uint64(st.KVBytesPerToken())
	if kv < avail {
		avail -= kv
	} else {
		avail = 0
	}
	if d := m.DenseBytes(); d < avail {
		avail -= d
	} else {
		avail = 0
	}
	host := m.Cfg.NLayer - st.GPULayers()
	if host <= 0 {
		return // every block is on a device; nothing faults on the host
	}
	// The pager reads a zero budget as UNLIMITED, so a budget the dense
	// weights and the KV have already used up is one byte -- one page at a
	// time -- and not zero, which would hold every block of a model that is
	// over budget.
	avail = max(avail, 1)
	// A pool an earlier call narrowed is widened again; only a model that was
	// never capped can return early. The decision is taken on what the pager
	// would be handed, the device's holding off.
	net := max(avail-min(avail, hostReserved(dev)), 1)
	frames := int(net / page)
	pool, _, _ := m.PageStats(cfr)
	if frames >= host && pool == 0 {
		return // never budgeted, and the budget holds every host block
	}
	st.SetPageBudget(avail)
	// What the budget holds, not what is resident now: SetPageBudget's count
	// is the pages already read, which right after placement is the few the
	// devices left behind, and printed as a capacity it reported page-ins on
	// a model whose host blocks all fit.
	net = m.PageBudget(cfr)
	fit := int(net / page)
	if fit >= host {
		return // widened back to holding every host block: nothing will evict
	}
	fmt.Fprintf(os.Stderr, "pages    %d of %d host block(s) resident at once (%.1f MiB each, "+
		"%.2f GiB of host weight budget) -- %d page-in(s) per token",
		fit, host, float64(page)/(1<<20), float64(net)/(1<<30), host-fit)
	// Print what the collector is left with: a live heap at its goal looks
	// exactly like work from outside.
	if u := sched.GCUsable(); u > net {
		fmt.Fprintf(os.Stderr, ", %.2f GiB left for the Go heap", float64(u-net)/(1<<30))
	}
	fmt.Fprintln(os.Stderr)
}

// misplacedFlag refuses a flag that arrives after the first positional. Go's
// flag package stops parsing at the first non-flag argument, so
// `run model.jlm -chat "prompt"` would put "-chat" into the prompt and still
// produce a plausible answer.
//
// It matches against the flags this SET defines rather than against a leading
// dash, so a prompt that genuinely starts with "-" still runs; only a name the
// user plainly meant as a flag is refused.
func misplacedFlag(fs *flag.FlagSet) error {
	rest := fs.Args()
	if len(rest) < 2 {
		return nil
	}
	for _, a := range rest[1:] {
		name := strings.TrimLeft(a, "-")
		if name == a {
			continue
		}
		if i := strings.IndexByte(name, '='); i >= 0 {
			name = name[:i]
		}
		if fs.Lookup(name) == nil {
			continue
		}
		return fmt.Errorf("-%s came after the file, where Go's flag parser stops looking:\n"+
			"  it became part of the prompt rather than a flag, and the run would have\n"+
			"  produced a plausible answer from a configuration you did not select.\n"+
			"  Put every flag BEFORE the file: %s -%s ... <file> \"prompt\"", name, fs.Name(), name)
	}
	return nil
}

// withDeviceErr adds the tier's own reason (for example a CUDA error code) to an
// error a device run returned.
func withDeviceErr(err error, dev nn.LayerDevice) error {
	if g, ok := dev.(*gpu.GPU); ok {
		if why := g.Err(); why != "" {
			return fmt.Errorf("%w (the device said: %s)", err, why)
		}
	}
	return err
}

// rateOf is n tokens over d as the run line prints it. A clock that moves in
// ticks (Windows) can read 0 for a short run, and n/0 printed +Inf tok/s: a
// rate no harness should read as a measurement. Such a run says so instead.
func rateOf(n int, d time.Duration) string {
	if d <= 0 {
		return "rate under the clock's resolution"
	}
	return fmt.Sprintf("%.2f tok/s", float64(n)/d.Seconds())
}

// mediaSpans is -image's and -video's prompt: the picture and the video's
// frames where the chat template writes its image and video parts in a user
// turn of prompt (after chat's system prompt when it gives one), which the
// prefill encodes through the tower. A completion prompt has no place for a
// picture, so -image and -video take the template.
func mediaSpans(m *model.Model, media mediaSpec, prompt string, chat *chatSpec) ([]model.Span, error) {
	if !m.SeesPictures() {
		return nil, fmt.Errorf("-image and -video: the model carries no vision tower")
	}
	if !m.HasChatTemplate() {
		return nil, fmt.Errorf("-image and -video: the model carries no chat template, so a picture has no place in the prompt")
	}
	var pics []model.Span
	if media.image != "" {
		img, err := readPicture(media.image)
		if err != nil {
			return nil, fmt.Errorf("-image: %w", err)
		}
		pic, err := m.PictureSpan(img)
		if err != nil {
			return nil, fmt.Errorf("-image: %s: %w", media.image, err)
		}
		pics = append(pics, pic)
	}
	var videos []model.VideoParts
	if media.video != "" {
		names, err := os.ReadDir(media.video)
		if err != nil {
			return nil, fmt.Errorf("-video: %w", err)
		}
		var frames []image.Image
		for _, e := range names {
			if e.IsDir() {
				continue
			}
			img, err := readPicture(filepath.Join(media.video, e.Name()))
			if err != nil {
				return nil, fmt.Errorf("-video: %w", err)
			}
			frames = append(frames, img)
		}
		sp, err := m.VideoParts(frames, media.fps)
		if err != nil {
			return nil, fmt.Errorf("-video: %s: %w", media.video, err)
		}
		videos = append(videos, sp)
	}
	var msgs []model.ChatMessage
	if chat != nil && chat.system != "" {
		msgs = append(msgs, model.ChatMessage{Role: "system", Content: chat.system})
	}
	msgs = append(msgs, model.ChatMessage{Role: "user", Content: prompt, Images: len(pics), Videos: len(videos)})
	sp, err := m.ChatSpans(msgs, pics, videos, model.ChatOptions{AddGenerationPrompt: true})
	return sp, systemErr(err)
}

// mediaSpec is what -image, -video and -video-fps place in the prompt.
type mediaSpec struct {
	image, video string
	fps          float64
}

func (s mediaSpec) any() bool { return s.image != "" || s.video != "" }

// readPicture is the picture the file at path holds.
func readPicture(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return img, nil
}
