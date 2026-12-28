package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// gpuOptions turns the device tier's environment variables into gpu.Options.
//
// They are read here and nowhere else: the device packages read no environment,
// so an embedded caller can configure each tier through options.
//
// JITLLM_DEVICE_FAIL_AT is deliberately not here: it is read by
// engine/device/gpu/fault.go, compiled only under `-tags jitllmfault`, so no release
// binary can be made to pretend its GPU broke.
func gpuOptions() []gpu.Option {
	o := []gpu.Option{gpu.WithTuneStore(tuneStore())}
	str := func(k string) string { return os.Getenv(k) }
	num := func(k string) int {
		n, _ := strconv.ParseInt(os.Getenv(k), 10, 32)
		return int(n)
	}
	set := func(k string) bool { return os.Getenv(k) != "" }

	if v := str("JITLLM_GPU_API"); v != "" {
		o = append(o, gpu.WithAPI(v))
	}
	switch str("JITLLM_GPU_TUNE") {
	case "0":
		o = append(o, gpu.WithDeviceTune(gpu.TuneOff))
	case "1":
		o = append(o, gpu.WithDeviceTune(gpu.TuneForce))
	}
	// A register cap on every CUDA kernel: the register report's what-if.
	if n := num("JITLLM_CUDA_MAXREGS"); n > 0 {
		o = append(o, gpu.WithCUDAMaxRegs(n))
	}
	// How the host waits for a CUDA card: spin, yield, blocking, or the
	// driver's choice (auto, the default).
	if m, ok := map[string]backend.SyncSchedule{"auto": backend.SyncAuto, "spin": backend.SyncSpin,
		"yield": backend.SyncYield, "blocking": backend.SyncBlock}[str("JITLLM_CUDA_SYNC")]; ok {
		o = append(o, gpu.WithCUDASync(m))
	}
	// The rates a missed expert page is priced at, uploaded and run on the
	// host, in bytes a second, in place of what the steps measure.
	if up, host, ok := strings.Cut(str("JITLLM_GPU_MISS_RATES"), ","); ok {
		u, uerr := strconv.ParseFloat(up, 64)
		h, herr := strconv.ParseFloat(host, 64)
		if uerr == nil && herr == nil {
			o = append(o, gpu.WithMissRates(u, h))
		}
	}
	if set("JITLLM_CUDA_HOST_ANY_NODE") {
		o = append(o, gpu.WithCUDAHostAnyNode(true))
	}
	if set("JITLLM_GPU_VERBOSE") {
		o = append(o, gpu.WithVerbose(true))
	}
	if v := rocmDir(); v != "" {
		o = append(o, gpu.WithROCm(v))
	}
	if v := str("JITLLM_VK_DEVICE"); v != "" {
		o = append(o, gpu.WithVulkanDevice(v))
	}
	if v := str("JITLLM_VK_SUBGROUP"); v != "" {
		o = append(o, gpu.WithSubgroup(v))
	}
	if n := num("JITLLM_VK_MAXGROUPS"); n >= 1 {
		o = append(o, gpu.WithVulkanMaxGroups(uint32(n)))
	}
	if n := num("JITLLM_GPU_LANES"); n >= 1 {
		o = append(o, gpu.WithLanes(n))
	}
	if set("JITLLM_GPU_NO_WARM") {
		o = append(o, gpu.WithoutCodeWarm())
	}
	if n := num("JITLLM_GPU_SPLIT_SPREAD"); n >= 1 {
		o = append(o, gpu.WithSplitSpread(n))
	}
	if set("JITLLM_GPU_KERNEL_LABELS") {
		o = append(o, gpu.WithKernelLabels(true))
	}
	if set("JITLLM_GPU_POISON_KV") {
		o = append(o, gpu.WithPoisonKV(true))
	}
	b := gpu.BatchShape{
		RowT:   num("JITLLM_GPU_ROWT"),
		QTile:  num("JITLLM_GPU_QTILE"),
		KTile:  num("JITLLM_GPU_KTILE"),
		ATile:  num("JITLLM_GPU_ATILE"),
		Parts:  num("JITLLM_GPU_PARTS"),
		AttnNT: num("JITLLM_GPU_ATTNNT"),
		// The ragged decode step's matvec where there is no matrix
		// instruction (jitllm batch); see gpu.BatchShape.
		RagTok:   num("JITLLM_GPU_RAGTOK"),
		RagRowT:  num("JITLLM_GPU_RAGROWT"),
		RagSplit: num("JITLLM_GPU_RAGSPLIT"),
		Split:    num("JITLLM_GPU_BSPLIT"),
	}
	if b != (gpu.BatchShape{}) {
		o = append(o, gpu.WithBatchShape(b))
	}
	if v := str("JITLLM_GPU_MMATILE"); v != "" {
		var mt, nt int
		if _, err := fmt.Sscanf(v, "%dx%d", &mt, &nt); err == nil && mt > 0 && nt > 0 {
			o = append(o, gpu.WithMMATile(mt, nt))
		}
	}
	// JITLLM_METAL_SPIN_US is how long a Metal Wait polls a command buffer
	// before it blocks (0 blocks at once); JITLLM_METAL_FASTMATH=1 compiles
	// with Metal's fast math; JITLLM_CUDA_INLINE=0 posts CUDA calls to the
	// owner goroutine. All three are A/B arms of a measurement.
	if v := str("JITLLM_METAL_SPIN_US"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			d := time.Duration(n) * time.Microsecond
			if n == 0 {
				d = -1
			}
			o = append(o, gpu.WithMetalSpin(d))
		}
	}
	if str("JITLLM_METAL_FASTMATH") == "1" {
		o = append(o, gpu.WithMetalFastMath(true))
	}
	// JITLLM_METAL_CONCURRENT=1 opens Metal's compute encoders concurrent,
	// with barriers where dispatches depend: the A/B arm.
	if str("JITLLM_METAL_CONCURRENT") == "1" {
		o = append(o, gpu.WithMetalConcurrent(true))
	}
	if str("JITLLM_GPU_LDMATRIX") == "0" {
		o = append(o, gpu.WithoutLdMatrix())
	}
	if str("JITLLM_CUDA_INLINE") == "0" {
		o = append(o, gpu.WithCUDAInline(false))
	}
	// JITLLM_HEADROOM is the memory a card's default budget leaves its driver
	// (gpu.WithHeadroom); JITLLM_GPU_PROMPT_ROWS the widest prompt chunk a
	// card reserves its scratch for (gpu.Config.PromptRows).
	if v := str("JITLLM_HEADROOM"); v != "" {
		if n, err := gpu.ParseBytes(v); err == nil {
			o = append(o, gpu.WithHeadroom(n))
		}
	}
	if n := num("JITLLM_GPU_PROMPT_ROWS"); n > 0 {
		o = append(o, gpu.WithConfig(func(c *gpu.Config) { c.PromptRows = n }))
	}
	// JITLLM_GPU_MISS pins where a step's missed expert pages run: host runs
	// them on the CPU, upload sends them to the card; unset, the measured
	// rates decide. admit sends a miss to the host unless its expert has been
	// selected twice, alternate takes the two by turns to measure both on one
	// cache state. JITLLM_GPU_MISS_FROM=n runs a decode step missing n pages
	// or more on the host.
	// JITLLM_GPU_MISS_LIVE=1 has the miss rates follow the steps within a
	// process rather than stay at the tune store's (gpu.WithMissLive).
	if str("JITLLM_GPU_MISS_LIVE") == "1" {
		o = append(o, gpu.WithMissLive(true))
	}
	if n := num("JITLLM_GPU_MISS_FROM"); n > 0 {
		o = append(o, gpu.WithMissFrom(n))
	}
	switch str("JITLLM_GPU_MISS") {
	case "host":
		o = append(o, gpu.WithMissRates(1e3, 1e12))
	case "upload":
		o = append(o, gpu.WithMissRates(1e12, 1e3))
	case "admit":
		o = append(o, gpu.WithMissAdmit(true))
	case "alternate":
		o = append(o, gpu.WithMissAlternate(true))
	}
	if v := str("JITLLM_ARENA"); v != "" {
		if n, err := gpu.ParseBytes(v); err == nil {
			o = append(o, gpu.WithArena(n))
		}
	}
	// JITLLM_GPU_KV_PAGE is the positions a KV page holds.
	// JITLLM_GPU_PERSIST composes each decode block into persistent kernels
	// (gpu.WithPersist), JITLLM_GPU_PERSIST_GRID capping their grid;
	// JITLLM_GPU_PERSIST=deps orders them with dependency counters rather
	// than grid barriers (gpu.WithPersistDeps).
	if str("JITLLM_GPU_PERSIST") == "deps" {
		o = append(o, gpu.WithPersistDeps(true, int(num("JITLLM_GPU_PERSIST_GRID"))))
	} else if set("JITLLM_GPU_PERSIST") {
		o = append(o, gpu.WithPersist(true, int(num("JITLLM_GPU_PERSIST_GRID"))))
	}
	// JITLLM_SEED_SPACE=1 fills the expert page space at placement from the
	// seeded expert counts (gpu.Config.SeedSpace).
	if str("JITLLM_SEED_SPACE") == "1" {
		o = append(o, gpu.WithConfig(func(c *gpu.Config) { c.SeedSpace = true }))
	}
	if page := int(num("JITLLM_GPU_KV_PAGE")); page > 0 {
		o = append(o, gpu.WithConfig(func(c *gpu.Config) { c.KVPage = page }))
	}
	// The A/B arms, which are Config fields. Each already carries the
	// measurement that set its default; see gpu.WithConfig.
	flags := []gpuOptionsRow{
		{"JITLLM_GPU_GRAPH", os.Getenv("JITLLM_GPU_GRAPH") == "0", func(c *gpu.Config) { c.NoGraph = true }},
		{"JITLLM_NO_GPU_BATCH", set("JITLLM_NO_GPU_BATCH"), func(c *gpu.Config) { c.NoBatch = true }},
		{"JITLLM_GPU_NO_TAIL", set("JITLLM_GPU_NO_TAIL"), func(c *gpu.Config) { c.NoTail = true }},
		{"JITLLM_GPU_NO_CHAIN", set("JITLLM_GPU_NO_CHAIN"), func(c *gpu.Config) { c.NoChain = true }},
		{"JITLLM_NO_GPU_MMA", set("JITLLM_NO_GPU_MMA"), func(c *gpu.Config) { c.NoMMA = true }},
		{"JITLLM_FLASH_REMAINDERS", os.Getenv("JITLLM_FLASH_REMAINDERS") == "1", func(c *gpu.Config) { c.FlashRemainders = true }},
		{"JITLLM_GPU_NO_EXACT_PROMPT", set("JITLLM_GPU_NO_EXACT_PROMPT"), func(c *gpu.Config) { c.NoExactPrompt = true }},
		{"JITLLM_GPU_STREAM", set("JITLLM_GPU_STREAM"), func(c *gpu.Config) { c.StreamExperts = true }},
		{"JITLLM_GPU_SPACE_PAGES", num("JITLLM_GPU_SPACE_PAGES") != 0,
			func(c *gpu.Config) { c.SpacePages = num("JITLLM_GPU_SPACE_PAGES") }},
		{"JITLLM_GPU_CARD_HITS", num("JITLLM_GPU_CARD_HITS") != 0,
			func(c *gpu.Config) { c.CardHits = num("JITLLM_GPU_CARD_HITS") }},
		{"JITLLM_GPU_STREAM_NOPIN", set("JITLLM_GPU_STREAM_NOPIN"), func(c *gpu.Config) { c.StreamNoPin = true }},
		{"JITLLM_GPU_STREAM_PAGEABLE", set("JITLLM_GPU_STREAM_PAGEABLE"), func(c *gpu.Config) { c.StreamPageableFrames = true }},
		{"JITLLM_GPU_STREAM_GROUPS", num("JITLLM_GPU_STREAM_GROUPS") > 0,
			func(c *gpu.Config) { c.StreamGroups = num("JITLLM_GPU_STREAM_GROUPS") }},
	}
	for _, f := range flags {
		if f.on {
			o = append(o, gpu.WithConfig(f.set))
		}
	}
	return o
}

type gpuOptionsRow struct {
	env string
	on  bool // what the variable's presence means
	set func(*gpu.Config)
}

// pagerChunk is JITLLM_CHUNK_KIB, the pager's fill granularity, in bytes; 0
// when unset or not a power of two of at least 4 KiB, which keeps the
// container's own.
func pagerChunk() uint64 {
	n, _ := strconv.Atoi(os.Getenv("JITLLM_CHUNK_KIB"))
	if n < 4 || n&(n-1) != 0 {
		return 0
	}
	return uint64(n) << 10
}

// phRead hands a phase meter the container's read time, so a phase row's
// rate is a bandwidth rather than a floor over its wall: the wall the file
// had a read outstanding (jlm.File.ReadBusy), whichever device read it. A sum
// of the readers' waits counted one second once a reader in flight, and put
// the CPU pager's cold prefill at a quarter of what the drive delivered.
func phRead(ph *engine.PhaseMeter, m *model.Model) {
	if ph == nil {
		return
	}
	ph.ReadTime(m.ReadBusy())
}

// byteCount is a flag holding a byte count: a number with an optional K/M/G/T
// (gpu.ParseBytes, the same grammar -devices takes), or 0 for "work it out".
type byteCount uint64

func (b *byteCount) String() string { return strconv.FormatUint(uint64(*b), 10) }

func (b *byteCount) Set(s string) error {
	if strings.TrimSpace(s) == "0" {
		*b = 0
		return nil
	}
	n, err := gpu.ParseBytes(s)
	if err != nil {
		return err
	}
	*b = byteCount(n)
	return nil
}

// memFlag is a flag holding a memory figure: a byte count as byteCount reads
// one, a share of the device's total memory ("80%", gpu.ParseMem), or 0 for
// "work it out".
type memFlag sched.Mem

func (m *memFlag) String() string {
	if sched.Mem(*m).Zero() {
		return "0"
	}
	return sched.Mem(*m).String()
}

func (m *memFlag) Set(s string) error {
	if strings.TrimSpace(s) == "0" {
		*m = memFlag{}
		return nil
	}
	v, err := gpu.ParseMem(s)
	if err != nil {
		return err
	}
	*m = memFlag(v)
	return nil
}

// memoryFlag defines a memory-figure flag on fs and returns where it lands.
func memoryFlag(fs *flag.FlagSet, name, usage string) *sched.Mem {
	var m memFlag
	fs.Var(&m, name, usage)
	return (*sched.Mem)(&m)
}

// hostBytes is m in bytes on this host: a share is of the total
// sched.HostFree reports, which the cgroup and the NUMA node bound, as the
// engine's own floor is.
func hostBytes(name string, m sched.Mem) (uint64, error) {
	if !m.Share() {
		return m.Bytes, nil
	}
	_, total := sched.HostFree()
	if total == 0 {
		return 0, fmt.Errorf("%s %s: this host reports no total memory to take a share of; give it in bytes", name, m)
	}
	return m.Of(total), nil
}

// bytesFlag defines a byte-count flag on fs, defaulting to def, and returns
// where it lands.
func bytesFlag(fs *flag.FlagSet, name string, def uint64, usage string) *uint64 {
	b := byteCount(def)
	fs.Var(&b, name, usage)
	return (*uint64)(&b)
}
