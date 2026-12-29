// Package server is jitllm's serving layer: a ConnectRPC control plane over
// the engine's own orchestration primitives, plus OpenAI- and
// Anthropic-compatible HTTP shims that are thin adapters over the SAME
// internal generate path.
//
// jitllm is an inference OS: it places and moves blocks across every core and
// accelerator, and the caller can force each of those decisions. So
// PlacementService is a first-class surface here, and the compatibility shims
// are adapters beside it.
package server

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/backend/vulkan"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/capabilities"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
	"github.com/jitllm/jitllm/tok"
)

// Config is what a server is built with. Every field has a working default.
type Config struct {
	// ModelDir is where ListModels scans and where a bare name resolves
	// (default "models", relative to the working directory).
	ModelDir string

	// BatchDir is where the OpenAI Files and Batch APIs keep their files
	// (default ".jitllm-batch" under ModelDir).
	BatchDir string

	// MaxBatchRows bounds how many generates of one device model decode as
	// rows of one step (batch.go). Zero takes the engine's bound, the widest
	// step a device runs across sessions; 1 turns batching off, and every
	// generate then runs alone on its gates.
	MaxBatchRows int

	// NoOrchestrate turns the orchestrator off (orchestrate.go): the server
	// then moves no block on its own, and a session runs where the caller and
	// the engine's own relocation leave it.
	NoOrchestrate bool

	// TurnLeases shares a load's cards among the models loaded on the same
	// cards a turn at a time (engine.Turns): n > 0 leases n tokens and hands
	// a lease back between tokens when another model's request nears its
	// deadline, -1 leases a whole phase (request-level sharing). The turn
	// moves the models' instances onto those cards and off them to the CPU
	// where they do not hold them all; the orchestrator leaves such a model
	// to its turns. 0, the default, takes no turns. A load naming several
	// cards takes turns across all of them, and one naming none takes them
	// on whatever the tier opened.
	TurnLeases int
	// TurnTTFT and TurnTBT are the deadlines a waiting request's urgency is
	// measured by: its first token and each next one. Zero takes 10 s and
	// 100 ms.
	TurnTTFT, TurnTBT time.Duration

	// PromptChunk is how many prompt tokens the step loop feeds into one step
	// beside the rows already decoding, which bounds how much admitting a
	// prompt holds each of their tokens up. Zero takes a device prefill chunk
	// (nn.MaxDevicePrefillChunk), the pieces the device would cut it into
	// anyway; a step never carries more than engine.MaxStepRows rows in all.
	PromptChunk int

	// StepPromptTokens bounds the prompt tokens one step carries beside
	// decoding rows, so admitting a prompt holds each of their tokens up by
	// about one decode step rather than a prompt chunk. Zero measures it
	// (stepBudget): the prompt tokens that cost one decode step's time. A
	// step with no decoding row takes PromptChunk whole.
	StepPromptTokens int

	// StepCost is how many decode steps' time a step carrying prompt tokens
	// beside decoding rows may take, when StepPromptTokens measures the
	// budget: the decoding rows' worst inter-token gap against an arriving
	// prompt's time to its first token. Zero (or up to 1) takes
	// DefaultStepCost.
	StepCost float64

	// Fairness is the step loop's policy between throughput and the spread
	// of the requests' waits, 0 to 100 (batchfair.go): 0 serves first come
	// first served and runs each row to its end, the most tokens a second;
	// above it rows are time-sliced (parked for a waiting request after a
	// quantum that shrinks with the level), the prompts admitted after the
	// oldest are fed beside it, and priority is a head start that age
	// overtakes. nil takes DefaultFairness.
	Fairness *int

	// JointSteps is how a decode step whose rows could run as one joint step
	// does run: measured per row count (the default), always joint, or never.
	JointSteps JointSteps

	// PromptSteps is how a step's prompt chunks run (batchapart.go): measured
	// in situ (the default), always as rows of the joint step
	// (JointAlways), or never, each its session's own prefill beside it
	// (JointNever).
	PromptSteps JointSteps

	// DecodeGroups is how many groups the step loop splits a model's
	// decoding rows into when its blocks are on several cards, each group
	// stepping on its own so the groups fill the cards' pipeline
	// (batchgroups.go): 0 or 1 one group (every decoding row in each step);
	// -1 one group per card holding blocks where the device's steps are one
	// kernel for every row count and the groups measure faster per row token
	// than one group, one group elsewhere; n at most n. One group is the
	// default until TestDecodeGroupsHoldUnderLoad passes on two cards.
	DecodeGroups int

	// ROCm is the ROCm library directory the AMD backend loads from, or empty
	// for the default search (backend/hip). jitllmd fills it from JITLLM_ROCM.
	ROCm string

	// TuneStore is where the engine keeps what it measures and tunes on this
	// machine (tune.Store): each device's profile, measured once and pricing
	// it ahead of the hardware table, the tuners' answers and each model's
	// observed step scales. nil is a store held in this process alone, which
	// measures only a host CPU the table holds no row of. jitllmd fills it
	// from -tune-store.
	TuneStore *tune.Store
	// tuneOpts are options of the store a nil TuneStore makes: a gate's
	// other machine.
	tuneOpts []tune.Option

	// DefaultMaxSeq is the KV capacity a session gets when it asks for none.
	// Zero takes the model's own context length.
	DefaultMaxSeq int

	// KVF16 is the KV cache width a load that names none gets: true binary16,
	// false f32, nil the engine's own per-host choice (engine.WithKVF16).
	KVF16 *bool

	// NoHistoryRoom keeps every model's blocks on its card when another
	// model's history there cannot grow: that history's own blocks go to the
	// CPU instead (engine.SetRelocate). By default the orchestrator moves an
	// idle model off the card first (historyRoom).
	NoHistoryRoom bool

	// NoReoffer keeps the blocks a card declined for room at a load on the
	// CPU once room comes back, on every load (engine.WithReoffer).
	NoReoffer bool

	// LoadCores is how many of the CPU's cores a model loading while
	// another runs composes on, every model's regions running on the rest
	// for the composition's length (engine.WithComposeCores): zero the
	// engine's default, negative none lent.
	LoadCores int

	// ComposeKeep is the bytes of composed CPU forms the server keeps once
	// no loaded model holds them, so a model loaded again, or another that
	// forms the same, finds them rather than composing them again
	// (engine.WithComposers): zero keeps none, a form going with the last
	// model holding it. Forms a loaded model holds are shared either way.
	ComposeKeep uint64

	// Outgrow is what makes room for a history that outgrows its card once
	// no other model gives way: blocks to the CPU, history to host memory,
	// or the faster of the two, measured (engine.WithHistoryRoom).
	Outgrow engine.HistoryRoom

	// KeepFree is the memory every load leaves free on each device and on
	// the host (gpu.WithKeepFree, engine.WithKeepFree): budgets are planned
	// with it, and while a model runs, memory another process takes below a
	// floor moves blocks off that device and pages the host's frames out,
	// back when the memory returns. jitllmd's -keep-free.
	KeepFree gpu.KeepFree

	// MemoryPolicy is what the memory watch calls once a change in memory
	// is stable (memwatch.go): nil is DefaultMemoryPolicy, which moves the
	// hottest models' blocks onto a card's room and grows the host's page
	// budgets. NoMemoryWatch starts no watch.
	MemoryPolicy  MemoryPolicy
	NoMemoryWatch bool
	// MemoryWindow is how long another program's change must hold before
	// it is stable (DefaultMemoryWindow), MemoryEvery how often the watch
	// reads (DefaultMemoryEvery) and MemoryCoalesce how long jitllm's own
	// events gather into one call (DefaultMemoryCoalesce). MemoryTicks,
	// where set, is a caller's clock: the watch reads at each time it
	// delivers, taken as the time.
	MemoryWindow, MemoryEvery, MemoryCoalesce time.Duration
	MemoryTicks                               <-chan time.Time
	// MemoryFloor is what the watch keeps free on a card KeepFree gives no
	// floor: the default policy grows only into room past it, and gives
	// what it grew back when free memory falls under it. It changes no
	// budget a load makes. Zero is DefaultMemoryFloor.
	MemoryFloor uint64

	// HostPageCache is the size of the process's host page cache, shared by
	// every model the engine loads (engine.NewPageCache): nil is auto, the
	// room the host's budget leaves. jitllmd's -host-page-cache; resized at
	// run time by SetHostPageCache.
	HostPageCache *sched.Mem

	// PromptStore is where a session created with PromptCache keeps its
	// prompt prefixes; nil refuses such a session. jitllmd's -kv-cache is a
	// engine.FileStore.
	PromptStore engine.KVStore

	// Images bounds the pictures the HTTP shims accept in a chat request, and
	// says whether a picture named by a remote URL is fetched (images.go).
	Images ImagePolicy

	// Version is reported by GetServerInfo.
	Version string

	// NoMemCache turns the per-model memory cache off: every generate then
	// prefills its whole prompt, as a session given no KVStore does.
	NoMemCache bool
	// MemCacheBytes bounds each model's memory cache; zero is an eighth
	// of the model's host share, and never more than an eighth of what the
	// host has available when the cache grows (storeLimit).
	MemCacheBytes uint64
	// TagMaxBytes bounds the bytes of one tag or redact request's texts
	// together; zero is DefaultTagMaxBytes.
	TagMaxBytes int
	// HostBudget is the host memory every loaded model's share is divided
	// from: bytes, or a share of the host's total as sched.HostFree reports
	// it, resolved once by New. Zero -- and a share of a host that reports no
	// total -- asks the host at each load: sched.MemBudget, the smallest of
	// the cgroup's limit, the bound NUMA nodes' memory and what is available,
	// less a slice, plus what this engine's models already hold.
	HostBudget sched.Mem
	// MaxQueue is how many requests one model holds, running or waiting,
	// before it refuses the next with ErrOverloaded: zero is 64, negative
	// unbounded.
	MaxQueue int
	// RetryAfter is what an HTTP refusal for ErrOverloaded tells the client
	// to wait; zero is a second.
	RetryAfter time.Duration
	// WarmLoads warms every load, as LoadOptions.Warm does one: the Connect
	// LoadModel call has no field for it.
	WarmLoads bool
	// OffHeap is told, after every load, unload, pin and change of priority,
	// the page budgets every loaded model's frames may grow to, summed: the
	// off-heap memory the loaded models can reach, 0 with none loaded; and
	// mapped, what they hold off the heap already. The collector's memory
	// limit is process-wide, so the engine does not set it; jitllmd hands
	// goheap.OffHeap here, as cmd/jitllm calls it after its one load
	// (AGENTS.md RULE 2f).
	OffHeap func(budgets, mapped uint64)
	// GC is where the loaded models' weights live and what a budget the
	// engine sizes leaves the Go collector; the zero plan keeps them off the
	// heap (sched.GCPlan).
	GC sched.GCPlan

	// Probe enumerates the hardware. nil takes the real one, which is
	// expensive and exclusive: backend.Open() opens and closes every backend.
	// Tests and deployments that know their topology supply it here.
	Probe func() ([]DeviceInfo, error)

	// Admit, where set, is asked before every device the engine opens or
	// lists (backend.Opts.Admit): a test binary's restriction to the cards
	// it was given. A deployment leaves it nil.
	Admit backend.Restriction

	// OnDemand is how a model a request names but nobody loaded is loaded
	// (library.go): its devices, budget and seam. Path and ModelID are
	// filled per model.
	OnDemand LoadOptions
	// NoOnDemand turns on-demand loading off: a request names a loaded model
	// or fails, as before the models folder was indexed.
	NoOnDemand bool

	// Stores are model store directories (convert/modelstore): a request
	// naming model:tag that the models folder does not hold and a store
	// does imports it into the folder, converted once, and loads it.
	Stores []string
}

// preloadDepth is how many pages a load keeps in flight behind model.Open
// (model.WithPreload): a server's model is opened to be used, so its pages are
// read while the JIT and the device placement run rather than when the first
// request faults them in.
const preloadDepth = 4

func (c *Config) withDefaults() {
	if c.ModelDir == "" {
		c.ModelDir = "models"
	}
	c.ModelDir = absDir(c.ModelDir)
	if c.PromptChunk <= 0 {
		c.PromptChunk = nn.MaxDevicePrefillChunk
	}
	if c.Version == "" {
		c.Version = "dev"
	}
	if c.TagMaxBytes <= 0 {
		c.TagMaxBytes = DefaultTagMaxBytes
	}
	if c.TuneStore == nil {
		c.TuneStore = tune.New(tune.NewMemory(), append([]tune.Option{tune.WithHostOnly()}, c.tuneOpts...)...)
	}
}

// Engine owns every loaded model, every open session, and the gates that
// record which sessions run on which hardware (they never queue one). It is the whole of the server's state; the six
// Connect services and the two HTTP shims are projections of it.
type Engine struct {
	cfg     Config
	started time.Time
	// hostBudget is Config.HostBudget in bytes, resolved by New.
	hostBudget uint64
	// crews is the worker crews every model the server loads runs its CPU
	// device's pools on, so two models on the same cores run one set of
	// workers, taking turns, and their prefills' GOMAXPROCS are held together.
	crews *sched.Crews
	// composers is the CPU composition every model the server loads asks
	// its forms of (engine.WithComposers).
	composers *cpudev.Composers
	// vk is a Vulkan driver held for the server's life, which keeps the ICDs
	// loaded while models load and unload their devices (vulkan.Driver); nil
	// where there is no loader.
	vk *vulkan.Driver

	// details remembers each container's listing details; see detailsCache.
	details detailsCache
	// capsOnce builds the capability manifest once (manifest).
	capsOnce sync.Once
	caps     capabilities.Manifest
	capsErr  error

	mu     sync.RWMutex
	models map[string]*LoadedModel
	// turns is each device SET's turns (Config.TurnLeases), by the devices'
	// identities (turnKey), so two loads over the same cards share one set.
	turns    map[string]*engine.Turns
	sessions map[string]*Session

	// gateMu is separate from mu on purpose. Generate holds a session's own
	// lock while it asks for a gate, and every read path takes mu; one mutex
	// over both would make the lock order depend on which handler ran.
	gateMu sync.Mutex
	gates  map[string]*gate
	// aliases maps a device id a caller may write ("cuda:1", "gpu:0",
	// "vulkan:0") to the gate key of the physical device a loaded tier
	// resolved it to (deviceGateKeys). Guarded by gateMu.
	aliases map[string]string

	seq atomic.Uint64

	// modelDir is Config.ModelDir until SetModelDir moves it.
	modelDir atomic.Pointer[string]

	// The host budget the models divide (budget.go), guarded by mu: total is
	// read at each load (rereadHostLocked), order is the models in load order,
	// and priority gives the favored model all but an eighth. hostAvail, set
	// by a test, replaces sched.MemBudget as the host's answer.
	total     uint64
	hostAvail func() uint64
	// The memory watch (memwatch.go): mem is it once the first load started
	// it, memNotes jitllm's own events for it, memLoaded that a load ended
	// since its last reading, memOwed that a model's history was given back
	// while its device owes it blocks (noteGiveBack), and memMu what keeps a
	// policy's moves and an
	// unload apart. memReader, set by a test, replaces the reading of the
	// cards and the host.
	memOnce   sync.Once
	mem       atomic.Pointer[memWatch]
	memNotes  chan struct{}
	memLoaded atomic.Bool
	memOwed   atomic.Bool
	memMu     sync.Mutex
	memReader func() MemoryChange
	// tries are the policy's opens of a card in flight (reopen), which Close
	// waits for.
	tries    sync.WaitGroup
	order    []string
	priority bool
	favored  string

	preempt preemptStats
	// orch is the orchestrator's record of the moves it made.
	orch orchestrator
	// pools is the per-card budget every tier the engine opens shares, and
	// floor the host's floor every model's instance keeps with the others.
	pools *gpu.PoolRegistry
	floor *engine.PageFloor
	// cache is the process's host page cache, every model's instances
	// paging through it.
	cache *engine.PageCache

	// devices is the hardware probe, taken once. See devices.go for why it is
	// not re-taken on every list.
	devMu   sync.Mutex
	devices []DeviceInfo
	devErr  error
	probed  bool

	// libMu orders read-modify-writes of the models folder's state file;
	// demandMu makes on-demand loads one at a time, so two requests naming
	// the same model load it once (library.go).
	libMu    sync.Mutex
	demandMu sync.Mutex
	// importMu makes store imports one at a time.
	importMu sync.Mutex
}

// manifest is the engine's capability manifest, built once: it reads the
// model library, which a health probe must not wait on per request.
func (e *Engine) manifest() (capabilities.Manifest, error) {
	e.capsOnce.Do(func() { e.caps, e.capsErr = capabilities.WithAPI(e.cfg.Version, API()) })
	return e.caps, e.capsErr
}

// New builds an Engine. It does not touch the hardware; the first ListDevices
// or LoadModel does.
func New(cfg Config) *Engine {
	cfg.withDefaults()
	// One fetch bound for the whole server, shared by every surface.
	cfg.Images = cfg.Images.ready()
	vk, _ := backend.NewVulkanDriver(backend.Opts{Admit: cfg.Admit})
	hostBudget := cfg.HostBudget.Bytes
	if cfg.HostBudget.Share() {
		_, total := sched.HostFree()
		hostBudget = cfg.HostBudget.Of(total)
	}
	cacheSize := sched.Auto()
	if cfg.HostPageCache != nil {
		cacheSize = *cfg.HostPageCache
	}
	return &Engine{
		hostBudget: hostBudget,
		pools:      gpu.NewPoolRegistry(),
		floor:      engine.NewPageFloor(),
		cache:      engine.NewPageCache(cacheSize),
		crews:      sched.NewCrews(),
		composers:  cpudev.NewComposers(cfg.ComposeKeep),
		vk:         vk,
		cfg:        cfg,
		started:    time.Now(),
		models:     map[string]*LoadedModel{},
		sessions:   map[string]*Session{},
		gates:      map[string]*gate{},
		aliases:    map[string]string{},
		memNotes:   make(chan struct{}, 1),
	}
}

// ModelDir is where ListModels scans and a bare name resolves.
func (e *Engine) ModelDir() string {
	if d := e.modelDir.Load(); d != nil {
		return *d
	}
	return e.cfg.ModelDir
}

// SetModelDir moves ModelDir, for a front end whose model folder is a
// setting the person can change while the engine runs.
func (e *Engine) SetModelDir(dir string) {
	dir = absDir(dir)
	e.modelDir.Store(&dir)
}

// absDir is dir made absolute against the working directory, once: the
// library's paths are a load's (ResolvePath), which reads a relative path
// against the models folder, so a folder named relative joined twice.
func absDir(dir string) string {
	if a, err := filepath.Abs(dir); err == nil {
		return a
	}
	return dir
}

// Config returns the configuration the Engine was built with, its defaults
// filled in.
func (e *Engine) Config() Config { return e.cfg }

// gate returns the gate for a device id, creating it on first use.
func (e *Engine) gate(id string) *gate {
	e.gateMu.Lock()
	defer e.gateMu.Unlock()
	if g, ok := e.gates[id]; ok {
		return g
	}
	g := newGate(id)
	e.gates[id] = g
	return g
}

func (e *Engine) nextID(prefix string) string {
	return fmt.Sprintf("%s-%d-%d", prefix, time.Now().UnixNano()/1e6, e.seq.Add(1))
}

// ---------------------------------------------------------------- models

// LoadedModel is one model the Engine holds open: its model.Model, the
// device tier its sessions share, and the sessions created on it.
type LoadedModel struct {
	id   string
	path string
	name string
	m    *model.Model
	// inst is the model's instance: its kernels composed at load for the
	// placement the load states, served to every session by pool.
	inst *engine.Instance
	pool *engine.Pool
	// turns is the cards the model takes turns on with the other models
	// loaded on the same cards (Config.TurnLeases), nil when it takes none.
	turns *engine.Turns
	// decode is the instances the model's decode groups step on beside inst
	// (makeDecodeInstances), guarded by decodeMu: of inst's placement, so
	// groups on several cards each take an instance of their own and overlap
	// rather than take one in turn. Made when the step loop first groups, nil
	// until then; served for generation while a grouped round runs
	// (serveDecode), so a step outside one leases inst and runs every row in
	// one pass.
	decodeMu     sync.Mutex
	decode       []*engine.Instance
	decodeServed int
	// cpu is the CPU device the model's instances run on, and io the options
	// every instance of it is made with (WithCPU(cpu) among them).
	cpu *cpudev.CPU
	io  []engine.Option
	// instDev is the device inst was placed on, guarded by inst's lock.
	instDev  nn.LayerDevice
	loadedAt time.Time

	// dev is the tier, shared by every session of this model: the tier owns
	// the model, a session owns the sequence. nil for a CPU-only model.
	// grammars are the structured-output grammars compiled over this
	// model's tokenizer (grammar.go).
	grammars grammars

	// The tier fields are read through device, gpuTier, devIDs and gateIDs and
	// written only by attachDevice, under devMu: a model loaded CPU-only gets
	// its tier when a session first asks to move to a device.
	devMu     sync.RWMutex
	dev       nn.LayerDevice
	gpu       *gpu.GPU
	closeDev  func()
	deviceIDs []string
	// callerPlaced is a model whose placement the load named (orchestrate.go).
	callerPlaced bool
	// cpuListed is a load whose devices list the CPU (engine.WithCPU): the
	// orchestrator moves its blocks there to make room only then, and to
	// another of its cards before that (demoteDests).
	cpuListed bool
	// keep is a model the orchestrator never demotes to make room for
	// another (Engine.SetKeep), its sessions and its idle instance alike.
	keep atomic.Bool
	// gaveWay is the model whose history this one's blocks left a card for
	// (historyRoom), until this one generates with that one not generating.
	gaveWay atomic.Pointer[LoadedModel]
	// noDevice is why a load that let the server choose its devices opened
	// none, every block running on the CPU device; empty when it opened one
	// or one was opened since. noRoom says it found a card with no room for
	// a context (gpu.ErrNoRoom), which the memory policy opens again once
	// the card has room. Both are under devMu.
	noDevice string
	noRoom   bool
	// hwIDs are the devices the tier opened, by their own ids, whatever the
	// load called them (auto, gpu:0): what a new device is listed beside.
	hwIDs []string
	// attachMu is held for writing by attachDevice and for reading by a
	// session being placed on the tier; open is the load's own options, which
	// a tier opened later takes the session count and config from.
	attachMu sync.RWMutex
	open     LoadOptions
	// gateKeys is the physical devices the tier opened, one gate key each
	// (deviceGateKeys): what a session of this model serialises on. deviceIDs
	// is the spec as written and keys nothing, since `cuda` and `cuda:1` are
	// different text for one shared card.
	gateKeys []string
	// budget is the total the pager is divided from -- the load's, or the
	// last SetPageBudget's -- before the subtractions in hostWeightShare.
	// Guarded by mu.
	budget uint64
	// pin is a budget the caller set for this model (LoadOptions or
	// SetPageBudget), taken off the top of the division; 0 is a share.
	pin       uint64
	maxBlocks int
	// kvBudget caps the bytes this model's sessions' histories hold at once
	// (SetKVBudget, preempt.go); 0 is none. Guarded by mu.
	kvBudget uint64

	// loop batches this model's generates, on its device or on the host
	// (batch.go). nil with batching off. Set before the model is published
	// and never changed.
	loop *stepLoop

	// mu guards the model-level mutations: page budget, and the placement
	// default. Session work does not take it.
	mu sync.Mutex

	sessions map[string]*Session
	// spare is the sessions model_id requests left, reset, for the next to
	// take (Engine.spareSession). Guarded by e.mu.
	spare []*Session

	// embMu guards emb, the idle embedders Embed reuses (embed.go).
	embMu sync.Mutex
	emb   embedders
	// embQ is the embedding requests waiting to share a round (embed.go).
	embQ embedQueue
	// embMax is the positions an embedder's sessions hold, the instance's
	// (instanceMaxSeq).
	embMax int
	// decMu guards dec, the decision model's idle deciders (decide.go).
	decMu sync.Mutex
	dec   deciders
	// tagMu guards tag, a token classifier's idle taggers (tag.go).
	tagMu sync.Mutex
	tag   taggers

	tokensGenerated atomic.Int64
	tokensPrefilled atomic.Int64

	// bk is the model's price book (price.go), made once by bookOnce.
	bookOnce sync.Once
	bk       *cost.Book
	bkErr    error

	// ttft is the memory cache, the instance pool and the admission bound
	// (ttft.go); warmTook is how long the load's warm-up ran.
	ttft     ttft
	warmTook time.Duration
	// generates, prefillNanos and decodeNanos are every finished generate's
	// count and the time it spent in its prefill (the time to its first
	// token, queueing aside) and its decode: /metrics' summaries.
	generates    atomic.Int64
	prefillNanos atomic.Int64
	decodeNanos  atomic.Int64
	// placedKey is where the model's blocks ran at the last generate's end
	// (placementKey), placed counts its changes, and placedTokens and
	// placedNanos are the steady counters at the last one: where the rate on
	// a placement begins. steadyTokens and steadyNanos are the decode of the
	// generates that began and ended on one placement: the rate a placement
	// is judged by (DefaultMemoryPolicy), which a generate a move ran
	// through -- its tokens on the old placement and its wait on the move --
	// would blur.
	placedKey                 atomic.Uint64
	placed                    atomic.Int64
	steadyTokens, steadyNanos atomic.Int64
	placedTokens, placedNanos atomic.Int64
}

// finished records one generate: n tokens decoded, after a prefill of prefill,
// in decode, its decode begun where the blocks were at from and ended where
// they were at to (placementKey).
func (lm *LoadedModel) finished(n int, prefill, decode time.Duration, from, to uint64) {
	lm.tokensGenerated.Add(int64(n))
	lm.generates.Add(1)
	lm.prefillNanos.Add(int64(prefill))
	lm.decodeNanos.Add(int64(decode))
	if lm.placedKey.Swap(to) != to {
		lm.placedTokens.Store(lm.steadyTokens.Load())
		lm.placedNanos.Store(lm.steadyNanos.Load())
		lm.placed.Add(1)
	}
	if from == to {
		lm.steadyTokens.Add(int64(n))
		lm.steadyNanos.Add(int64(decode))
	}
}

// placementKey is a hash of where each of the model's blocks runs.
func (lm *LoadedModel) placementKey() uint64 {
	k := uint64(14695981039346656037)
	in := lm.inst
	if in == nil || lm.m == nil {
		return k
	}
	in.With(func(in *engine.Instance) {
		for li := range lm.m.Cfg.NLayer {
			for _, c := range []byte(in.WhereIs(li)) {
				k = (k ^ uint64(c)) * 1099511628211
			}
			k = (k ^ 0xff) * 1099511628211
		}
	})
	return k
}

// gateIDs is what a session of this model must hold to run: one gate per
// physical device its tier opened, keyed on the device and not on the spec
// text, so models loaded with `cuda` and `cuda:1` share card 1's gate and no
// other. A model with no device runs on the host and queues there.
// in is the instance the session runs on: its lease's, or its model's.
func (s *Session) in() *engine.Instance {
	if l := s.ms.Lease(); l != nil {
		return l.Instance
	}
	return s.lm.inst
}

func (lm *LoadedModel) device() nn.LayerDevice {
	lm.devMu.RLock()
	defer lm.devMu.RUnlock()
	return lm.dev
}

func (lm *LoadedModel) gpuTier() *gpu.GPU {
	lm.devMu.RLock()
	defer lm.devMu.RUnlock()
	return lm.gpu
}

func (lm *LoadedModel) devIDs() []string {
	lm.devMu.RLock()
	defer lm.devMu.RUnlock()
	return lm.deviceIDs
}

// cards is the devices this model's tier opened, by the ids a move may name
// (tierNames) -- what a block of its may be relocated to. The CPU device is
// not one of them: cpuListed says whether the load named it.
func (lm *LoadedModel) cards() []string {
	lm.devMu.RLock()
	defer lm.devMu.RUnlock()
	out := make([]string, 0, len(lm.hwIDs))
	for _, id := range lm.hwIDs {
		if id != CPUGateID {
			out = append(out, id)
		}
	}
	return out
}

// holds is true when the tier has the device id named: by the id it opened
// (cuda:0), or as the load wrote it (gpu:0, a bare backend).
func (lm *LoadedModel) holds(id string) bool {
	lm.devMu.RLock()
	defer lm.devMu.RUnlock()
	return hasString(lm.deviceIDs, id) || hasString(lm.hwIDs, id) || hasString(normaliseDeviceIDs(lm.open.DeviceIDs), id)
}

// closeTiers closes the model's tier.
// closeModel closes the model's decode groups' instances and the instances
// its pool serves, then the model, then the CPU device they ran on. A decode
// instance is the pool's only while a grouped round runs, and one made
// after its round began is never (serveDecode serves them once): the pool's
// close does not reach it, so each is taken back and closed here.
func (lm *LoadedModel) closeModel() error {
	lm.decodeMu.Lock()
	dec := lm.decode
	lm.decode, lm.decodeServed = nil, 0
	lm.decodeMu.Unlock()
	for _, in := range dec {
		if lm.pool.Unserve(in) == nil {
			in.Close()
		}
	}
	lm.pool.Close()
	err := lm.m.Close()
	lm.cpu.Close()
	return err
}

// stepScratchBytes is lm's instance's routed step scratch, held between steps
// for the next (engine.Instance.StepScratchBytes).
func (lm *LoadedModel) stepScratchBytes() uint64 {
	if lm.inst == nil {
		return 0
	}
	return lm.inst.StepScratchBytes()
}

func (lm *LoadedModel) closeTiers() {
	lm.devMu.Lock()
	defer lm.devMu.Unlock()
	lm.closeDev()
}

func (lm *LoadedModel) gateIDs() []string {
	lm.devMu.RLock()
	defer lm.devMu.RUnlock()
	if len(lm.gateKeys) == 0 {
		return []string{CPUGateID}
	}
	// A partial placement runs its remaining blocks on the host, so the host
	// gate is held too. That is not over-locking: those blocks really do run
	// on the same cores another host session would want.
	return append(append([]string{}, lm.gateKeys...), CPUGateID)
}

// deviceGateKeys is the gate key of every device a tier opened -- the
// physical identity it already dedupes on, or the backend and ordinal where
// the backend reports none (gpu.Hardware) -- and records the ids a caller may
// name each device by, so GetDeviceQueue and ListSessions find its gate.
func (e *Engine) deviceGateKeys(g *gpu.GPU) []string {
	hw := g.Hardware()
	keys := make([]string, 0, len(hw))
	e.gateMu.Lock()
	defer e.gateMu.Unlock()
	for _, h := range hw {
		keys = append(keys, h.Key)
		e.aliases[h.Ref] = h.Key
		if h.Name != "" {
			e.aliases[h.Name] = h.Key
		}
	}
	return keys
}

// gateKey is the gate a device id a caller wrote names: the physical device a
// loaded tier resolved it to, or the probe's identity for it, or the id itself
// when neither knows it (a device no model has opened has no queue).
func (e *Engine) gateKey(id string) string {
	if id == CPUGateID {
		return id
	}
	e.gateMu.Lock()
	k, ok := e.aliases[id]
	e.gateMu.Unlock()
	if ok {
		return k
	}
	e.devMu.Lock()
	defer e.devMu.Unlock()
	for _, d := range e.devices {
		if d.ID == id && d.PhysicalID != "" {
			return d.PhysicalID
		}
	}
	return id
}

// infoGateKey is the gate a listed device's queue is on: its physical
// identity when the probe read one, so a card listed under two backends
// reports one queue.
func (e *Engine) infoGateKey(d DeviceInfo) string {
	if d.PhysicalID != "" {
		return d.PhysicalID
	}
	return e.gateKey(d.ID)
}

// LoadOptions is LoadModel's input in Go terms.
type LoadOptions struct {
	Path            string
	ModelID         string
	PageBudgetBytes uint64
	// DeviceIDs are the devices the blocks are offered to; none is
	// DefaultDevices' auto, and the host alone is ["cpu"].
	DeviceIDs       []string
	MaxDeviceBlocks int // -1 means "as many as fit"
	KVF16           *bool
	// DeviceSample forces where a sampled token is drawn
	// (engine.WithDeviceSample); the zero value, auto, draws on the device wherever it serves.
	DeviceSample engine.DeviceSampleMode
	// Placement pins blocks and the head to named devices, in the grammar of
	// engine.ParsePlacement ("0-15=cuda:0,16-31=vulkan:0"); the names are the
	// DeviceIDs entries. Empty leaves every block to the engine.
	Placement string
	// PlacementStrict fails the load when a Placement entry cannot be met,
	// instead of placing that block where the engine would have.
	PlacementStrict bool
	// NoReoffer keeps the blocks a card declined for room at the load on
	// the CPU once room comes back (engine.WithReoffer).
	NoReoffer bool
	// Sessions is how many concurrent sessions every placed linear block
	// reserves a recurrent pair for (gpu.Config.Sessions); attention history
	// is paged and reserves nothing. 0 and 1 are one: a second session then
	// gets what the first left over, and on a full card that is the host.
	Sessions int

	// Keep is Engine.SetKeep at the load: the orchestrator never demotes the
	// model to make room for another.
	Keep bool

	// Warm runs a short prefill and a decode step on a pooled instance before
	// LoadModel returns, so the first request does not pay for the kernels
	// and recordings those emit (ttft.go).
	Warm bool

	// tierConfig adjusts the tier after Sessions is set. Tests use it to put
	// the device into a configuration a gate has to run (a joint step the
	// device refuses); nothing on the wire reaches it.
	tierConfig func(*gpu.Config)
}

// DeviceError is a load that failed on the devices it named rather than on
// the file, so a front end can send the person to the device setting.
type DeviceError struct{ Err error }

func (d *DeviceError) Error() string { return d.Err.Error() }
func (d *DeviceError) Unwrap() error { return d.Err }

// ErrNotFound is returned for an unknown model or session id.
const ErrNotFound serverError = "server: not found"

type serverError string

func (e serverError) Error() string { return string(e) }

// ErrInUse is returned when an unload would orphan live sessions.
const ErrInUse serverError = "server: still in use"

// ErrPlacement is returned for a placement the session's tier cannot make: a
// CPU-only session, a device the tier was not opened with, or a block another
// session is using where it is.
const ErrPlacement serverError = "server: the placement cannot be made"

// ErrExists is returned for a model or session id that is already taken.
const ErrExists serverError = "server: already exists"

// ErrInvalid is returned for a request the caller has to change before it can
// succeed. It is never a server fault: mapped to Internal, it would tell a
// client to retry the identical request.
const ErrInvalid serverError = "server: invalid request"

// ResolvePath turns a bare name into a path under ModelDir. An absolute path
// is taken as given.
func (e *Engine) ResolvePath(p string) string {
	if p == "" {
		return p
	}
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(e.ModelDir(), p)
}

// LoadModel opens a container and the tier that will hold its blocks: the
// devices named, or DefaultDevices' when none are. A GGUF is refused by
// model.Open with a NotConvertedError, which errors.go turns into a
// FailedPrecondition carrying the convert command.
func (e *Engine) LoadModel(o LoadOptions) (*LoadedModel, error) {
	defer e.startMemWatch()
	if o.MaxDeviceBlocks == 0 {
		o.MaxDeviceBlocks = -1
	}
	o.DeviceIDs = DefaultDevices(o.DeviceIDs)
	path := e.ResolvePath(o.Path)
	id := o.ModelID
	if id == "" {
		id = e.nextID("m")
	}

	e.mu.Lock()
	if _, ok := e.models[id]; ok {
		e.mu.Unlock()
		return nil, fmt.Errorf("%w: model id %q is already loaded", ErrExists, id)
	}
	e.mu.Unlock()

	// The share is computed before the open, because model.Open and the tier
	// otherwise read sched.MemBudget() themselves, ignoring what the loaded
	// models already hold. A budget the caller named is a pin. The host is
	// asked again first: what it has to give moved since the last load.
	hostBudget := o.PageBudgetBytes
	e.mu.Lock()
	if e.hostBudget == 0 {
		e.rereadHostLocked()
	}
	e.mu.Unlock()
	if hostBudget == 0 {
		e.mu.Lock()
		hostBudget = e.sharesLocked(id)[id]
		e.mu.Unlock()
	}

	var (
		dev      nn.LayerDevice
		gpux     *gpu.GPU
		closeDev = func() {}
		devIDs   []string
		hwIDs    []string
		gateKeys []string
	)
	g, why, err := e.openTier(o.DeviceIDs, o.Sessions, o.tierConfig, hostBudget)
	if err != nil {
		return nil, err
	}
	if g != nil {
		dev, gpux, closeDev = g, g, g.Close
		devIDs = normaliseDeviceIDs(o.DeviceIDs)
		hwIDs = resolveDeviceIDs(devIDs, g.Hardware())
		gateKeys = e.deviceGateKeys(g)
	}

	// A list of cards alone keeps every block on them, paging where they do
	// not hold the model; auto and a list naming cpu let the engine choose it.
	devs := o.DeviceIDs
	cpuListed, err := gpu.ListsCPU(strings.Join(devs, ","))
	if err != nil {
		closeDev()
		return nil, &DeviceError{err}
	}
	mo := []model.Option{model.WithPreload(preloadDepth), model.WithGCPlan(e.cfg.GC)}
	opts := []engine.Option{engine.WithPageBudget(sched.Bytes(hostBudget)), engine.WithDevices(devs...), engine.WithPool(cpu.WithSched(sched.WithCrews(e.crews))),
		engine.WithTuneStore(e.cfg.TuneStore), engine.WithPageCache(e.cache), engine.WithHistoryRoom(e.cfg.Outgrow),
		engine.WithComposeCores(e.cfg.LoadCores), engine.WithComposers(e.composers)}
	kv := cmp.Or(o.KVF16, e.cfg.KVF16)
	if kv != nil {
		opts = append(opts, engine.WithKVF16(*kv))
	}
	opts = append(opts, engine.WithDeviceSample(o.DeviceSample))
	// Any generate may speculate (Speculation): a card forms what keeps its
	// verified rows when it places the blocks.
	opts = append(opts, engine.WithSpeculation(true))
	if f, err := gpu.HostFloor(strings.Join(o.DeviceIDs, ","), e.cfg.KeepFree); err == nil && !f.Zero() {
		opts = append(opts, engine.WithKeepFree(f), engine.WithPageFloor(e.floor))
	}
	if o.NoReoffer || e.cfg.NoReoffer {
		opts = append(opts, engine.WithReoffer(false))
	}
	if o.Placement != "" {
		pl, err := engine.ParsePlacement(o.Placement, o.PlacementStrict)
		if err != nil {
			closeDev()
			return nil, &DeviceError{err}
		}
		if err := namedDevicesOpen(pl, gpux); err != nil {
			closeDev()
			return nil, &DeviceError{err}
		}
		opts = append(opts, engine.WithPlacement(pl))
	}
	// A host model the step loop runs steps its sessions' rows as one pass
	// (engine.StepRuns' routed arm, a matmul over the rows) or one session after
	// another (a matvec each), as the joint choice decides per step. Its
	// contract is that a row comes out as it does alone, to the bit, so a
	// seeded sampler draws the same tokens either way
	// (TestHostBatchSampledRowsEqualAlone).
	m, err := model.Open(path, mo...)
	if err != nil {
		closeDev()
		return nil, err
	}
	// The model's CPU device: its workers views of the engine's crews, so
	// every model's instances take turns on one set of workers.
	cd, err := engine.OpenCPU(opts...)
	if err != nil {
		m.Close()
		closeDev()
		return nil, err
	}
	opts = append(opts, engine.WithCPU(cd))

	lm := &LoadedModel{
		id:        id,
		path:      path,
		name:      strings.TrimSuffix(filepath.Base(path), filepath.Ext(path)),
		m:         m,
		pool:      engine.NewPool(),
		cpu:       cd,
		io:        opts,
		loadedAt:  time.Now(),
		dev:       dev,
		gpu:       gpux,
		closeDev:  closeDev,
		deviceIDs: devIDs,
		hwIDs:     hwIDs,
		gateKeys:  gateKeys,
		budget:    hostBudget,
		pin:       o.PageBudgetBytes,
		open:      o,
		maxBlocks: o.MaxDeviceBlocks,
		cpuListed: cpuListed,
		noDevice:  whyText(why),
		noRoom:    errors.Is(why, gpu.ErrNoRoom),
		sessions:  map[string]*Session{},
		// A load that names the host alone, or caps the device blocks, is a
		// placement the caller chose: the orchestrator leaves it (and its
		// sessions) where it is.
		callerPlaced: o.MaxDeviceBlocks >= 0 || len(o.DeviceIDs) == 1 && o.DeviceIDs[0] == "cpu",
	}
	lm.keep.Store(o.Keep)
	lm.io = append(lm.io, engine.WithRoomMaker(func() bool { return e.historyRoom(lm) }))
	{
		if err := e.makeInstance(lm); err != nil {
			lm.closeModel()
			closeDev()
			return nil, err
		}
	}
	// Token-level sharing covers every card the load named, not one
	// (server/turns.go): a model that does not fit one card takes its turn
	// across the cards it needs. A load that opened no device takes no
	// turns -- there is nothing to share.
	if e.cfg.TurnLeases != 0 && g != nil && len(g.Hardware()) > 0 {
		lm.turns = e.turnsOn(g.Hardware())
		lm.pool.TakeTurns(lm.turns)
	}
	if e.cfg.MaxBatchRows != 1 {
		lm.loop = newStepLoop(e, lm)
	}
	e.initTTFT(lm, o)

	e.mu.Lock()
	if _, ok := e.models[id]; ok {
		e.mu.Unlock()
		lm.closeLoop()
		lm.closeModel()
		closeDev()
		return nil, fmt.Errorf("%w: model id %q is already loaded", ErrExists, id)
	}
	e.models[id] = lm
	e.order = append(e.order, id)
	e.mu.Unlock()
	// The models already loaded give up the bytes this one now holds.
	e.rebudget()
	if o.Warm || e.cfg.WarmLoads {
		// A model that cannot run a five-token prompt is not loaded: the
		// first request would find out instead.
		if err := e.warm(lm); err != nil {
			e.UnloadModel(id, true)
			return nil, err
		}
	}
	e.memLoaded.Store(true)
	e.memNote()
	return lm, nil
}

// makeInstance composes lm's instance for the placement its load states and
// serves it to the model's sessions: the one composition a session of the
// model sees.
func (e *Engine) makeInstance(lm *LoadedModel) error {
	in, err := engine.NewInstance(lm.m, e.instanceMaxSeq(lm), lm.io...)
	if err != nil {
		return err
	}
	if dev := lm.device(); dev != nil {
		max := lm.maxBlocks
		if max == 0 {
			max = -1
		}
		if err := in.SetDeviceLayers(dev, max); err != nil {
			in.Close()
			return err
		}
	}
	// Every session leases the instance: how many rows a step carries is the
	// step loop's (MaxBatchRows), and with batching off sessions still take
	// turns a token at a time rather than a reply at a time.
	if err := lm.pool.Serve(in, math.MaxInt32); err != nil {
		in.Close()
		return err
	}
	lm.inst, lm.instDev = in, lm.device()
	lm.embMax = e.instanceMaxSeq(lm)
	e.applyPageBudget(lm, in)
	return nil
}

// makeDecodeInstances composes the instances the model's decode groups step
// on, n in all with inst, when the step loop first groups its decoding rows:
// each made with the model's options (its placement among them) and its
// blocks moved where inst's are now, then served for generation. The tier
// owns the weights and a session its history, so an instance more is its
// composition, made here and not in a step, and its step scratch; a session
// leasing one or another moves nothing between instances of one placement.
func (e *Engine) makeDecodeInstances(lm *LoadedModel, n int) error {
	lm.decodeMu.Lock()
	defer lm.decodeMu.Unlock()
	if len(lm.decode) >= n {
		return nil
	}
	var at []string
	lm.inst.With(func(in *engine.Instance) { at = in.Locations() })
	for len(lm.decode) < n {
		in, err := engine.NewInstance(lm.m, e.instanceMaxSeq(lm), lm.io...)
		if err != nil {
			return err
		}
		if dev := lm.device(); dev != nil {
			max := lm.maxBlocks
			if max == 0 {
				max = -1
			}
			if err := in.SetDeviceLayers(dev, max); err != nil {
				in.Close()
				return err
			}
		}
		var merr error
		in.Place(func(in *engine.Instance) {
			for li, to := range in.Locations() {
				if li < len(at) && to != at[li] && merr == nil {
					_, merr = in.MoveBlocks(li, li+1, at[li])
				}
			}
		})
		if merr != nil {
			in.Close()
			return merr
		}
		lm.decode = append(lm.decode, in)
		e.applyPageBudget(lm, in)
	}
	return nil
}

// serveDecode serves the first n decode instances for generation, one a
// group of the round, and takes the rest back from the pool, which refuses
// while a session still leases one: they stay served until the next round's
// end finds them free. An instance a round made beyond those served is
// served here; one served beyond n would let a group's rows lease several
// instances (dealByLease).
func (lm *LoadedModel) serveDecode(n int) error {
	lm.decodeMu.Lock()
	defer lm.decodeMu.Unlock()
	n = min(n, len(lm.decode))
	was := lm.decodeServed
	for i := was; i < n; i++ {
		if err := lm.pool.Serve(lm.decode[i], math.MaxInt32, engine.PhaseGenerate); err != nil {
			for _, x := range lm.decode[was:i] {
				lm.pool.Unserve(x)
			}
			return err
		}
	}
	for i := n; i < was; i++ {
		if err := lm.pool.Unserve(lm.decode[i]); err != nil {
			for _, x := range lm.decode[n:i] {
				lm.pool.Serve(x, math.MaxInt32, engine.PhaseGenerate)
			}
			return err
		}
	}
	lm.decodeServed = n
	return nil
}

// isDecode reports whether in is one of the model's decode instances.
func (lm *LoadedModel) isDecode(in *engine.Instance) bool {
	lm.decodeMu.Lock()
	defer lm.decodeMu.Unlock()
	return slices.Contains(lm.decode, in)
}

// instances is every instance of the model's: inst, then its decode groups'.
func (lm *LoadedModel) instances() []*engine.Instance {
	lm.decodeMu.Lock()
	defer lm.decodeMu.Unlock()
	return append([]*engine.Instance{lm.inst}, lm.decode...)
}

// placeAll runs f on in under Place, then on every other instance of the
// model's, mirror true: a placement is the model's, so the instances a
// session may lease hold one, and a session leasing one or another moves
// nothing. A caller reads what f found only where mirror is false.
func (lm *LoadedModel) placeAll(in *engine.Instance, f func(in *engine.Instance, mirror bool)) error {
	if err := in.Place(func(in *engine.Instance) { f(in, false) }); err != nil {
		return err
	}
	for _, x := range lm.instances() {
		if x == in {
			continue
		}
		if err := x.Place(func(x *engine.Instance) { f(x, true) }); err != nil {
			return err
		}
	}
	return nil
}

// tierOptions are the options every tier of this server opens with, whether it
// opens (openTier) or takes a device later (attachDevice).
func (e *Engine) tierOptions(sessions int, tierConfig func(*gpu.Config), hostBudget uint64) []gpu.Option {
	return []gpu.Option{
		gpu.WithROCm(e.cfg.ROCm),
		gpu.WithTuneStore(e.cfg.TuneStore),
		gpu.WithAdmit(e.cfg.Admit),
		gpu.WithHostBudget(hostBudget),
		gpu.WithKeepFree(e.cfg.KeepFree),
		// Every model's tier spends one card's memory once, so the room one
		// model gives back is the next one's (orchestrate.go).
		gpu.WithPoolRegistry(e.pools),
		gpu.WithRoomNotify(e.memNotes),
		gpu.WithConfig(func(c *gpu.Config) {
			c.Sessions = sessions
			// The step loop (newStepLoop) runs steps of up to MaxStepRows
			// rows: the device reserves their scratch at placement, or a card
			// the blocks filled refuses the step.
			if e.cfg.MaxBatchRows != 1 {
				c.StepRows = engine.MaxStepRows
			}
			if tierConfig != nil {
				tierConfig(c)
			}
		}),
	}
}

// openTier opens the tier for the devices named, or returns nil when they name
// only the host. Only "auto" degrades to the host when it cannot open,
// and noDevice says why: a spec that names a device asked for that device, and
// silently answering on the CPU would be a wrong answer with a right shape.
// LoadModel opens the model's tier with it, and attachTier opens one for a
// model that had none.
func (e *Engine) openTier(ids []string, sessions int, tierConfig func(*gpu.Config), hostBudget uint64) (g *gpu.GPU, noDevice error, err error) {
	spec := strings.Join(ids, ",")
	if spec == CPUGateID {
		return nil, nil, nil
	}
	es, err := gpu.ParseDevices(spec)
	if err != nil {
		return nil, nil, &DeviceError{err}
	}
	wantsDevice := false
	for _, x := range es {
		wantsDevice = wantsDevice || x.Device()
	}
	if !wantsDevice {
		return nil, nil, nil
	}
	g, err = gpu.OpenWith(append(e.tierOptions(sessions, tierConfig, hostBudget), gpu.WithDevices(spec))...)
	if err != nil {
		if len(es) != 1 || es[0].API != "auto" {
			return nil, nil, &DeviceError{err}
		}
		return nil, err, nil
	}
	return g, nil, nil
}

// whyText is an error's text, empty for none.
func whyText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// whyNoDevice is why the model runs with no device (noDevice), and whether
// its load found a card with no room for a context (noRoom).
func (lm *LoadedModel) whyNoDevice() (string, bool) {
	lm.devMu.RLock()
	defer lm.devMu.RUnlock()
	return lm.noDevice, lm.noRoom
}

// DefaultDevices is the placement a load takes when the caller names none:
// auto, the device the tier measures fastest and the other cards of its
// backend (gpu.ParseDevices) with the CPU beside them, a model on the fewest
// cards that hold it, and the host alone when the machine
// has no device, saying why (LoadPlacement.NoDevice). Every device is "all".
// The host alone is asked for by name, as ["cpu"].
func DefaultDevices(ids []string) []string {
	if len(ids) == 0 {
		return []string{"auto"}
	}
	return ids
}

// resolveDeviceIDs names the devices a tier opened, so a session of the model
// can be moved between them by id.
func resolveDeviceIDs(ids []string, hw []gpu.Hardware) []string {
	// The ids the tier opened, by name, whatever was asked: a selector, a
	// "gpu:0" ordinal or a bare backend. attachDevice joins a new device to
	// this list, and a selector cannot be listed beside another device.
	if len(hw) == 0 {
		return ids
	}
	out := make([]string, 0, len(hw))
	for _, h := range hw {
		out = append(out, h.Ref)
	}
	return out
}

// normaliseDeviceIDs drops the specs that name no device, so gateIDs does not
// queue on a gate called "auto".
func normaliseDeviceIDs(ids []string) []string {
	out := make([]string, 0, len(ids))
	for _, id := range ids {
		id = strings.TrimSpace(id)
		if id == "" || id == CPUGateID {
			continue
		}
		// Strip a `=BYTES` budget suffix: it names a limit, not a device.
		if j := strings.IndexByte(id, '='); j >= 0 {
			id = id[:j]
		}
		out = append(out, id)
	}
	return out
}

// Model returns the loaded model with this id, or ErrNotFound.
func (e *Engine) Model(id string) (*LoadedModel, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	lm, ok := e.models[id]
	if !ok {
		return nil, fmt.Errorf("%w: model %q", ErrNotFound, id)
	}
	return lm, nil
}

// Models returns every loaded model, sorted by id.
func (e *Engine) Models() []*LoadedModel {
	e.mu.RLock()
	defer e.mu.RUnlock()
	out := make([]*LoadedModel, 0, len(e.models))
	for _, lm := range e.models {
		out = append(out, lm)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].id < out[j].id })
	return out
}

// UnloadModel closes a model. Every instance must be closed before its Model, so
// force closes the sessions first rather than letting the ordering contract be
// violated by a caller who did not know about it.
func (e *Engine) UnloadModel(id string, force bool) (closed int, err error) {
	e.memMu.Lock()
	defer e.memMu.Unlock()
	e.mu.Lock()
	lm, ok := e.models[id]
	if !ok {
		e.mu.Unlock()
		return 0, fmt.Errorf("%w: model %q", ErrNotFound, id)
	}
	var victims []*Session
	for _, s := range lm.sessions {
		victims = append(victims, s)
	}
	if len(victims) > 0 && !force {
		e.mu.Unlock()
		return 0, fmt.Errorf("%w: model %q has %d open session(s); pass force to close them",
			ErrInUse, id, len(victims))
	}
	delete(e.models, id)
	e.order = without(e.order, id)
	for _, s := range victims {
		delete(e.sessions, s.id)
	}
	spare := lm.spare
	lm.spare = nil
	e.mu.Unlock()

	for _, s := range victims {
		s.close()
	}
	for _, s := range spare {
		s.close()
	}
	closed = len(victims)
	e.closeIdle(lm)
	// The loop goes after the sessions -- their generates hold its rows until
	// they end -- and before the model it steps.
	lm.closeLoop()
	lm.closeEmbedders()
	lm.closeDeciders()
	lm.closeTaggers()
	if cerr := lm.closeModel(); cerr != nil {
		err = cerr
	}
	lm.closeTiers()
	// The remaining models grow into what this one held.
	e.rebudget()
	e.memNote()
	return closed, err
}

func without(ids []string, id string) []string {
	out := ids[:0]
	for _, x := range ids {
		if x != id {
			out = append(out, x)
		}
	}
	return out
}

// Close tears the whole engine down in the order the engine requires.
func (e *Engine) Close() {
	e.stopMemWatch()
	e.tries.Wait()
	e.mu.Lock()
	models := make([]*LoadedModel, 0, len(e.models))
	for _, lm := range e.models {
		models = append(models, lm)
	}
	sessions := make([]*Session, 0, len(e.sessions))
	for _, s := range e.sessions {
		sessions = append(sessions, s)
	}
	e.models = map[string]*LoadedModel{}
	e.sessions = map[string]*Session{}
	e.order = nil
	e.mu.Unlock()

	for _, s := range sessions {
		s.close()
	}
	for _, lm := range models {
		lm.closeLoop()
		e.closeIdle(lm)
		lm.closeEmbedders()
		lm.closeDeciders()
		lm.closeTaggers()
		lm.closeModel()
		lm.closeTiers()
	}
	e.cache.Close()
	e.vk.Close()
}

// HostPageCache is the process's host page cache.
func (e *Engine) HostPageCache() *engine.PageCache { return e.cache }

func (lm *LoadedModel) closeLoop() {
	if lm.loop != nil {
		lm.loop.close()
	}
}

// ---------------------------------------------------------------- sessions

// Session is one sequence on a loaded model: a engine.Instance, its sampler and
// the counters the stats calls report. Work on it is serialised by its own
// lock; a generate with only a model_id runs on an ephemeral one.
type Session struct {
	id      string
	modelID string
	lm      *LoadedModel
	// ms is the session's history; it leases the model's instance (lm.inst)
	// for each phase of a generate.
	ms     *engine.Session
	maxSeq int

	// mu serialises this session's own work. A session is one sequence, so two
	// concurrent generates on it are a caller error rather than a queue.
	mu sync.Mutex
	// move is a move between devices waiting for a token boundary
	// (Engine.MoveBlocks), under moveMu: a generate serves it between two
	// tokens, and an idle session where it was asked.
	moveMu sync.Mutex
	move   *moveReq
	// tier is the model's tier this session's instance was attached to, or nil
	// for an instance still on the host alone. Read without mu (a move must not
	// wait for a generate to finish), so it is a box behind an atomic.
	tier atomic.Pointer[tierBox]

	sampling engine.Sampler
	// undrawn is why the session has no draw of its own to give a generate
	// that asks for none (sessionSampler), nil where it has one.
	undrawn error
	created time.Time
	// cached is a session with a prompt store of its own: a generate that
	// starts its sequence restores from it and seals into it.
	cached bool
	// storeOn says the instance is attached to the model's memory cache for the
	// generate in hand (attachStore). Guarded by mu.
	storeOn bool
	// shares says it shares the model's pages held once (attachStore), which
	// ending takes the instance's references back (unshare). Guarded by mu.
	shares bool
	// spec is the session's speculation for generates that carry none, and
	// specRan a generate that stopped inside a speculative round: the model
	// ran rows past the last token the reply kept, so the session cannot be
	// continued (under mu).
	spec    Speculation
	specRan bool
	// unfed is the token a generate that ended at its max_tokens kept and
	// the model did not run: the history's next position, fed in front of
	// whatever continues it (under mu).
	unfed []int32
	// rows are the pictures the history holds, by the key their rows were
	// named by: what rebuilds the history on a fresh session (history).
	// Guarded by mu.
	rows map[model.RowsKey]model.Span

	lastUsed  atomic.Int64
	generated atomic.Int64
	prefilled atomic.Int64
	running   atomic.Bool
	queuePos  atomic.Int32

	// Every reported figure is a snapshot taken under s.mu. engine.Instance's
	// fields are written by Forward with no lock, so reading them from a stats
	// handler mid-generate is a data race, and taking s.mu there would block
	// for the whole generation. The session publishes a snapshot at create,
	// after every placement change and at the end of every generate.
	snapPos       atomic.Int32
	snapKV        atomic.Uint64
	snapDevBlocks atomic.Int32
	snapAt        atomic.Int64
	snapPlacement atomic.Pointer[placementSnapshot]
	// snapBatched is whether a generate here would decode as a row of the
	// model's step loop (Engine.joins), as of the snapshot.
	snapBatched atomic.Bool
	// snapSeam and snapSeamSettled are Instance.SeamTuned as of the snapshot:
	// the tuner is written by Forward, so TuneSeam reports these.
	snapSeam        atomic.Int32
	snapSeamSettled atomic.Bool

	cancelMu sync.Mutex
	cancel   context.CancelFunc

	closed atomic.Bool

	// priority, parked and snapHist are preemption's (preempt.go): the order
	// a session is parked in, whether it is parked, and its history's bytes
	// as of the last snapshot (engine.Instance.HistoryBytes).
	priority atomic.Int32
	parked   atomic.Bool
	// pinned is a session the caller placed (RelocateBlocks, SetPlacement,
	// Pin): the orchestrator never demotes it to make room for another
	// (orchestrate.go).
	pinned   atomic.Bool
	snapHist atomic.Uint64
	// parkView is the memory cache view a parked session's pages are pinned
	// in (park), released when it resumes. Guarded by mu.
	parkView *engine.PinnedStore
}

// SessionOptions is CreateSession's input.
type SessionOptions struct {
	ModelID string
	// modelName is GenerateOptions.ModelName, for a request's own session.
	modelName       string
	SessionID       string
	MaxSeq          int
	DeviceIDs       []string
	MaxDeviceBlocks int
	// callerPlaced is a session whose request named its devices: like a
	// positive MaxDeviceBlocks, a placement the orchestrator leaves alone.
	callerPlaced bool
	Relocate     bool
	// KeepOffCpu turns off what an instance does by default when its context
	// outgrows the device: hand a block to the host. A device choice that
	// leaves the CPU out is kept, and the token takes the device's refusal.
	KeepOffCpu bool
	// Sampling is the session's own draw, nil for the one the model's
	// container states (engine.StatedSampler).
	Sampling *engine.Sampler
	// KVStore keeps the session's prompt prefixes, so a prompt that starts as
	// an earlier one did resumes from its cached keys and values; CacheKey
	// names what may be shared (engine.Instance.SetCacheKey).
	KVStore  engine.KVStore
	CacheKey string

	// Speculation is the default for generates that carry none.
	Speculation Speculation
	// PromptCache keeps the prompt prefixes in Config.PromptStore: the wire's
	// form of KVStore, refused when the server has no store.
	PromptCache bool
}

// Speculation is speculative decoding for a generate (engine.Speculator):
// drafts verified in one pass of the model, by the model's own prediction
// block where it carries one and by prompt lookup otherwise. Greedy output is
// plain greedy decode's token for token; with prompt lookup a sampled
// generate drafts nothing. A generate that continues its session decodes
// plainly, since a Speculator starts on an empty sequence, and so does one
// whose prompt has spans; a speculative generate prefills alone, outside the
// step loop and the session's prompt store.
type Speculation struct {
	Enabled bool
	// Draft is the tokens drafted a round; zero is the engine's choice.
	Draft int
}

// check refuses the options no session can be made from, as ErrInvalid.
func (o *SessionOptions) check(store engine.KVStore) error {
	switch {
	case o.MaxSeq < 0:
		return fmt.Errorf("%w: max_seq %d is negative", ErrInvalid, o.MaxSeq)
	case o.MaxDeviceBlocks < -1:
		return fmt.Errorf("%w: max_device_blocks %d: want -1 (as many as fit) or more", ErrInvalid, o.MaxDeviceBlocks)
	case o.Relocate && o.KeepOffCpu:
		return fmt.Errorf("%w: relocate_while_serving and keep_off_cpu contradict each other", ErrInvalid)
	case o.PromptCache && o.KVStore == nil && store == nil:
		return fmt.Errorf("%w: prompt_cache needs a prompt store, and this server has none (jitllmd serve -kv-cache DIR)", ErrInvalid)
	case o.CacheKey != "" && !o.PromptCache && o.KVStore == nil:
		return fmt.Errorf("%w: cache_key names what a prompt store shares; set prompt_cache", ErrInvalid)
	}
	return nil
}

// CreateSession builds a engine.Instance and offers its blocks to the model's
// tier. The tier's Attach gives this instance its own device session, which is
// what makes two sessions on one card correct -- see gpu.GPU.Attach.
func (e *Engine) CreateSession(o SessionOptions) (*Session, error) {
	if err := o.check(e.cfg.PromptStore); err != nil {
		return nil, err
	}
	lm, err := e.resolveModel(o.ModelID)
	if err != nil {
		return nil, err
	}
	o.ModelID = lm.id
	if lm.m.Cfg.NonCausal {
		return nil, fmt.Errorf("%w: model %q is an encoder: it has no decoder session to generate "+
			"from; embed with it instead", ErrInvalid, lm.called(o.modelName))
	}
	if o.PromptCache && o.KVStore == nil {
		// Through the model's memory cache when it has one, which layers
		// over the same store (ttft.go, layered).
		o.KVStore = e.cfg.PromptStore
		if lm.ttft.kv != nil {
			o.KVStore = lm.ttft.kv
		}
	}
	maxSeq := o.MaxSeq
	if maxSeq <= 0 {
		maxSeq = e.defaultMaxSeq(lm)
	}
	id := o.SessionID
	if id == "" {
		id = e.nextID("s")
	}

	e.mu.Lock()
	if _, ok := e.sessions[id]; ok {
		e.mu.Unlock()
		return nil, fmt.Errorf("%w: session id %q", ErrExists, id)
	}
	e.mu.Unlock()

	// The session is a history on the model's instance, which was composed
	// and placed at load: opening it composes nothing.
	lm.attachMu.RLock()
	defer lm.attachMu.RUnlock()
	tierDev := lm.device()
	ms, err := lm.pool.NewSession(maxSeq)
	if err != nil {
		return nil, fmt.Errorf("server: open a session of %d positions on model %q: %w", maxSeq, lm.called(o.modelName), err)
	}
	lm.ttft.sessionsOpened.Add(1)
	// Placement is the instance's: a session's placement options move it, and
	// every session leasing it with it.
	if o.MaxDeviceBlocks != 0 || o.Relocate || o.KeepOffCpu {
		lm.placeAll(lm.inst, func(in *engine.Instance, _ bool) {
			if o.MaxDeviceBlocks > 0 && tierDev != nil {
				in.SetGPULayers(o.MaxDeviceBlocks)
			}
			if o.Relocate {
				in.SetRelocate(true)
			}
			if o.KeepOffCpu {
				in.SetRelocate(false)
			}
		})
	}
	if o.KVStore != nil {
		ms.SetKVStore(o.KVStore)
		if o.CacheKey != "" {
			// A refused key leaves the process-local default: the cache still
			// serves this run, just not the next one.
			ms.SetCacheKey(o.CacheKey)
		}
	}

	sampling, undrawn := sessionSampler(o.Sampling, lm, maxSeq, o.modelName)
	s := &Session{
		id:       id,
		modelID:  lm.id,
		lm:       lm,
		ms:       ms,
		maxSeq:   maxSeq,
		sampling: sampling,
		undrawn:  undrawn,
		created:  time.Now(),
		cached:   o.KVStore != nil,
		spec:     o.Speculation,
	}
	// A session that states its own placement is the caller's: the
	// orchestrator never demotes it (orchestrate.go).
	if o.MaxDeviceBlocks > 0 || o.callerPlaced {
		s.pinned.Store(true)
	}
	s.lastUsed.Store(time.Now().UnixMilli())
	s.tier.Store(&tierBox{tierDev})
	s.mu.Lock()
	s.refresh()
	s.mu.Unlock()

	e.mu.Lock()
	// The model may have been unloaded while this instance was being placed. An
	// unload closes the sessions it finds, so one registered after it would be
	// an instance outliving its Model.
	if e.models[lm.id] != lm {
		e.mu.Unlock()
		ms.Close()
		return nil, fmt.Errorf("%w: model %q was unloaded", ErrNotFound, lm.called(o.modelName))
	}
	if _, ok := e.sessions[id]; ok {
		e.mu.Unlock()
		ms.Close()
		return nil, fmt.Errorf("%w: session id %q", ErrExists, id)
	}
	e.sessions[id] = s
	lm.sessions[id] = s
	e.mu.Unlock()
	return s, nil
}

// placementSnapshot is the session's placement as of the last time it was safe
// to read. See the snap* fields on session.
type placementSnapshot struct {
	runs        [][2]int
	declines    []engine.DeviceDecline
	headOnDev   bool
	demotions   int
	relocations int
	reclaims    int
	relocating  bool
	takenAt     time.Time
	// on is the device each block is on, by block; "" for a host block or a
	// device the tier did not name.
	on []string
	// hist is each block's history cost (engine.Instance.BlockHistory).
	hist []blockHistory
}

// blockHistory is one block's engine.Instance.BlockHistory.
type blockHistory struct {
	perPos, state uint64
	window        int
}

// refresh republishes the snapshot. The caller MUST hold s.mu.
func (s *Session) refresh() {
	s.in().As(s.ms, func(st *engine.Instance) {
		s.snapPos.Store(int32(st.Pos() + len(s.unfed)))
		s.snapKV.Store(st.KVBytes())
		s.snapHist.Store(st.HistoryBytes())
		s.snapDevBlocks.Store(int32(st.GPULayers()))
		s.snapAt.Store(time.Now().UnixMilli())
		s.snapBatched.Store(s.lm.loop != nil && stepsJointly(st))
		blocks, settled := st.SeamTuned()
		s.snapSeam.Store(int32(blocks))
		s.snapSeamSettled.Store(settled)
		s.snapPlacement.Store(&placementSnapshot{
			runs:        st.DeviceBlocks(),
			declines:    st.DeviceDeclines(),
			headOnDev:   st.HeadOnDevice(),
			demotions:   st.DeviceDemotions(),
			relocations: st.Relocations(),
			reclaims:    st.Reclaims(),
			relocating:  st.Relocating(),
			takenAt:     time.Now(),
			on:          blocksOn(st, s.lm.m.Cfg.NLayer),
			hist:        historyOf(st, s.lm.m.Cfg.NLayer),
		})
	})
}

// blocksOn is the device each block of st is on, "" for the host.
func blocksOn(st *engine.Instance, n int) []string {
	on := make([]string, n)
	for li := range on {
		on[li], _ = st.DeviceOf(li)
	}
	return on
}

// historyOf is what each block of st's history costs.
func historyOf(st *engine.Instance, n int) []blockHistory {
	h := make([]blockHistory, n)
	for li := range h {
		h[li].perPos, h[li].window, h[li].state = st.BlockHistory(li)
	}
	return h
}

// placement returns the last published snapshot, never nil.
func (s *Session) placement() *placementSnapshot {
	if p := s.snapPlacement.Load(); p != nil {
		return p
	}
	return &placementSnapshot{}
}

// Session returns the open session with this id, or ErrNotFound.
func (e *Engine) Session(id string) (*Session, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	s, ok := e.sessions[id]
	if !ok {
		return nil, fmt.Errorf("%w: session %q", ErrNotFound, id)
	}
	return s, nil
}

// Sessions returns every open session, sorted by id.
func (e *Engine) Sessions() []*Session {
	e.mu.RLock()
	defer e.mu.RUnlock()
	out := make([]*Session, 0, len(e.sessions))
	for _, s := range e.sessions {
		out = append(out, s)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].id < out[j].id })
	return out
}

// CloseSession removes the session from the Engine and its model, cancels a
// generate in flight on it and closes its instance once that generate has let
// go. An unknown id is ErrNotFound.
func (e *Engine) CloseSession(id string) error {
	e.mu.Lock()
	s, ok := e.sessions[id]
	if !ok {
		e.mu.Unlock()
		return fmt.Errorf("%w: session %q", ErrNotFound, id)
	}
	delete(e.sessions, id)
	delete(s.lm.sessions, id)
	e.mu.Unlock()
	s.close()
	// Its history is given back: the model's weights may take the bytes.
	e.applyPageBudget(s.lm, nil)
	e.noteGiveBack(s.lm)
	return nil
}

func (s *Session) close() {
	if s.closed.Swap(true) {
		return
	}
	s.cancelGeneration()
	s.mu.Lock()
	defer s.mu.Unlock()
	// A move waiting for a token boundary will not get one; the instance's Close
	// gives back what it prepared.
	s.moveMu.Lock()
	r := s.move
	s.move = nil
	s.moveMu.Unlock()
	if r != nil {
		r.done <- moveRes{err: fmt.Errorf("%w: session %q closed", ErrNotFound, s.id)}
	}
	if s.parkView != nil {
		// A session closed while parked never faults its pages back: they
		// stop being pinned, and the memory cache evicts them in turn.
		s.parkView.Release()
		s.parkView = nil
	}
	s.ms.Close()
}

// joinable says the instance the session runs on steps sessions' rows
// together (stepsJointly), read under its lock.
func (s *Session) joinable() bool {
	ok := false
	s.in().As(s.ms, func(in *engine.Instance) { ok = stepsJointly(in) })
	return ok
}

// steppable is joinable's device arm (engine.Instance.Steppable).
func (s *Session) steppable() bool {
	ok := false
	s.in().As(s.ms, func(in *engine.Instance) { ok = in.Steppable() })
	return ok
}

// recurrenceAdvanced is engine.Instance.RecurrenceAdvanced of the session's
// last step.
func (s *Session) recurrenceAdvanced() bool {
	ok := false
	s.in().As(s.ms, func(in *engine.Instance) { ok = in.RecurrenceAdvanced() })
	return ok
}

// reset starts the session's sequence over, on the instance it leases for a
// prompt.
func (s *Session) reset(ctx context.Context) error {
	in, err := s.ms.Hold(ctx, engine.PhasePrefill)
	if err != nil {
		return err
	}
	in.Reset()
	s.ms.Unhold(in)
	s.unfed = s.unfed[:0]
	return nil
}

func (s *Session) cancelGeneration() bool {
	s.cancelMu.Lock()
	defer s.cancelMu.Unlock()
	if s.cancel == nil {
		return false
	}
	s.cancel()
	return true
}

// ---------------------------------------------------------------- generate

// PromptKind says which member of Prompt is meant. An explicit tag beats
// guessing from which field is non-empty: a caller may legitimately ask to
// generate from an EMPTY continuation of an existing session.
type PromptKind int

// The prompt kinds: none (a continuation of the session's own sequence),
// text to encode, token ids as given, and chat messages to render through the
// model's template.
const (
	PromptNone PromptKind = iota
	PromptText
	PromptIDs
	PromptChat
	// PromptSpans is token and embedding spans, a chat turn with a picture in
	// its history; it runs alone, never as a row of the step loop.
	PromptSpans
)

// ChatInput is a chat prompt: the messages, an optional system prompt given
// apart from them (HasSystem says it was), and what the template is asked to
// render.
type ChatInput struct {
	Messages            []model.ChatMessage
	System              string
	HasSystem           bool
	AddGenerationPrompt bool
	TemplateName        string
	// Images is the conversation's pictures in the order the client sent
	// them; Messages[i].Images says how many are message i's. The engine lays
	// them out where the model's chat template puts its image markers
	// (Engine.pictureSpans), so a chat with pictures runs as PromptSpans.
	Images []image.Image
	// Videos is its videos, in the order the client sent them;
	// Messages[i].Videos says how many are message i's, laid out where the
	// template puts a video part.
	Videos []Video
	// Tools is the tool list the template renders, a JSON array in the
	// OpenAI shape ([{"type": "function", "function": {...}}]); nil for none.
	Tools []byte
	// ToolChoice is what the reply may do with Tools. One that forces a
	// call (required, or a named tool) holds the reply to the model's own
	// tool-call syntax around the tool's schema (tools.go); every choice is
	// handed to a template that reads tool_choice.
	ToolChoice model.ToolChoice
	// Vars are the request's own template variables, handed to the chat
	// template beside its messages (model.ChatOptions): chat_template_kwargs,
	// reasoning_effort, think. nil for none.
	Vars model.TemplateVars
}

// Prompt is what a generate runs: the member Kind names is the one read. A
// chat with pictures, laid out as PromptSpans, keeps its Chat beside the
// spans for its tools.
type Prompt struct {
	Kind PromptKind
	Text string
	// Images is a PromptText's pictures, each standing where Text holds
	// Marker, in order (/completion's multimodal prompt): the model's
	// leading specials come first, then the text with its special tokens
	// parsed and the pictures wrapped in the markers the container states
	// (textPictureSpans).
	Images []image.Image
	Marker string
	IDs    []int32
	Chat   *ChatInput
	Spans  []model.Span
}

// GenerateOptions is the one request shape: the Connect InferenceService and
// both HTTP shims build one, so there is no second generate path.
type GenerateOptions struct {
	SessionID string
	ModelID   string
	// ModelName is the name the caller addressed the model by (BindTarget
	// sets it), which errors repeat: a client that sent a file name cannot
	// act on an id it never saw. Empty names the model by ModelID.
	ModelName string

	Prompt    Prompt
	MaxTokens int
	// PredictTime, when set, ends the reply at its first token whose text
	// holds a newline once this long has passed since decoding began, as
	// FinishMaxTokens: /completion's t_max_predict_ms.
	PredictTime time.Duration
	// MinIndent, when set, ends the reply at a line past its first newline
	// that starts with fewer than MinIndent spaces or tabs before its first
	// other character, as FinishMaxTokens: /completion's n_indent.
	MinIndent int
	// Progress asks for an EventProgress when the prompt begins, at each
	// chunk's start after it and when the prompt is in: /completion's
	// return_progress.
	Progress bool
	Sampling *engine.Sampler
	Stop     []string
	Continue bool
	Echo     bool
	// Reasoning asks for a chat reply's reasoning apart from its answer:
	// each Token's Think, its Text the answer alone, stop strings matched in
	// the answer. The block is the one the model's tool form marks
	// (model.ReasoningStream), and a prompt that leaves the reply nothing to
	// reason in sends the reply as it is.
	Reasoning    bool
	QueueTimeout time.Duration
	// IgnoreEOS keeps generating past an end-of-generation token, up to
	// MaxTokens: the token is emitted and fed like any other (the
	// ignore_eos field, beyond the OpenAI API). Stop strings still end the
	// generate. Under a grammar or a forced tool call the reply does not end while the grammar lets it go
	// on, and ends where the grammar can go no further.
	IgnoreEOS bool
	// CachePrompt is a request that marked a cache breakpoint (Anthropic's
	// cache_control). Every generate that starts its sequence goes through
	// the memory cache already; a marked one also reports the positions it
	// computed as written to the cache.
	CachePrompt bool
	// Priority is a request's claim on the host budget (prioritise): ""
	// leaves it as it is.
	Priority string
	// DecodeGroups bounds the decode groups the model's step loop splits its
	// rows into while this request decodes (Config.DecodeGroups): 1 keeps
	// every row in one step, 0 leaves it to the server.
	DecodeGroups int
	// Speculation overrides the session's; nil takes it.
	Speculation *Speculation
	// Grammar constrains the output to a grammar's text (grammar.Parse, the
	// compiled JSON Schema or a compatibility endpoint's grammar): every
	// sampled token keeps it inside the grammar, and the reply ends where the
	// grammar does. A constrained generate is a row of the step loop like any
	// other, its mask taken on the logits its step reads back, and does not
	// decode speculatively.
	Grammar string
	// maskSkip, set by a gate, leaves the grammar's mask off at that step
	// (counting from 1) and the output free after it: the break the
	// structured-output gates must see.
	maskSkip int
	// from is the leading prompt positions a choice of a named session's
	// request spends rebuilding that session's history (generateN): its
	// echo, prompt logprobs and prompt counts start after them.
	from int
	// LogitBias is added to the logits before every penalty and cut: each
	// entry's bias at its
	// token, or at every token of its text, the entries summed where they
	// meet; -Inf bans a token. A biased generate decodes as a constrained
	// one does.
	LogitBias []TokenBias
	// Logprobs puts each sampled token's log-probability on its Token event,
	// with the TopLogprobs (0 to the vocabulary) most likely alternatives.
	// They are the model's raw distribution, before temperature and penalties
	// (engine.Logprobs).
	Logprobs    bool
	TopLogprobs int
	// PostSampling reads them after every sampler instead (/completion's
	// post_sampling_probs): each a probability under the distribution the
	// token's draw drew from, the alternatives its survivors alone
	// (engine.Instance.SampledProbs). A speculative round draws a span before
	// its tokens are read, so a generate asking for them does not speculate.
	PostSampling bool
	// Seeds, when it holds more than one, asks for that many continuations
	// of one prompt (OpenAI's n): choice i samples with Seeds[i] and its
	// events carry Event.Choice = i. The prompt is prefilled once; every
	// other choice restores its pages and its logits (generateN).
	Seeds []int64
}

// TokenBias is one logit_bias entry: Bias at token ID, or at every token
// Text encodes to (without specials) where Text is set.
type TokenBias struct {
	ID   int32
	Text string
	Bias float32
}

// EventKind discriminates Event.
type EventKind int

// The event kinds, in the order a generate emits them: a Progress per prompt
// chunk when GenerateOptions.Progress asks, one Started, a Token per sampled
// token, one Finished.
const (
	EventStarted EventKind = iota
	EventToken
	EventFinished
	EventProgress
)

// Progress is how far a generate's prompt has run, /completion's
// prompt_progress: of Total positions, Cached the memory cache restored and
// Done restored or run so far, Elapsed since the prompt began.
type Progress struct {
	Total, Cached, Done int
	Elapsed             time.Duration
}

// Started is a generate's first event past its prompt's progress, sent once
// the prompt is prefilled:
// how long the request queued and behind how many, where the model's blocks
// ran, and how long the prefill took.
type Started struct {
	SessionID    string
	ModelID      string
	Ephemeral    bool
	PromptTokens int
	QueuedFor    time.Duration
	QueueDepth   int32
	DeviceBlocks int
	CPUBlocks    int
	DeviceIDs    []string
	Prefill      time.Duration
	Execution    ExecutionMode
	// Batched is set when the generate decodes as a row of its model's step
	// loop (batch.go) rather than alone on its gates.
	Batched bool
	// Restored is how many of the prompt's positions came out of a prompt
	// store rather than being computed: all of them for every choice of an
	// n > 1 request but the first.
	Restored int
	// Tools reads this choice's tool calls from its tokens, in the model's
	// own syntax, when the request declared tools; nil otherwise. A shim
	// feeds it every Token's ID (tools.go).
	Tools *model.ToolStream
}

// Token is one step of the output. Every sampled token is sent, its Text
// empty while held back for a stop string or a partial rune; ID -1 carries
// text alone (the echoed prompt at Index -1, or the held-back tail).
type Token struct {
	ID   int32
	Text string
	// Think is the reasoning this token resolved, when the generate asked
	// for it apart (GenerateOptions.Reasoning).
	Think string
	Index int
	// Logprob is set on a sampled token when the request asked for logprobs.
	Logprob *TokenLogprob
}

// TokenLogprob is a sampled token's log-probability and the most likely
// alternatives at its step, most likely first. Text is the token alone,
// decoded on its own: its bytes, which may be part of a rune.
type TokenLogprob struct {
	Text    string
	Logprob float32
	Top     []TopToken
	// Null is an echoed prompt's first token, which nothing before it
	// predicts: OpenAI's null.
	Null bool
	// Sampled says Logprob and Top's hold probabilities after every sampler
	// (GenerateOptions.PostSampling), not log-probabilities.
	Sampled bool
}

// TopToken is one alternative at a step.
type TopToken struct {
	ID      int32
	Text    string
	Logprob float32
}

// newLogprobs is a generate's logprobs working set, nil when it asked for none.
func newLogprobs(o GenerateOptions) *engine.Logprobs {
	if !o.Logprobs {
		return nil
	}
	return &engine.Logprobs{N: o.TopLogprobs}
}

// tokenDecoder is what takeLogprob reads a token's text through.
type tokenDecoder interface {
	Decode(ids []int32) string
}

// takeLogprob is the event's copy of one step's logprobs, from in's
// composed log-softmax: the working set is reused next step, so the event
// owns its own slice.
func takeLogprob(in *engine.Instance, l *engine.Logprobs, v tokenDecoder, logits []float32, next int32) (*TokenLogprob, error) {
	if l == nil {
		return nil, nil
	}
	lp, err := in.Logprobs(l, logits, next)
	if err != nil {
		return nil, err
	}
	return logprobEvent(v, l, next, lp, false), nil
}

// takeSampled is takeLogprob after every sampler (GenerateOptions.PostSampling):
// next's probability and its survivors' likeliest under the distribution
// smp's draw over logits drew from, read before next is observed.
func takeSampled(in *engine.Instance, l *engine.Logprobs, v tokenDecoder, smp *engine.Sampler, logits []float32, next int32) (*TokenLogprob, error) {
	if l == nil {
		return nil, nil
	}
	p, err := in.SampledProbs(l, smp, logits, next)
	if err != nil {
		return nil, err
	}
	return logprobEvent(v, l, next, p, true), nil
}

// logprobEvent is the event's copy of next's value and l's alternatives.
func logprobEvent(v tokenDecoder, l *engine.Logprobs, next int32, lp float32, sampled bool) *TokenLogprob {
	out := &TokenLogprob{Text: v.Decode([]int32{next}), Logprob: lp, Sampled: sampled}
	out.Top = make([]TopToken, len(l.Top))
	for i, t := range l.Top {
		out.Top[i] = TopToken{ID: t.ID, Text: v.Decode([]int32{t.ID}), Logprob: t.Logprob}
	}
	return out
}

// promptLogprobs prefills ids on st a chunk of rows at a time with every
// row's logits (engine.Instance.PrefillLogits): each prompt token after the
// first gets its log-probability under the rows before it (takeLogprob), the
// first a null, and the last row's logits are what the first sampled token is
// drawn from.
func (lm *LoadedModel) promptLogprobs(st *engine.Instance, ids []int32, l *engine.Logprobs) ([]float32, []*TokenLogprob, error) {
	const chunk = 64
	nv, nd := lm.m.Cfg.NVocab, lm.m.Cfg.NEmbd
	rows, hid := make([]float32, min(chunk, len(ids))*nv), make([]float32, min(chunk, len(ids))*nd)
	out := make([]*TokenLogprob, len(ids))
	out[0] = &TokenLogprob{Text: lm.m.Vocab.Decode(ids[:1]), Null: true}
	last := make([]float32, nv)
	for a := 0; a < len(ids); a += chunk {
		n := min(chunk, len(ids)-a)
		if err := st.PrefillLogits(ids[a:a+n], rows[:n*nv], hid[:n*nd]); err != nil {
			return nil, nil, err
		}
		for j := range n {
			row := rows[j*nv : (j+1)*nv]
			if g := a + j; g+1 < len(ids) {
				tl, err := takeLogprob(st, l, lm.m.Vocab, row, ids[g+1])
				if err != nil {
					return nil, nil, err
				}
				out[g+1] = tl
			} else {
				copy(last, row)
			}
		}
	}
	return last, out, nil
}

// FinishReason mirrors the proto enum.
type FinishReason int

// The reasons a generate ends: a stop string matched, MaxTokens reached, an
// end-of-generation token sampled, the context cancelled, or an error.
const (
	FinishUnspecified FinishReason = iota
	FinishStop
	FinishMaxTokens
	FinishEOS
	FinishCancelled
	FinishError
)

// Finished is a generate's last event: why it ended, the token counts, the
// prefill and decode times, the decode rate with the bytes a token reads (so
// the rate can be checked against the read wall), and the session's position.
type Finished struct {
	Reason           FinishReason
	StopMatched      string
	PromptTokens     int
	CompletionTokens int
	Prefill          time.Duration
	Decode           time.Duration
	TokensPerSecond  float64
	BytesPerToken    uint64
	Position         int
	// Restored is how many of PromptTokens came from the memory cache or a prompt store.
	Restored int
	// Truncated says the reply stopped at the end of the session's context
	// (/completion's truncated).
	Truncated bool
}

// Event is one message of a generate's stream: Kind says which of Started,
// Token, Finished and Progress is set.
type Event struct {
	// Choice is the continuation an event belongs to, 0 unless the request
	// asked for several (GenerateOptions.Seeds).
	Choice   int
	Kind     EventKind
	Started  *Started
	Token    *Token
	Finished *Finished
	Progress *Progress
}

// promptProgress is a generate's EventProgress while its prompt runs alone
// (GenerateOptions.Progress): the first when the prompt begins, what the
// memory cache restored counted done, one at each chunk's start after it, and
// the last when the prompt is in. base is the sequence's position before the
// prompt, which a continued session's history holds.
type promptProgress struct {
	on                bool
	emit              func(Event) error
	total, base, done int
	cached            int
	sent              bool
	start             time.Time
	err               error
}

// at is the prompt's progress at the sequence's position pos.
func (p *promptProgress) at(pos int) {
	if !p.on || p.err != nil {
		return
	}
	done := pos - p.base
	if !p.sent {
		p.cached, p.sent = done, true
	} else if done == p.done {
		return
	}
	p.done = done
	p.err = p.emit(Event{Kind: EventProgress, Progress: &Progress{Total: p.total, Cached: p.cached, Done: done,
		Elapsed: time.Since(p.start)}})
}

// end is the prompt in, restored of it from the memory cache: its first
// event when no chunk sent one, and its last. Nothing after it is the
// prompt's.
func (p *promptProgress) end(restored int) error {
	if !p.sent {
		p.at(p.base + restored)
	}
	p.at(p.base + p.total)
	p.on = false
	return p.err
}

// indentRule is GenerateOptions.MinIndent read over a reply's text as it
// comes: once the reply holds a newline, each line must start with at least
// min spaces or tabs before its first other character.
type indentRule struct {
	min           int
	newline, text bool
	indent        int
}

// short says chunk, the reply's next text, starts a line short of its
// indentation: the reply ends on it.
func (r *indentRule) short(chunk string) bool {
	if r.min <= 0 {
		return false
	}
	for i := 0; i < len(chunk); i++ {
		switch c := chunk[i]; {
		case c == '\n':
			r.newline, r.text, r.indent = true, false, 0
		case r.text:
		case c == ' ' || c == '\t':
			r.indent++
		default:
			r.text = true
			if r.newline && r.indent < r.min {
				return true
			}
		}
	}
	return false
}

// pastPredictTime says a reply whose decode began at start ends on a token
// of text chunk: it holds a newline and limit (GenerateOptions.PredictTime)
// has passed.
func pastPredictTime(limit time.Duration, start time.Time, chunk string) bool {
	return limit > 0 && strings.Contains(chunk, "\n") && time.Since(start) > limit
}

// tokenLimit is a request's completion length: what it asked for, never more
// than room, the positions left in the session's context. A request that asks
// for none runs until the model ends its reply or fills the context, as
// OpenAI's API reads an absent max_tokens. Either way a reply that reaches the
// end of the context finishes as FinishMaxTokens, not on a full KV cache.
func tokenLimit(asked, room int) int {
	room = max(room, 0)
	if asked <= 0 || asked > room {
		return room
	}
	return asked
}

// Generate is the one generate path. The first event reports how long the
// request queued -- for a gate, or for a row of its model's step loop -- and
// how many were ahead, so a caller does not mistake a queue for a slow model.
func (e *Engine) Generate(ctx context.Context, o GenerateOptions, emit func(Event) error) (err error) {
	// Two admissions, in this order: the model's request queue here, first,
	// so a request it refuses builds nothing and parks nobody; then, once the
	// prompt is known, the KV budget (admitKV), which may park idle sessions
	// to make room for this one.
	//
	// A model named rather than a session is resolved first: by id, file
	// name or alias, loaded on demand when it is in the models folder.
	if o.SessionID == "" && o.ModelID != "" {
		lm, err := e.resolveModel(o.ModelID)
		if err != nil {
			return err
		}
		if o.ModelName == "" && lm.id != o.ModelID {
			o.ModelName = o.ModelID
		}
		o.ModelID = lm.id
	}
	if lm := e.modelOf(o); lm != nil {
		done, err := e.admitQueue(lm)
		if err != nil {
			return err
		}
		defer done()
	}
	if len(o.Seeds) > 1 {
		return e.generateN(ctx, o, emit)
	}
	if len(o.Seeds) == 1 {
		if o.Sampling == nil {
			return fmt.Errorf("%w: a seed with no sampler", ErrInvalid)
		}
		sm := *o.Sampling
		sm.Seed = o.Seeds[0]
		o.Sampling = &sm
	}
	s, ephemeral, err := e.resolveSession(o)
	if err != nil {
		return err
	}
	if ephemeral {
		defer e.releaseEphemeral(s)
	}
	if o.Priority != "" {
		if err := e.prioritise(s.lm, o.Priority); err != nil {
			return err
		}
	}

	// One sequence, one generate. A second concurrent call on the same session
	// is a caller error and blocking here is the kind answer to it.
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed.Load() {
		return fmt.Errorf("%w: session %q is closed", ErrNotFound, s.id)
	}
	// The instance is leased for this generate's phases and handed back at its
	// end: an idle session holds no lease, only its history.
	defer s.ms.Release()

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	s.cancelMu.Lock()
	s.cancel = cancel
	s.cancelMu.Unlock()
	defer func() {
		s.cancelMu.Lock()
		s.cancel = nil
		s.cancelMu.Unlock()
	}()

	lm := s.lm
	if lm.m.Vocab == nil {
		return fmt.Errorf("server: model %q has no tokenizer: %v", lm.called(o.ModelName), lm.m.TokErr)
	}

	if o.Prompt.Kind == PromptText && len(o.Prompt.Images) > 0 {
		sp, err := textPictureSpans(s, o)
		if err != nil {
			return err
		}
		o.Prompt = Prompt{Kind: PromptSpans, Spans: sp}
	}
	if o.Prompt.Kind == PromptChat && o.Prompt.Chat.carriesMedia() {
		sp, err := pictureSpans(s, o)
		if err != nil {
			return err
		}
		// Chat stays beside the spans: its tools are what a forced call's
		// grammar and the reply's call parsing read.
		o.Prompt = Prompt{Kind: PromptSpans, Spans: sp, Chat: o.Prompt.Chat}
	}
	if o.Prompt.Kind == PromptSpans {
		if len(o.Prompt.Spans) == 0 {
			return fmt.Errorf("%w: the prompt is empty", ErrInvalid)
		}
	}
	ids, err := e.encode(lm, o.Prompt, o.ModelName)
	if err != nil {
		return err
	}
	spans := o.Prompt.Kind == PromptSpans
	if !spans && len(ids) == 0 && !o.Continue {
		return fmt.Errorf("%w: the prompt is empty and continue_session was not set", ErrInvalid)
	}
	if !spans && len(ids) == 0 {
		return fmt.Errorf("%w: continue_session with no prompt has no token to run", ErrInvalid)
	}
	// A continued history that ends on a token its last generate kept and did
	// not run takes it as the prompt's first position. Nothing fed, it stays
	// the history's next.
	held := 0
	if o.Continue && len(s.unfed) > 0 {
		held = len(s.unfed)
		if spans {
			o.Prompt.Spans = append([]model.Span{{Tokens: slices.Clone(s.unfed)}}, o.Prompt.Spans...)
		} else {
			ids = append(slices.Clone(s.unfed), ids...)
		}
		prev, at := s.unfed, s.ms.Pos()
		s.unfed = nil
		defer func() {
			if len(s.unfed) == 0 && s.ms.Pos() == at {
				s.unfed = prev
			}
		}()
	}

	// A request whose client has already gone does no prompt work and sends
	// no GenerateStarted, on whichever path would have run it.
	if err := ctx.Err(); err != nil {
		return context.Cause(ctx)
	}

	// Room for this generate's history, parking idle sessions of the model
	// if its KV budget is short (preempt.go), and this session back if it
	// was the one parked.
	// tail is the prompt's last token ids, which a forced tool call's grammar
	// reads; npos is the positions the prompt takes, a picture's rows included.
	tail, npos := ids, len(ids)
	if spans {
		npos = model.SpanPositions(o.Prompt.Spans, lm.m.Cfg.NEmbd)
		tail = nil
		for i := len(o.Prompt.Spans) - 1; i >= 0 && tail == nil; i-- {
			tail = o.Prompt.Spans[i].Tokens
		}
	}
	if err := e.admitKV(s, npos+tokenLimit(o.MaxTokens, s.ms.Limit()-s.ms.Pos()-npos)); err != nil {
		return err
	}
	// A conversation that is talking runs on a card whenever one can hold
	// it, idle ones giving way (orchestrate.go).
	if err := e.promote(s); err != nil {
		return err
	}
	spec := s.spec
	if o.Speculation != nil {
		spec = *o.Speculation
	}
	speculate := spec.Enabled && !spans && !o.Continue && !(o.Echo && o.Logprobs) && !(o.Sampling != nil && (o.Sampling.Infill || o.Sampling.Adaptive || o.Sampling.Stages != nil)) &&
		!o.PostSampling
	var con *constraint
	if tc, err := lm.toolConstraint(o, tail); err != nil {
		return err
	} else if tc != nil {
		con = tc
	} else if o.Grammar != "" {
		m, err := lm.matcher(o.Grammar)
		if err != nil {
			return err
		}
		con = &constraint{m: m, st: m.Start()}
	}
	if con != nil {
		con.on = o.IgnoreEOS
	}
	if len(o.LogitBias) > 0 {
		ub, err := lm.logitBias(o.LogitBias)
		if err != nil {
			return err
		}
		if con == nil {
			con = &constraint{}
		}
		con.ub, con.biased = ub, make([]float32, len(ub))
	}
	if o.Continue && s.specRan {
		return fmt.Errorf("%w: session %q stopped inside a speculative round, and its model ran past the "+
			"reply; it cannot be continued -- generate without continue_session", ErrInvalid, s.id)
	}

	// The model's memory cache, for a generate that starts its sequence
	// (ttft.go). The instance is reset here, before the store is attached or
	// taken away: both want position 0. A speculative generate prefills
	// through its Speculator, which neither restores nor seals, so it runs
	// without the store rather than leave pages named by a prompt it did not
	// record.
	store := e.useStore(s, o) && !speculate && !(o.Echo && o.Logprobs)
	if !o.Continue {
		if err := s.reset(ctx); err != nil {
			return err
		}
		if err := s.attachStore(ctx, store); err != nil {
			return err
		}
		clear(s.rows)
	}
	for _, sp := range o.Prompt.Spans {
		if sp.Rows() && sp.Key != nil {
			if s.rows == nil {
				s.rows = map[model.RowsKey]model.Span{}
			}
			s.rows[*sp.Key] = sp
		}
	}

	if lp := e.joins(s); lp != nil && !speculate {
		// A session with a prompt store of its own restores from it as the
		// model's memory cache does, and seals into it the same way.
		return e.generateBatched(ctx, lp, s, o, ids, tail, held, ephemeral, store || (s.cached && !o.Continue && !(o.Echo && o.Logprobs)), con, emit)
	}

	// ---- recorded as running on its devices; nothing waits here.
	gs := e.gatesFor(lm.gateIDs())
	var waited time.Duration
	depth := gs.acquire(s.id)
	defer gs.release()

	s.running.Store(true)
	defer s.running.Store(false)
	s.lastUsed.Store(time.Now().UnixMilli())

	// ---- prefill. A sequence that starts here stops between chunks when its
	// client goes; one that continues keeps its history whole, so it does not.
	// Each chunk's start is the prompt's progress, when the request asks.
	prefillStart := time.Now()
	prompted := len(ids)
	if spans {
		prompted = model.SpanPositions(o.Prompt.Spans, lm.m.Cfg.NEmbd)
	}
	prog := promptProgress{on: o.Progress, emit: emit, total: prompted, base: s.ms.Pos(), start: prefillStart}
	if !o.Continue || o.Progress {
		s.ms.SetPrefillInterrupt(func(pos int) bool {
			prog.at(pos)
			return !o.Continue && ctx.Err() != nil
		})
		defer s.ms.SetPrefillInterrupt(nil)
	}
	if !o.Continue {
		s.specRan = false
	}
	sampler, err := s.draw(o.Sampling)
	if err != nil {
		return err
	}
	if spans {
		sampler.PrimeSpans(o.Prompt.Spans[min(held, 1):])
	} else {
		sampler.Prime(ids[held:])
	}
	var logits []float32
	var sp *engine.Speculator
	var first int32
	restored := 0
	var promptLP []*TokenLogprob
	// firstLP and pendLP are a speculative generate's first token's and its
	// round's pending tokens' log-probabilities.
	var firstLP *TokenLogprob
	var pendLP []*TokenLogprob
	// The prefill runs on the instance the session leases for it, held for
	// the whole prompt.
	st, err := s.ms.Hold(ctx, engine.PhasePrefill)
	if err != nil {
		return err
	}
	switch {
	case speculate:
		opts := []engine.SpecOption{engine.WithSpecDraft(spec.Draft)}
		if !o.IgnoreEOS {
			opts = append(opts, engine.WithSpecStop(lm.m.Vocab.IsEOG))
		}
		if o.Logprobs {
			opts = append(opts, engine.WithSpecLogits())
		}
		if con != nil {
			opts = append(opts, engine.WithSpecConstraint(con.spec(st)))
		}
		if sp, err = st.Speculate(opts...); err != nil {
			s.ms.Unhold(st)
			return fmt.Errorf("%w: %v", ErrInvalid, err)
		}
		defer sp.Close()
		if first, err = sp.Start(ids, &sampler); err == nil && o.Logprobs {
			firstLP, err = takeLogprob(st, newLogprobs(o), lm.m.Vocab, sp.Logits(0), first)
		}
	case spans:
		if o.Continue {
			// A continued session's history holds its earlier pictures as
			// rows already; the new spans follow them.
			logits, err = st.PrefillMixed(o.Prompt.Spans...)
		} else {
			logits, err = st.PrefillCachedMixed(o.Prompt.Spans...)
		}
		restored = s.ms.KVRestored()
	case o.Echo && o.Logprobs:
		logits, promptLP, err = lm.promptLogprobs(st, ids, newLogprobs(o))
	case (s.cached || store) && !o.Continue:
		logits, err = st.PrefillCached(ids)
		restored = s.ms.KVRestored()
	default:
		logits, err = st.Prefill(ids)
	}
	if errors.Is(err, engine.ErrPrefillInterrupted) {
		// Part of a prompt nobody is waiting for: give the sequence back
		// whole rather than leave it half-prefilled.
		st.Reset()
		s.ms.Unhold(st)
		return context.Cause(ctx)
	}
	devBlocks := st.GPULayers()
	s.ms.Unhold(st)
	if err != nil {
		return err
	}
	if err := prog.end(restored); err != nil {
		return err
	}
	lm.ttft.restored.Add(int64(restored))
	lm.ttft.computed.Add(int64(prompted - restored))
	s.prefilled.Add(int64(prompted))
	lm.tokensPrefilled.Add(int64(prompted))
	prefill := time.Since(prefillStart)
	if held > 0 {
		prompted -= held
		if !spans {
			ids = ids[held:]
		}
	}
	if o.from > 0 {
		prompted, restored = prompted-o.from, max(restored-o.from, 0)
		if !spans {
			ids = ids[o.from:]
		}
		if len(promptLP) > 0 {
			promptLP = promptLP[o.from:]
		}
	}

	tools, err := lm.toolStream(o, tail)
	if err != nil {
		return err
	}
	if err := emit(Event{Kind: EventStarted, Started: &Started{
		SessionID:    s.id,
		ModelID:      lm.id,
		Ephemeral:    ephemeral,
		PromptTokens: prompted,
		QueuedFor:    waited,
		QueueDepth:   depth,
		DeviceBlocks: devBlocks,
		CPUBlocks:    lm.m.Cfg.NLayer - devBlocks,
		DeviceIDs:    lm.devIDs(),
		Prefill:      prefill,
		Execution:    ExecutionParallel,
		Restored:     restored,
		Tools:        tools,
	}}); err != nil {
		return err
	}

	if o.Echo && !spans {
		if err := emit(Event{Kind: EventToken, Token: &Token{
			ID: -1, Text: lm.m.Vocab.Decode(ids), Index: -1,
		}}); err != nil {
			return err
		}
		// The prompt's log-probabilities ride on tokens of no text after it.
		for _, tl := range promptLP {
			if err := emit(Event{Kind: EventToken, Token: &Token{ID: -1, Index: -1, Logprob: tl}}); err != nil {
				return err
			}
		}
	}

	// ---- decode.
	maxTokens := tokenLimit(o.MaxTokens, s.ms.Limit()-s.ms.Pos())

	text := lm.replyText(o, tail)
	reason := FinishMaxTokens
	stopMatched := ""
	out := make([]int32, 0, min(maxTokens, 4096))
	decodeStart := time.Now()
	from := lm.placementKey()
	ind := indentRule{min: o.MinIndent}
	n := 0
	// pend is what a speculative round decided and the reply has not taken
	// yet; the first is Start's.
	var pend []int32
	if sp != nil {
		pend, pendLP = []int32{first}, []*TokenLogprob{firstLP}
	}

	lpw := newLogprobs(o)
	// pending is the token ForwardSample already drew, -1 when the next one
	// is drawn from logits. Only a reply that wants no row after the prompt
	// takes it -- no grammar mask and no logprobs, both of which read the
	// host's logits -- so a device holding the head selects the candidates
	// and only they move to the CPU.
	pending := int32(-1)
	for ; n < maxTokens; n++ {
		if ctx.Err() != nil {
			reason = FinishCancelled
			break
		}
		var next int32
		var tlp *TokenLogprob
		switch {
		case sp == nil && pending >= 0:
			next = pending
			sampler.Observe(next)
		case sp == nil:
			in, err := s.ms.Hold(ctx, engine.PhaseGenerate)
			if err != nil {
				return err
			}
			lg := logits
			if con != nil && n+1 != o.maskSkip {
				lg, err = con.mask(in, logits)
			}
			if err == nil {
				next, err = in.Sample(&sampler, lg)
			}
			switch {
			case err == nil && o.PostSampling:
				// The distribution the draw drew from, the grammar's mask in
				// it.
				tlp, err = takeSampled(in, lpw, lm.m.Vocab, &sampler, lg, next)
			case err == nil:
				// The model's raw distribution, before the grammar's mask, as
				// before temperature and penalties.
				tlp, err = takeLogprob(in, lpw, lm.m.Vocab, logits, next)
			}
			s.ms.Unhold(in)
			if err != nil {
				return err
			}
			sampler.Observe(next)
			if con != nil && !con.accept(next) {
				if n+1 != o.maskSkip {
					return fmt.Errorf("server: token %d is outside the grammar its mask allowed", next)
				}
				con.m = nil // the gate's break: the reply leaves its grammar
			}
		case len(pend) == 0:
			// Every token a round returns is observed into the sampler.
			sp.Limit(maxTokens - n)
			in, err := s.ms.Hold(ctx, engine.PhaseGenerate)
			if err != nil {
				return err
			}
			pend, err = sp.Next(&sampler)
			pendLP = pendLP[:0]
			for i := 0; err == nil && lpw != nil && i < len(pend); i++ {
				var tl *TokenLogprob
				tl, err = takeLogprob(in, lpw, lm.m.Vocab, sp.Logits(i), pend[i])
				pendLP = append(pendLP, tl)
			}
			s.ms.Unhold(in)
			if err != nil {
				return err
			}
		}
		if sp != nil {
			next, pend = pend[0], pend[1:]
			if len(pendLP) > 0 {
				tlp, pendLP = pendLP[0], pendLP[1:]
			}
		}
		if (!o.IgnoreEOS || con != nil && con.m != nil) && lm.m.Vocab.IsEOG(next) {
			reason = FinishEOS
			break
		}
		out = append(out, next)

		// Every token is sent, its text empty while held back (a partial rune,
		// or a possible stop string's start): a client counting ids must see
		// all of them, as GenerateToken says.
		chunk, hit, match := text.push(out)
		if err := emit(Event{Kind: EventToken, Token: &Token{ID: next, Text: chunk, Think: text.thought(), Index: n,
			Logprob: tlp}}); err != nil {
			return err
		}
		if hit {
			reason, stopMatched = FinishStop, match
			n++
			break
		}
		if ind.short(chunk) || pastPredictTime(o.PredictTime, decodeStart, chunk) {
			n++
			break
		}
		if sp != nil {
			continue
		}
		if n+1 == maxTokens {
			// The reply's last token: kept, and run only by what continues
			// the history.
			s.unfed = append(s.unfed[:0], next)
			continue
		}
		// A move between devices asked meanwhile is prepared and committed
		// here, between two tokens (Engine.MoveBlocks).
		s.serveMove(false)
		in, err := s.ms.Hold(ctx, engine.PhaseGenerate)
		if err != nil {
			return err
		}
		if con == nil && !o.Logprobs {
			pending, err = in.ForwardSample(next, &sampler)
			s.ms.Unhold(in)
			if err != nil {
				return err
			}
			continue
		}
		pending = -1
		logits, err = in.Forward(next)
		s.ms.Unhold(in)
		if err != nil {
			return err
		}
	}
	// A round's last token is decided and not yet run, as plain decode's
	// last sample is; a reply that ended before the round's end leaves rows
	// in the model that it did not keep.
	s.specRan = len(pend) > 0
	if reason == FinishMaxTokens || reason == FinishEOS || reason == FinishCancelled {
		// Flush whatever was being held back for a stop string that never came.
		if rest, think := text.flush(); rest != "" || think != "" {
			if err := emit(Event{Kind: EventToken, Token: &Token{ID: -1, Text: rest, Think: think, Index: n}}); err != nil {
				return err
			}
		}
	}
	decode := time.Since(decodeStart)
	s.generated.Add(int64(n))
	lm.finished(n, prefill, decode, from, lm.placementKey())
	if sp == nil {
		lm.observe(n, s.ms.Pos(), decode)
	}
	s.lastUsed.Store(time.Now().UnixMilli())
	s.refresh()
	// The history grew by what this generate committed. An ephemeral
	// session's release re-divides as it ends (releaseEphemeral).
	if !ephemeral {
		e.applyPageBudget(lm, nil)
	}

	rate := 0.0
	if decode > 0 && n > 0 {
		rate = float64(n) / decode.Seconds()
	}
	return emit(Event{Kind: EventFinished, Finished: &Finished{
		Reason:           reason,
		StopMatched:      stopMatched,
		PromptTokens:     prompted,
		CompletionTokens: n,
		Prefill:          prefill,
		Decode:           decode,
		TokensPerSecond:  rate,
		// Bytes per token makes the rate checkable against the read wall.
		BytesPerToken: lm.m.BytesPerToken(),
		Position:      s.ms.Pos() + len(s.unfed),
		Restored:      restored,
		Truncated:     reason == FinishMaxTokens && s.ms.Pos()+len(s.unfed) >= s.ms.Limit(),
	}})
}

// generateN is Generate for several continuations of one prompt (OpenAI's
// n). The prompt is prefilled once: every choice runs on a fresh session of
// the model sharing one request-scoped prompt store under one namespace, so
// the first choice's prefill seals the prompt's pages and its final logits
// into it and every later choice restores them (Instance.PrefillCached) and
// computes no prompt position -- the prefix cache's own path, which is how
// the engine forks a sequence. Started.Restored reports it per choice.
//
// A named session's choice 0 runs on it, as a generate with one choice
// would, and leaves its reply there; every other choice runs on a fresh
// session that first rebuilds the named one's history (Session.history),
// restored from the memory cache where the cache holds it, and reports only
// the request's prompt as its own (GenerateOptions.from).
//
// The choices run one after another, each alone on the model's gates: a
// Instance owns a pool, and n of them at once on the same cores is the worst
// configuration the engine has. Each samples with its own seed and its events
// carry its index.
func (e *Engine) generateN(ctx context.Context, o GenerateOptions, emit func(Event) error) error {
	var named *Session
	var hist []model.Span
	var lm *LoadedModel
	var err error
	if o.SessionID != "" {
		if named, err = e.Session(o.SessionID); err != nil {
			return err
		}
		lm = named.lm
		if o.Continue {
			named.mu.Lock()
			hist, err = named.history()
			named.mu.Unlock()
			if err != nil {
				return err
			}
		}
	} else if lm, err = e.Model(o.ModelID); err != nil {
		return err
	}
	fork, from, err := e.forkPrompt(named, o, hist)
	if err != nil {
		return err
	}
	// The model's memory cache when it has one: the first choice's prompt
	// then also serves later requests, and its pages count against the
	// model's budget. A request-scoped store otherwise, as before. The
	// namespace is the model's, so a choice restores what an earlier request
	// left as well as what the first choice sealed; a page the bounded cache
	// evicts between choices is computed again.
	var store engine.KVStore = engine.NewMemStore()
	ns := "n/" + lm.id + "/" + e.nextID("fork")
	if lm.ttft.kv != nil {
		store, ns = lm.ttft.kv, lm.ttft.ns
	}
	for i, seed := range o.Seeds {
		if err := ctx.Err(); err != nil {
			return err
		}
		oi := o
		oi.Seeds = nil
		s := named
		if i > 0 || named == nil {
			so := SessionOptions{ModelID: lm.id, KVStore: store, CacheKey: ns}
			if named != nil {
				so.MaxSeq, so.Speculation = named.maxSeq, named.spec
				if named.undrawn == nil {
					sm := named.sampling
					so.Sampling = &sm
				}
			}
			if s, err = e.CreateSession(so); err != nil {
				return err
			}
			oi.Prompt, oi.from, oi.Continue = fork, from, false
		}
		oi.ModelID, oi.SessionID = "", s.id
		sm, err := s.draw(o.Sampling)
		if err != nil {
			return err
		}
		sm.Seed = seed
		oi.Sampling = &sm
		err = e.Generate(ctx, oi, func(ev Event) error {
			ev.Choice = i
			if ev.Started != nil && s != named {
				st := *ev.Started
				st.Ephemeral = true
				ev.Started = &st
			}
			return emit(ev)
		})
		if s != named {
			e.CloseSession(s.id)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// forkPrompt is what a choice on a fresh session prefills: o's prompt, after
// hist -- a named session's history (Session.history) -- when there is one;
// from is the positions hist takes.
func (e *Engine) forkPrompt(named *Session, o GenerateOptions, hist []model.Span) (Prompt, int, error) {
	if len(hist) == 0 {
		return o.Prompt, 0, nil
	}
	lm := named.lm
	var ps []model.Span
	switch {
	case o.Prompt.Kind == PromptSpans:
		ps = o.Prompt.Spans
	case o.Prompt.Kind == PromptChat && o.Prompt.Chat.carriesMedia():
		var err error
		if ps, err = pictureSpans(named, o); err != nil {
			return Prompt{}, 0, err
		}
	default:
		ids, err := e.encode(lm, o.Prompt, o.ModelName)
		if err != nil {
			return Prompt{}, 0, err
		}
		ps = []model.Span{{Tokens: ids}}
	}
	all := append(slices.Clone(hist), ps...)
	from := model.SpanPositions(hist, lm.m.Cfg.NEmbd)
	var ids []int32
	for _, sp := range all {
		if sp.Rows() {
			return Prompt{Kind: PromptSpans, Spans: all, Chat: o.Prompt.Chat}, from, nil
		}
		ids = append(ids, sp.Tokens...)
	}
	return Prompt{Kind: PromptIDs, IDs: ids, Chat: o.Prompt.Chat}, from, nil
}

// history is the session's history as a prompt a fresh session rebuilds it
// from (engine.Session.HistorySpans), each picture the span it was
// prefilled from. The caller holds mu.
func (s *Session) history() ([]model.Span, error) {
	h, err := s.ms.HistorySpans(func(k model.RowsKey) (model.Span, bool) {
		sp, ok := s.rows[k]
		return sp, ok
	})
	if err != nil || len(s.unfed) == 0 {
		return h, err
	}
	return append(h, model.Span{Tokens: slices.Clone(s.unfed)}), nil
}

// resolveSession returns the named session, or creates an ephemeral one for a
// model_id request.
func (e *Engine) resolveSession(o GenerateOptions) (*Session, bool, error) {
	if o.SessionID != "" && o.ModelID != "" {
		return nil, false, fmt.Errorf("%w: give session_id or model_id, not both", ErrInvalid)
	}
	if o.SessionID != "" {
		s, err := e.Session(o.SessionID)
		return s, false, err
	}
	if o.ModelID == "" {
		return nil, false, fmt.Errorf("%w: one of session_id or model_id is required", ErrInvalid)
	}
	if s := e.takeSpare(o); s != nil {
		return s, true, nil
	}
	s, err := e.CreateSession(SessionOptions{ModelID: o.ModelID, modelName: o.ModelName})
	if err != nil {
		return nil, false, err
	}
	return s, true, nil
}

// encode turns a Prompt into token ids. A rendered chat template is a
// complete prompt and must be encoded without added specials, or the first
// turn gets a doubled BOS; model.ChatIDs owns that pairing, so chat goes
// through it rather than ChatPrompt-then-Encode.
func (e *Engine) encode(lm *LoadedModel, p Prompt, name string) ([]int32, error) {
	switch p.Kind {
	case PromptIDs:
		return p.IDs, nil
	case PromptText:
		return lm.m.Vocab.EncodeSpecial(p.Text, true), nil
	case PromptChat:
		if p.Chat == nil {
			return nil, fmt.Errorf("%w: chat prompt with no messages", ErrInvalid)
		}
		if !lm.m.ChatCapable() {
			return nil, fmt.Errorf("%w: model %q carries no chat template, so a chat request "+
				"would run as a RAW COMPLETION -- which produces fluent output and no signal at all; "+
				"send a text prompt instead", ErrInvalid, lm.called(name))
		}
		ids, err := lm.m.ChatIDs(p.Chat.messages(), p.Chat.options())
		return ids, chatErr(p.Chat.named(err))
	case PromptNone, PromptSpans:
		return nil, nil
	}
	return nil, fmt.Errorf("%w: unknown prompt kind %d", ErrInvalid, p.Kind)
}

// carriesMedia says the chat holds a picture or a video.
func (ch *ChatInput) carriesMedia() bool { return ch != nil && len(ch.Images)+len(ch.Videos) > 0 }

// carriesSystem says the chat holds a system prompt, apart or as a message.
func (ch *ChatInput) carriesSystem() bool {
	return ch != nil && (ch.HasSystem || slices.ContainsFunc(ch.Messages, func(x model.ChatMessage) bool {
		return x.Role == "system"
	}))
}

// options is what the chat renders with beside its messages.
func (ch *ChatInput) options() model.ChatOptions {
	return model.ChatOptions{Tools: ch.Tools, Choice: ch.ToolChoice, Vars: ch.Vars,
		AddGenerationPrompt: ch.AddGenerationPrompt}
}

// messages is the chat as the template takes it: a system prompt sent apart
// from the messages (Anthropic's top-level system, the native ChatPrompt's)
// goes first.
func (ch *ChatInput) messages() []model.ChatMessage {
	if !ch.HasSystem {
		return ch.Messages
	}
	return append([]model.ChatMessage{{Role: "system", Content: ch.System}}, ch.Messages...)
}

// named is the error of a render of messages() with the refusal of a system
// prompt sent apart named as the caller sent it: with one, the first system
// message the template was handed is that prompt.
func (ch *ChatInput) named(err error) error {
	var sr *model.SystemRoleError
	if ch.HasSystem && errors.As(err, &sr) {
		return &systemPromptError{sr}
	}
	return err
}

// pictureSpans lays a chat with pictures and videos out as spans: the
// template's text, and each picture where its message's image part stands
// and each video where its video part does, which the prefill encodes
// through the model's tower (model.Model.PictureSpan, VideoParts).
func pictureSpans(s *Session, o GenerateOptions) ([]model.Span, error) {
	ch, m := o.Prompt.Chat, s.lm.m
	if !m.SeesPictures() {
		return nil, fmt.Errorf("%w: model %q does not accept images: it carries no vision tower", ErrInvalid,
			s.lm.called(o.ModelName))
	}
	if !m.ChatCapable() {
		return nil, fmt.Errorf("%w: model %q carries no chat template, so its pictures have no place in "+
			"the prompt", ErrInvalid, s.lm.called(o.ModelName))
	}
	pics := make([]model.Span, len(ch.Images))
	for i, img := range ch.Images {
		sp, err := m.PictureSpan(img)
		if err != nil {
			return nil, fmt.Errorf("%w: picture %d: %v", ErrInvalid, i, err)
		}
		pics[i] = sp
	}
	videos := make([]model.VideoParts, len(ch.Videos))
	for i, v := range ch.Videos {
		vp, err := m.VideoParts(v.Frames, v.FPS)
		if err != nil {
			return nil, fmt.Errorf("%w: video %d: %v", ErrInvalid, i, err)
		}
		videos[i] = vp
	}
	sp, err := m.ChatSpans(ch.messages(), pics, videos, ch.options())
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalid, ch.named(err))
	}
	return sp, nil
}

// textPictureSpans is a text prompt's pictures laid out where its text holds
// the marker (Prompt.Images): the model's leading specials, then the text and
// the pictures as Model.PromptSpans lays them out.
func textPictureSpans(s *Session, o GenerateOptions) ([]model.Span, error) {
	m := s.lm.m
	if !m.SeesPictures() {
		return nil, fmt.Errorf("%w: model %q does not accept images: it carries no vision tower", ErrInvalid,
			s.lm.called(o.ModelName))
	}
	pics := make([]model.Span, len(o.Prompt.Images))
	for i, img := range o.Prompt.Images {
		sp, err := m.PictureSpan(img)
		if err != nil {
			return nil, fmt.Errorf("%w: picture %d: %v", ErrInvalid, i, err)
		}
		pics[i] = sp
	}
	sp, err := m.PromptSpans(o.Prompt.Text, o.Prompt.Marker, pics)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	if lead := m.Vocab.EncodeSpecial("", true); len(lead) > 0 {
		sp = append([]model.Span{{Tokens: lead}}, sp...)
	}
	return sp, nil
}

// ---------------------------------------------------------------- streaming text

// streamText turns a growing token id list into incremental text, and applies
// stop strings.
//
// Each new id is decoded once, through tok.ChatStream, whose pieces
// concatenate to DecodeChat of the whole list at every prefix -- so the text
// is what re-decoding the whole list would give, at a cost per token that does
// not grow with the completion. DecodeChat, not Decode, so a harmony vocabulary
// does not leave role and channel headers glued to the text.
//
// The tail is held back so the start of a stop string never reaches the
// client before the match completes; the window is one byte short of the
// longest stop string.
type streamText struct {
	next    func(id int32) string
	stops   []string
	hold    int
	n       int // ids decoded so far
	decoded []byte
	emitted int
	// reason, when set, is what next reads: the answer is decoded and the
	// reasoning waits for thought.
	reason *model.ReasoningStream
}

// replyText is a generate's text stream: the answer alone when the request
// asks for its reasoning apart and the prompt leaves the reply a block to
// reason in, the whole reply otherwise.
func (lm *LoadedModel) replyText(o GenerateOptions, tail []int32) *streamText {
	if r := lm.reasoning(o, tail); r != nil {
		t := newStreamText(r.Next, o.Stop)
		t.reason = r
		return t
	}
	return newStreamText(lm.m.Vocab.NewChatStream().Next, o.Stop)
}

// thought is the reasoning the ids pushed so far resolved since it was last
// asked.
func (t *streamText) thought() string {
	if t.reason == nil {
		return ""
	}
	return t.reason.Thought()
}

// newStreamText streams through next, one id's text at a time: a
// tok.ChatStream's Next for a model's vocabulary.
func newStreamText(next func(id int32) string, stops []string) *streamText {
	hold := 0
	for _, s := range stops {
		if len(s) > hold {
			hold = len(s)
		}
	}
	if hold > 0 {
		hold--
	}
	return &streamText{next: next, stops: stops, hold: hold}
}

// push takes the full id list so far and returns the text safe to emit now,
// whether a stop string matched, and which one. Only the ids past the last
// push are decoded.
func (t *streamText) push(ids []int32) (chunk string, stopped bool, match string) {
	before := len(t.decoded)
	for _, id := range ids[t.n:] {
		t.decoded = append(t.decoded, t.next(id)...)
	}
	t.n = len(ids)

	// A stop string is matched against the whole completion, because a stop
	// may straddle any number of tokens. The text before this push held no
	// match, so a new one ends in the new bytes and starts no earlier than
	// len(s)-1 before them: only that window is searched.
	for _, s := range t.stops {
		if s == "" {
			continue
		}
		from := max(0, before-len(s)+1)
		if i := bytes.Index(t.decoded[from:], []byte(s)); i >= 0 {
			i += from
			// Emit up to the stop and no further. The stop string itself is
			// never part of the completion.
			if i > t.emitted {
				chunk = string(t.decoded[t.emitted:i])
			}
			t.emitted = len(t.decoded)
			return truncPartialRune(chunk), true, s
		}
	}

	safe := len(t.decoded) - t.hold
	if safe <= t.emitted {
		return "", false, ""
	}
	chunk = truncPartialRune(string(t.decoded[t.emitted:safe]))
	t.emitted += len(chunk)
	return chunk, false, ""
}

// flush releases the held-back tail once no stop string can still match it,
// and the reasoning still owed.
func (t *streamText) flush() (string, string) {
	var think string
	if t.reason != nil {
		for _, p := range t.reason.Finish() {
			t.decoded = append(t.decoded, p.Chat...)
		}
		think = t.reason.Thought()
	}
	if len(t.decoded) <= t.emitted {
		return "", think
	}
	chunk := string(t.decoded[t.emitted:])
	t.emitted = len(t.decoded)
	return chunk, think
}

// truncPartialRune drops a trailing incomplete UTF-8 sequence so a multi-byte
// rune is never split across two writes.
func truncPartialRune(s string) string {
	return s[:tok.Complete(s)]
}

// ---------------------------------------------------------------- scanning

// ModelFileInfo is one entry ListModels reports from disk.
type ModelFileInfo struct {
	Path           string
	Name           string
	Size           uint64
	IsContainer    bool
	ConvertCommand string
	// Aliases and Disabled are the file's entry in the folder's state file
	// (library.go); ModelID is the id it is loaded under, when it is.
	Aliases  []string
	Disabled bool
	ModelID  string
}

// ScanModels lists containers and GGUFs in a directory. A GGUF is listed WITH
// the command that would convert it, because the engine reads one weight
// format and a caller who cannot see the other file has no way to learn why
// their model is missing.
func (e *Engine) ScanModels(dir string) ([]ModelFileInfo, string, error) {
	if dir == "" {
		dir = e.ModelDir()
	}
	dir = absDir(dir)
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil, dir, err
	}
	var out []ModelFileInfo
	for _, ent := range ents {
		if ent.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(ent.Name()))
		if ext != model.Ext && ext != ".gguf" {
			continue
		}
		fi, err := ent.Info()
		if err != nil {
			continue
		}
		p := filepath.Join(dir, ent.Name())
		m := ModelFileInfo{
			Path:        p,
			Name:        strings.TrimSuffix(ent.Name(), filepath.Ext(ent.Name())),
			Size:        uint64(fi.Size()),
			IsContainer: ext == model.Ext,
		}
		if !m.IsContainer {
			m.ConvertCommand = fmt.Sprintf("jitllm convert %s %s",
				p, strings.TrimSuffix(p, filepath.Ext(p))+model.Ext)
		}
		out = append(out, m)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	e.applyState(dir, out)
	return out, dir, nil
}

// ---------------------------------------------------------------- accessors
//
// The engine's own fields stay unexported so a caller cannot reach past the
// gates into a engine.Instance. These are the read-only handles the command and
// the handlers need.

// ID is the stable id this model was loaded under.
func (lm *LoadedModel) ID() string { return lm.id }

// called is how an error names lm: as the request addressed it (name, its id
// or its file name), or by its id when the request named none.
func (lm *LoadedModel) called(name string) string {
	if name != "" {
		return name
	}
	return lm.id
}

// Name is the container's file name without its extension. The container
// carries no model name, so this is not an identity.
func (lm *LoadedModel) Name() string { return lm.name }

// Path is the container this model was opened from.
func (lm *LoadedModel) Path() string { return lm.path }

// DeviceIDs is the tier this model's blocks are offered to. Empty means the
// model is CPU-only and has no tier at all.
func (lm *LoadedModel) DeviceIDs() []string {
	return append([]string(nil), lm.devIDs()...)
}

// ID is the stable id this session was created under.
func (s *Session) ID() string { return s.id }

// ModelID is the model this session holds a sequence of.
func (s *Session) ModelID() string { return s.modelID }

// Model is the loaded model's engine handle, for an in-process front end that
// renders prompts and reads the model's configuration and counters.
func (lm *LoadedModel) Model() *model.Model { return lm.m }

// GPU is the model's device tier, nil for a CPU-only model.
func (lm *LoadedModel) GPU() *gpu.GPU { return lm.gpuTier() }

// Inspect runs f with the session's instance, reading the session's
// history, under the session's lock, so it never overlaps a generate: what a
// front end reads between turns (placement, the prompt cache's counters).
func (s *Session) Inspect(f func(st *engine.Instance)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.in().As(s.ms, f)
}

// SetDeviceBlocks moves the seam of the instance the session runs on: it asks
// the devices to hold n of its blocks and returns how many they took, every
// session leasing it moving with it. Growing is best effort, and a shrink
// whose history cannot move leaves the seam where it was.
func (e *Engine) SetDeviceBlocks(s *Session, n int) int {
	s.mu.Lock()
	var got int
	if err := s.lm.placeAll(s.in(), func(in *engine.Instance, mirror bool) {
		if n := in.SetGPULayers(n); !mirror {
			got = n
		}
	}); err != nil {
		got = s.in().GPULayers()
	}
	s.refresh()
	s.mu.Unlock()
	e.applyPageBudget(s.lm, nil)
	return got
}

// onDevices reports that every block of first..last is on a device, as the
// last snapshot has it: asked without the session's lock, so a generate in
// flight does not hold the answer back.
func (s *Session) onDevices(first, last int) bool {
	on := make([]bool, last+1)
	for _, r := range s.placement().runs {
		for li := r[0]; li < r[1] && li <= last; li++ {
			on[li] = true
		}
	}
	for li := first; li <= last; li++ {
		if !on[li] {
			return false
		}
	}
	return true
}

// moveReq is a move between devices handed to whoever holds the session
// next: its generate, between two tokens, or MoveBlocks itself when idle.
type moveReq struct {
	first, last int
	to          string
	pm          *engine.PendingMove
	done        chan moveRes
}

type moveRes struct {
	mv  engine.BlockMove
	err error
}

// serveMove advances the session's pending move; the caller holds s.mu, at a
// token boundary. The first call prepares it (engine.Instance.PrepareMove: the
// target takes the blocks while the sequence keeps generating), and a later
// one commits it once the target is ready -- or at once when final, which is
// a session no generate is holding.
func (s *Session) serveMove(final bool) {
	s.moveMu.Lock()
	r := s.move
	s.moveMu.Unlock()
	if r == nil {
		return
	}
	if r.pm == nil {
		var pm *engine.PendingMove
		var err error
		if berr := s.in().Bind(s.ms, func(in *engine.Instance) { pm, err = in.PrepareMove(r.first, r.last+1, r.to) }); berr != nil {
			err = berr
		}
		if err != nil {
			s.finishMove(r, moveRes{err: err})
			return
		}
		s.moveMu.Lock()
		r.pm = pm
		s.moveMu.Unlock()
	}
	if !final && !r.pm.Ready() {
		return
	}
	var mv engine.BlockMove
	var err error
	in := s.in()
	if berr := in.Bind(s.ms, func(*engine.Instance) { mv, err = r.pm.Commit() }); berr != nil {
		err = berr
	}
	if err == nil {
		// The model's other instances take the same move, so every
		// instance a session may lease holds one placement.
		for _, x := range s.lm.instances() {
			if x != in {
				x.Place(func(x *engine.Instance) { x.MoveBlocks(r.first, r.last+1, r.to) })
			}
		}
	}
	s.refresh()
	s.finishMove(r, moveRes{mv, err})
}

// finishMove hands the result back and clears the slot.
func (s *Session) finishMove(r *moveReq, res moveRes) {
	s.moveMu.Lock()
	if s.move == r {
		s.move = nil
	}
	s.moveMu.Unlock()
	r.done <- res
}

// attachDevice makes the device named part of the model's tier. A model that
// has a tier takes the device with gpu.GPU.AddDevices, so its weights are not
// held twice; one loaded CPU-only gets a tier opened for it (openTier, as
// LoadModel does). Either way the tier's device list is read without a lock
// by every placement and step, so every session of the model is held off it
// (each session's lock) for the change, and a session is not created across
// it (attachMu). Sessions of a CPU-only model bind to the new tier when they
// ask to move (bindSession).
func (e *Engine) attachDevice(lm *LoadedModel, to string) error {
	lm.attachMu.Lock()
	defer lm.attachMu.Unlock()
	if lm.holds(to) {
		return nil
	}
	if err := e.attachTier(lm, []string{to}); err != nil {
		return err
	}
	if !lm.holds(to) {
		return fmt.Errorf("%w: %q is not a device of this server (the tier holds %v)", ErrPlacement, to, lm.devIDs())
	}
	return nil
}

// reopenTier opens the tier a load could not (LoadedModel.noRoom): the
// devices its load named, auto among them, whose card had no room for a
// context then. The open holds nothing of the model's, so a card still full
// costs its sessions nothing; one that opens holds them off only while the
// tier is set in place (seatTier). It reports whether the model has a tier
// now; the blocks follow as a promotion's.
func (e *Engine) reopenTier(lm *LoadedModel) (bool, error) {
	g, err := e.reopenOpen(lm)
	if err != nil || g == nil {
		return false, err
	}
	return e.seatTier(lm, g, nil)
}

// reopenOpen is reopenTier's open, which takes none of the engine's or the
// model's locks.
func (e *Engine) reopenOpen(lm *LoadedModel) (*gpu.GPU, error) {
	lm.mu.Lock()
	hostBudget := lm.budget
	lm.mu.Unlock()
	g, _, err := e.openTier(lm.open.DeviceIDs, lm.open.Sessions, lm.open.tierConfig, hostBudget)
	return g, err
}

// loaded reports whether lm is still one of the engine's models.
func (e *Engine) loaded(lm *LoadedModel) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.models[lm.id] == lm
}

// seatTier sets tier g, which reopenOpen opened, in place as lm's, and places
// the model's instances on it with no block there. With old the tier it
// replaces (swap), every block and its history comes home from old first
// (engine.Instance.SetDeviceLayers) and old is closed once none is left on
// it. A model whose tier is not old by then, or that is no longer loaded,
// keeps what it has and g is closed. It reports whether g is the model's
// tier now.
func (e *Engine) seatTier(lm *LoadedModel, g, old *gpu.GPU) (bool, error) {
	if !e.loaded(lm) {
		g.Close()
		return false, nil
	}
	lm.attachMu.Lock()
	if lm.gpuTier() != old {
		lm.attachMu.Unlock()
		g.Close()
		return false, nil
	}
	held := e.sessionsOf(lm)
	for _, s := range held {
		s.mu.Lock()
	}
	e.setTier(lm, g)
	for _, s := range held {
		s.mu.Unlock()
	}
	lm.attachMu.Unlock()
	dev := lm.device()
	if dev == nil {
		return false, nil
	}
	if err := lm.attachInst(dev, old == nil); err != nil {
		return true, err
	}
	for _, s := range e.sessionsOf(lm) {
		if err := e.bindSession(s); err != nil {
			return true, err
		}
	}
	if old != nil {
		old.Close()
	}
	return true, nil
}

// sessionsOf is lm's sessions, by id.
func (e *Engine) sessionsOf(lm *LoadedModel) []*Session {
	e.mu.RLock()
	out := make([]*Session, 0, len(lm.sessions))
	for _, s := range lm.sessions {
		out = append(out, s)
	}
	e.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].id < out[j].id })
	return out
}

// attachTier makes the devices ids name part of the model's tier, opening one
// for a model that has none (openTier, as LoadModel does). The caller holds
// lm.attachMu.
func (e *Engine) attachTier(lm *LoadedModel, ids []string) error {
	lm.mu.Lock()
	hostBudget := lm.budget
	lm.mu.Unlock()

	held := e.sessionsOf(lm)
	for _, s := range held {
		s.mu.Lock()
	}
	defer func() {
		for _, s := range held {
			s.mu.Unlock()
		}
	}()

	if g := lm.gpuTier(); g != nil {
		if _, err := g.AddDevices(strings.Join(ids, ","), e.tierOptions(lm.open.Sessions, lm.open.tierConfig, hostBudget)...); err != nil {
			return &DeviceError{err}
		}
		ids := tierNames(g)
		keys := e.deviceGateKeys(g)
		lm.devMu.Lock()
		lm.deviceIDs, lm.hwIDs, lm.gateKeys = ids, ids, keys
		lm.devMu.Unlock()
	} else {
		g, why, err := e.openTier(ids, lm.open.Sessions, lm.open.tierConfig, hostBudget)
		if err != nil {
			return err
		}
		if g == nil {
			return fmt.Errorf("%w: %q names no device this server can open (%v)", ErrPlacement, strings.Join(ids, ","), why)
		}
		e.setTier(lm, g)
	}
	return nil
}

// setTier makes g the tier of lm, which had none. The caller holds
// lm.attachMu and every session of lm.
func (e *Engine) setTier(lm *LoadedModel, g *gpu.GPU) {
	ids := tierNames(g)
	keys := e.deviceGateKeys(g)
	lm.devMu.Lock()
	lm.dev, lm.gpu, lm.closeDev = g, g, g.Close
	lm.deviceIDs, lm.hwIDs, lm.gateKeys = ids, ids, keys
	lm.noDevice, lm.noRoom = "", false
	lm.devMu.Unlock()
}

// tierNames is the devices a tier holds, by their own ids.
func tierNames(g *gpu.GPU) []string {
	hw := g.Hardware()
	out := make([]string, 0, len(hw))
	for _, h := range hw {
		out = append(out, h.Ref)
	}
	return out
}

// tierBox holds a tier behind an atomic pointer.
type tierBox struct{ d nn.LayerDevice }

// bindSession attaches the session's instance to the model's current tier when it
// is on another (or on none), keeping as many blocks on a device as it had.
// engine.Instance.SetDeviceLayers moves the history to the CPU before it changes tier,
// so the answer does not change; the blocks go back up after.
func (e *Engine) bindSession(s *Session) error {
	dev := s.lm.device()
	if b := s.tier.Load(); dev == nil || (b != nil && b.d == dev) {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return e.bindSessionLocked(s)
}

// bindSessionLocked is bindSession for a caller holding s.mu.
func (e *Engine) bindSessionLocked(s *Session) error {
	dev := s.lm.device()
	if dev == nil {
		return nil
	}
	if err := s.lm.attachInst(dev, true); err != nil {
		return err
	}
	s.tier.Store(&tierBox{dev})
	s.refresh()
	return nil
}

// attachInst places lm's instances on dev, the tier's device, as many blocks
// as each held on its last device where held says so, else none. The device
// is the instance's: the first session (or PlaceModel) to see it places the
// instance there, and every other finds it placed.
func (lm *LoadedModel) attachInst(dev nn.LayerDevice, held bool) error {
	var err error
	ierr := lm.inst.Place(func(in *engine.Instance) {
		if lm.instDev == dev {
			return
		}
		if err = placeOn(in, dev, held); err != nil {
			return
		}
		for _, x := range lm.instances()[1:] {
			if perr := x.Place(func(x *engine.Instance) { err = placeOn(x, dev, held) }); perr != nil && err == nil {
				err = perr
			}
			if err != nil {
				return
			}
		}
		lm.instDev = dev
	})
	if err == nil {
		err = ierr
	}
	if err != nil {
		return fmt.Errorf("%w: %v", ErrPlacement, err)
	}
	return nil
}

// placeOn places in's blocks on dev, as many as it held on its last device
// where held says so, else none.
func placeOn(in *engine.Instance, dev nn.LayerDevice, held bool) error {
	prev := in.GPULayers()
	if err := in.SetDeviceLayers(dev, 0); err != nil {
		return err
	}
	if held && prev > 0 {
		in.SetGPULayers(prev)
	}
	return nil
}

// MoveBlocks moves blocks first..last of a session from the devices they are
// on to the device named to, history and all. The device must be one of the
// session's tier: the tier owns the devices and is opened at load.
//
// A session generating keeps generating: its generate prepares the move
// between two tokens (engine.Instance.PrepareMove), keeps decoding on the source
// while the target takes the blocks, and commits at the first token boundary
// the target is ready, so the reply waits for the history's copy alone. An
// idle session is moved here. A move asked while another is pending is
// refused.
func (e *Engine) MoveBlocks(ctx context.Context, s *Session, first, last int, to string) (engine.BlockMove, error) {
	if s.lm.device() == nil {
		return engine.BlockMove{}, fmt.Errorf("%w: session %q was loaded CPU-only; there is no "+
			"device to move blocks to", ErrPlacement, s.id)
	}
	if !s.lm.holds(to) {
		return engine.BlockMove{}, fmt.Errorf("%w: session %q is on %v and %q is not one of them",
			ErrPlacement, s.id, s.lm.devIDs(), to)
	}
	r := &moveReq{first: first, last: last, to: to, done: make(chan moveRes, 1)}
	s.moveMu.Lock()
	if s.move != nil {
		s.moveMu.Unlock()
		return engine.BlockMove{}, fmt.Errorf("%w: session %q has a move of blocks %d..%d to %s pending",
			ErrPlacement, s.id, s.move.first, s.move.last, s.move.to)
	}
	s.move = r
	s.moveMu.Unlock()
	tick := time.NewTicker(2 * time.Millisecond)
	defer tick.Stop()
	for {
		// Idle -- no generate holds the session -- the move is made here.
		if s.mu.TryLock() {
			s.serveMove(true)
			s.mu.Unlock()
		}
		select {
		case res := <-r.done:
			e.applyPageBudget(s.lm, nil)
			if res.err != nil {
				res.err = fmt.Errorf("%w: %v", ErrPlacement, res.err)
			}
			return res.mv, res.err
		case <-ctx.Done():
			// Withdrawn only while nothing was prepared; past that the move
			// finishes and the instance is left consistent either way.
			s.moveMu.Lock()
			if s.move == r && r.pm == nil {
				s.move = nil
				s.moveMu.Unlock()
				return engine.BlockMove{}, ctx.Err()
			}
			s.moveMu.Unlock()
		case <-tick.C:
		}
	}
}

// hostWeightShare is what the HOST may spend on paged weights, given a total
// budget: the dense region never pages, and skipping that subtraction
// double-spends -- a budget one page short costs a read every token. What a
// tier on the host's own memory holds (gpu.GPU.HostReserved) is not taken
// here: the instance takes it off its page quota (Instance.SetPageBudget),
// and again whenever a block moves, so taking it here too would count it
// twice.
func (lm *LoadedModel) hostWeightShare(total uint64) uint64 {
	avail := total
	if d := lm.m.DenseBytes(); d < avail {
		avail -= d
	} else {
		return 0
	}
	return avail
}

// pagerBudget is a share as the pager must be handed it. The pager reads ZERO
// as "unlimited", so a share that came to nothing -- a total smaller than what
// the dense region and the KV already claim -- becomes
// one byte: one page at a time, faulted in and out, which is what so small a
// budget means. Handed over as zero it would make the smallest budget a
// caller can ask for into the largest.
func pagerBudget(share uint64) uint64 { return max(share, 1) }

// applyPageBudget re-sizes the pager now that this model's placement and its
// sessions' KV caches are known: the host needs pages only for the blocks the
// devices did not take, and KV is committed memory the weight budget must not
// also claim. KV is summed over every session of the model.
//
// It is an Engine method because lm.sessions is written under e.mu, not
// lm.mu.
func (e *Engine) applyPageBudget(lm *LoadedModel, newest *engine.Instance) {
	// The newest session is not in the map yet, so it is counted separately;
	// a rebudget has none. A history is what it has committed (KVBytes), not
	// its context: pages are committed as it grows, and charging the whole
	// context up front left a long-context model's pager one byte. The share
	// is re-divided as histories grow (after every generate) and when one is
	// given back (CloseSession). The sessions are read under e.mu before
	// lm.mu is taken: a rebudget takes each model's lm.mu under e.mu.
	var kv uint64
	minDev := lm.m.Cfg.NLayer
	if newest != nil {
		kv = newest.KVBytes()
		minDev = newest.GPULayers()
	}
	e.mu.RLock()
	for _, s := range lm.sessions {
		kv += s.snapKV.Load()
		if d := int(s.snapDevBlocks.Load()); d < minDev {
			minDev = d
		}
	}
	if newest == nil && len(lm.sessions) == 0 {
		minDev = 0 // no session has placed anything yet
	}
	e.mu.RUnlock()
	lm.mu.Lock()
	defer lm.mu.Unlock()
	if lm.m.PageSize() == 0 || lm.budget == 0 {
		return // not a container, or no budget to divide
	}
	avail := lm.hostWeightShare(lm.budget)
	// The instance's routed step scratch: one step's rows across sessions, held
	// between steps for the next.
	kv += lm.stepScratchBytes()

	// The pooled sessions' history (above) and the memory cache are committed
	// host memory too. The store's bound is a share of the model's budget,
	// set here so it follows every re-division.
	// The two stores are one memory cache, held to one bound: the pages held
	// once are trimmed to what the copying cache leaves of it, and the
	// copying cache bounded by what they then hold. The copying cache evicts
	// as it takes a page, but the pages held once grow until this trim, and
	// a bound read off what they held before it is a bound on more than
	// they keep: it is read again after each trim until it holds.
	if st, sh := lm.ttft.store, lm.ttft.shared; st != nil && sh != nil {
		now := e.availNow()
		lim := e.storeLimit(avail, st.Bytes()+sh.Bytes(), now)
		for {
			sh.Trim(lim - min(lim, st.Bytes()))
			next := e.storeLimit(avail, st.Bytes()+sh.Bytes(), now)
			if next >= lim {
				break
			}
			lim = next
		}
		lm.ttft.limit.Store(lim)
		st.SetLimit(max(lim-min(lim, sh.Bytes()), 1))
		kv += st.Bytes() + sh.Bytes()
	}
	if kv < avail {
		avail -= kv
	} else {
		avail = 0
	}
	// The host block count follows the session with the fewest device
	// blocks: any block some session runs on the host needs a page.
	if lm.m.Cfg.NLayer-minDev <= 0 {
		return // every block is on a device for every session; nothing faults here
	}
	if lm.inst != nil {
		lm.placeAll(lm.inst, func(in *engine.Instance, _ bool) { in.SetPageBudget(pagerBudget(avail)) })
	}
}

// instanceMaxSeq is the positions the model's instances hold: the default
// capacity, and for an embedding model at most what one input embeds
// (engine.EmbedMaxTokens), since its sessions hold one input each. The
// card's attention over rows of several sessions runs a partition for
// every chunk of that capacity, so a capacity no input reaches is time.
func (e *Engine) instanceMaxSeq(lm *LoadedModel) int {
	n := e.defaultMaxSeq(lm)
	if lm.m.IsEmbedding() {
		n = min(n, engine.EmbedMaxTokens(lm.m))
	}
	if len(lm.m.Cfg.Labels) != 0 {
		n = min(n, engine.TagMaxTokens(lm.m))
	}
	return n
}

// defaultMaxSeq is the KV capacity a session of lm gets when it asks for none.
func (e *Engine) defaultMaxSeq(lm *LoadedModel) int {
	if e.cfg.DefaultMaxSeq > 0 {
		return e.cfg.DefaultMaxSeq
	}
	return lm.m.Cfg.NCtx
}

// namedDevicesOpen refuses a placement that names a device the load did not
// open: it would otherwise load and fail at the first session, far from the
// setting that caused it.
func namedDevicesOpen(pl engine.Placement, g *gpu.GPU) error {
	names := []string{nn.CPU}
	if g != nil {
		for _, h := range g.Hardware() {
			names = append(names, nn.DeviceName(h.Name))
		}
	}
	open := map[string]bool{}
	for _, n := range names {
		open[n] = true
	}
	named := make([]engine.Place, 0, len(pl.Blocks)+2)
	for _, b := range pl.Blocks {
		named = append(named, b)
	}
	for _, x := range []*engine.Place{pl.Rest, pl.Head} {
		if x != nil {
			named = append(named, *x)
		}
	}
	for _, x := range named {
		if !open[x.On] {
			return fmt.Errorf("placement names %q, which this load did not open (it opened %s; "+
				"name each in the device list, e.g. cuda:0,vulkan:0)", x.On, strings.Join(names, ", "))
		}
	}
	return nil
}
