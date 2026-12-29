// Command jitllmd is the engine's daemon, and its client.
//
// It serves one Engine over three surfaces at once: a ConnectRPC control
// plane, an OpenAI-compatible HTTP API and an Anthropic-compatible one. All
// three are projections of the same server.Engine; there is no second
// inference path behind any of them.
//
//	jitllmd serve -models /path/to/models
//	jitllmd serve -load Llama-3.2-1B-Instruct-Q4_K_M.jlm -devices cuda:0
//
// The other verbs are a client of that same control plane, through the same
// generated stubs:
//
//	jitllmd run -addr box:4242 -n 64 "the capital of France is"
//	jitllmd devices           jitllmd models          jitllmd stats -watch
//	jitllmd sessions -new -model m-1 -devices cuda:0
//	jitllmd place -session s-1 -gpu-layers 22
//
// The client lives here, not in cmd/jitllm, so the root module keeps a single
// dependency. Verbs rather than bare flags, matching cmd/jitllm.
package main

import (
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/cmd/goheap"
	"github.com/jitllm/jitllm/internal/localserver"
	"github.com/jitllm/jitllm/sched"
	"github.com/jitllm/jitllm/server"
)

// verb is one client subcommand. `serve` is not one: it owns the process for
// its whole life and exits through the signal handler rather than by returning.
type verb struct {
	name string
	run  func(context.Context, cli, []string) error
	one  string
}

func verbs() []verb {
	return []verb{
		{"run", cmdRun, "stream a generation from a running daemon"},
		{"models", cmdModels, "list, describe, load and unload models"},
		{"devices", cmdDevices, "enumerate the hardware and the memory that is actually spendable"},
		{"sessions", cmdSessions, "create, list, describe, reset and close sessions"},
		{"place", cmdPlace, "read and move the CPU/device block seam, and the pager budget"},
		{"stats", cmdStats, "engine counters, once or streamed"},
		{"service", cmdService, "install, uninstall, start, stop or check jitllmd as this person's background service"},
	}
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
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "serve":
		serve(os.Args[2:])
		return
	case "-h", "--help", "help":
		usage()
		return
	}
	for _, v := range verbs() {
		if v.name != os.Args[1] {
			continue
		}
		// ^C cancelling the context is the only bound on a generate (see
		// dial); the server reads the closed stream as a cancellation.
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		exit(v.run(ctx, stdio(), os.Args[2:]))
		return
	}
	fmt.Fprintf(os.Stderr, "jitllmd: unknown command %q\n\n", os.Args[1])
	usage()
	os.Exit(2)
}

// exit turns a verb's error into a status: 2 for a usage error, 1 for a
// failed operation. A flag error has already been printed by the FlagSet.
func exit(err error) {
	if err == nil {
		return
	}
	if errors.Is(err, errHandled) {
		os.Exit(2)
	}
	fmt.Fprintf(os.Stderr, "jitllmd: %v\n", err)
	var ue usageErr
	if errors.As(err, &ue) {
		os.Exit(2)
	}
	os.Exit(1)
}

func usage() {
	fmt.Fprint(os.Stderr, `jitllmd serves the jitllm engine over the network, and talks to one.

serving:
  jitllmd serve [flags]     run the daemon

client (add -addr host:port; the default is `+defaultAddr+`):
`)
	for _, v := range verbs() {
		fmt.Fprintf(os.Stderr, "  jitllmd %-9s %s\n", v.name, v.one)
	}
	fmt.Fprint(os.Stderr, `
  jitllmd <verb> -h         the flags for a verb

Three surfaces are served on one address: the ConnectRPC control plane
(models, devices, placement, sessions, inference, telemetry), an
OpenAI-compatible API at /v1/chat/completions, and an Anthropic-compatible
one at /v1/messages. The client verbs above use the first of the three.
`)
}

// defaultModels is -models' default: the models folder `jitllm convert`
// writes into and every front end reads (JITLLM_MODELS, or this system's
// data folder; see localserver.ModelsDir).
func defaultModels() string {
	return localserver.ModelsDir(strings.TrimSpace(os.Getenv("JITLLM_MODELS")), os.Getenv("XDG_DATA_HOME"))
}

func serve(args []string) {
	fs := flag.NewFlagSet("jitllmd serve", flag.ExitOnError)
	addr := fs.String("addr", defaultAddr,
		"listen address; loopback by default, so nothing off this machine reaches it. "+
			"An address with no host (:4242) or a non-loopback one opens it to the network: give -api-key then")
	apiKey := fs.String("api-key", "",
		"require this key on every route but /healthz, as Authorization: Bearer KEY (x-api-key on /v1/messages too); "+
			"default: $JITLLM_API_KEY, else no key")
	allowOrigin := fs.String("allow-origin", "",
		"comma-separated browser origins (https://app.example.com) that may call the server cross-origin; "+
			"loopback pages and clients that send no Origin are unaffected, any other origin is refused")
	webui := fs.Bool("webui", false, "serve the built-in web UI at /ui/ (off by default)")
	tlsCert := fs.String("tls-cert", "", "serve TLS with this PEM certificate (chain); needs -tls-key")
	tlsKey := fs.String("tls-key", "", "the PEM private key of -tls-cert")
	tlsSelf := fs.Bool("tls-self-signed", false,
		"serve TLS with a certificate made at start for -addr's host, printing its SHA-256 fingerprint for clients to pin")
	models := fs.String("models", defaultModels(),
		"directory scanned by ListModels and used to resolve a bare model name (JITLLM_MODELS sets the default)")
	stores := filepath.SplitList(os.Getenv("JITLLM_STORES"))
	fs.Func("store", "a model store directory (manifests/ and blobs/ beside each other): a request naming "+
		"model:tag that -models does not hold and the store does is imported into -models, converted once, "+
		"and loaded; repeat it for several, searched in order (default: $JITLLM_STORES, a path list)", func(d string) error {
		stores = append(stores, d)
		return nil
	})
	load := fs.String("load", "",
		"a .jlm container to load at startup, absolute or relative to -models")
	modelID := fs.String("id", "", "model id for -load (default: derived)")
	onDemand := fs.Bool("on-demand", true,
		"load a model of -models a request names (by file name or alias) that is not loaded, unless it is disabled; "+
			"it takes -devices (default auto), -gpu-layers and -sessions")
	devices := fs.String("devices", "",
		"devices for -load: auto (the default: every device, as many blocks as fit)|all|cpu (the host alone)|gpu[:N]|(cuda|vulkan|metal)[:DEVICE][=BYTES], comma-separated; "+
			"a bare gpu, cuda or vulkan is every such device, a :DEVICE selector pins one")
	maxmem := fs.String("maxmem", "",
		"page budget for -load, e.g. 8G or 50% of the host's total (default: the engine's own budget)")
	keepFree := fs.String("keep-free", "",
		"memory every load leaves free, kept while models run: one figure for every device and the host (2G, or 10% "+
			"of each one's total), or per device (cuda:0=2G,cpu=5%); -devices cuda:0=12G/2G (or =80%/10%) gives one "+
			"card a maximum and a floor")
	hostCache := fs.String("host-page-cache", "auto",
		"host memory kept for pages no loaded model's instance holds, shared by every model, so a card or a later "+
			"instance takes them back without a read: auto (the room the host's budget leaves), off, bytes (64G) "+
			"or a share of the host's memory (25%); resized at run time by SetHostPageCache")
	gpuLayers := fs.Int("gpu-layers", -1, "blocks to place on a device for -load; -1 is as many as fit")
	sessions := fs.Int("sessions", 1, "concurrent sessions each linear device block reserves a recurrent state for, for -load (attention history is paged)")
	maxSeq := fs.Int("max-seq", 0, "default KV capacity per session, in positions (default: the model's context length)")
	orchestrate := fs.Bool("orchestrate", true,
		"move blocks between the host and the devices on the server's own initiative: a session that "+
			"generates is promoted onto a card, idle ones demoted to make room (.notes/design/orchestrator.md)")
	historyRoom := fs.Bool("history-room", true,
		"when a card cannot grow the history of a model it holds, demote another model idle on that card "+
			"before any of the talking model's blocks leaves it; off sends the talking model's blocks to the CPU")
	outgrow := fs.String("outgrow", "measured",
		"what makes room for a history that outgrows its card once no other model gives way: cpu moves "+
			"blocks to the CPU, home sends the oldest history to host memory, measured times both once and keeps the faster")
	reoffer := fs.Bool("reoffer", true,
		"offer a card the blocks it declined for room at a load again once it has room: a budget raised, "+
			"another model or session on it closed")
	memWatch := fs.Bool("memory-watch", true,
		"watch every card's free memory and the host's, and once a change holds for -memory-window move the "+
			"hottest models' blocks onto a card's room and grow the host's page budgets; memory taken below a "+
			"card's floor moves what was grown back off (.notes/design/memory-watch-policy.md)")
	memWindow := fs.Duration("memory-window", server.DefaultMemoryWindow,
		"how long another program's change in free memory must hold before -memory-watch acts on it")
	memFloor := fs.String("memory-floor", "512M",
		"what -memory-watch keeps free on a card -keep-free gives no floor: room past it is grown into, and "+
			"memory taken below it gives the growth back")
	loadCores := fs.Int("load-cores", 0,
		"the CPU cores a model loading beside another composes on, every other model's CPU work running on the rest "+
			"for the composition's length: 0 the engine's default, -1 none lent (the load composes on every core)")
	composeKeep := fs.Uint64("compose-keep", 0,
		"the bytes of composed CPU forms kept once no loaded model holds them, so a model loaded again finds them: "+
			"0 keeps none")
	turnLeases := fs.Int("turn-leases", 0,
		"share a load's cards among the models loaded on the same cards a turn at a time: n leases n tokens, handed "+
			"back between tokens when another model's request nears its deadline; -1 a whole phase; 0 no turns")
	turnTTFT := fs.Duration("turn-ttft", 10*time.Second, "the first-token deadline -turn-leases measures a waiting request by")
	turnTBT := fs.Duration("turn-tbt", 100*time.Millisecond, "the deadline between tokens -turn-leases measures a waiting request by")
	maxBatch := fs.Int("max-batch", 0,
		"generates of one model that decode as rows of one step. 0 is the engine's "+
			"bound (the widest step across sessions); 1 turns batching off")
	promptChunk := fs.Int("prompt-chunk", 0,
		"prompt tokens fed into one shared step when a request joins a batch. 0 is one "+
			"device prefill chunk")
	stepPrompt := fs.Int("step-prompt-tokens", 0,
		"prompt tokens one step carries beside decoding rows. 0 measures it: the tokens "+
			"that cost one decode step's time")
	stepCost := fs.Float64("step-cost", 0,
		"with -step-prompt-tokens 0, how many decode steps' time a step carrying prompt "+
			"tokens may take (0: the engine's default)")
	fairness := fs.Int("fairness", server.DefaultFairness,
		"0 to 100: 0 serves requests first come first served, each to its end (the most "+
			"tokens a second); higher time-slices running rows for waiting ones and feeds the next "+
			"prompts beside the oldest (shorter, evener waits for a first token)")
	jointSteps := fs.String("joint-steps", "auto",
		"how a batch's decode step runs: auto (time joint against one session after another, "+
			"per row count, and run the faster), always (one joint step) or never (each session alone)")
	promptSteps := fs.String("prompt-steps", "auto",
		"how a batch's prompt chunks run beside its decoding rows: auto (time each way in situ and run "+
			"the cheaper), always (as rows of the joint step) or never (each its session's own prefill)")
	decodeGroups := fs.Int("decode-groups", 0,
		"how many groups a batch splits its decoding rows into on a model over several cards, each "+
			"group stepping on its own so every card works at once: 0 or 1 one group, -1 one per card "+
			"holding blocks where the steps are one kernel for every row count (the composer's) and the "+
			"groups time faster than one, n at most n")
	warm := fs.Bool("warm", true,
		"after every load, run a short prefill and a decode step so the first request does not pay for them")
	tuneStore := fs.String("tune-store", tuneDir(),
		"directory jitllmd keeps what it measures and tunes on this machine in -- each device's profile, measured once "+
			"and pricing it ahead of the hardware table, the tuners' answers and each model's observed step scales -- "+
			"read again at the next start; off keeps nothing on disk and measures only a host CPU the table holds no row of "+
			"(default: JITLLM_TUNE_STORE, else jitllm under the user's cache directory)")
	noStore := fs.Bool("no-mem-cache", false,
		"turn off each model's memory cache: every request prefills its whole prompt")
	storeMax := fs.String("mem-cache-max", "",
		"bound each model's memory cache, e.g. 2G (default: an eighth of the model's host share, "+
			"and no more than an eighth of what the host has free)")
	hostMem := fs.String("host-mem", "",
		"host memory the loaded models divide, e.g. 64G or 75% of the host's total (default: re-read at each load, eight tenths "+
			"of the smallest of the cgroup limit, the bound NUMA nodes' memory and what is available)")
	maxQueue := fs.Int("max-queue", 0,
		"requests one model holds, running or waiting, before it answers 429; 0 is 64, -1 unbounded")
	retry := fs.Duration("retry-after", time.Second, "the Retry-After a 429 for a full queue names")
	kvF16 := fs.Bool("kv-f16", false,
		"the KV cache width of every load that names none: true binary16, false f32 (default: the engine's per-host choice)")
	kvCache := fs.String("kv-cache", "",
		"a directory sessions created with prompt_cache keep their prompt prefixes in; empty refuses such a session")
	kvCacheMax := fs.String("kv-cache-max", "8G", "what -kv-cache may occupy before its least recently used pages go; 0 is unbounded")
	imageAllow := fs.String("image-fetch-allow", "",
		"comma-separated hosts a picture named by an http(s) URL may be fetched from (exact names, or *.example.com "+
			"for one label under it); empty fetches nothing. Inline base64 pictures are always taken")
	imageHTTP := fs.Bool("image-fetch-http", false, "let -image-fetch-allow fetch over plain http (default https only)")
	imagePorts := fs.String("image-fetch-ports", "443,80", "comma-separated ports a fetch may connect to")
	imageFetches := fs.Int("image-fetch-concurrency", server.DefaultImageFetchConcurrency,
		"remote picture fetches running at once across the server")
	imageMax := fs.String("image-max", "20M", "the most encoded bytes one picture in a request may be")
	imageReqMax := fs.String("image-max-request", "64M", "the most encoded bytes all of a request's pictures may be")
	imageDecode := fs.Duration("image-decode-timeout", server.DefaultImageDecodeTimeout, "how long decoding one picture may take")
	imagePixels := fs.Int64("image-max-pixels", server.DefaultImageMaxPixels, "the most pixels (width x height) one picture may be")
	imageCount := fs.Int("image-max-count", server.DefaultImageMaxImages, "the most pictures one request may carry")
	imageTimeout := fs.Duration("image-fetch-timeout", server.DefaultImageFetchTimeout, "how long one remote picture fetch may take")
	version := fs.String("version", buildVersion(), "version string reported by GetServerInfo")
	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}
	if err := misplacedFlag(fs); err != nil {
		fatal("%v", err)
	}

	// Before anything is loaded: the daemon holds page frames for as long as
	// it lives, and a collector that cannot see the cgroup plans a heap goal
	// past it (AGENTS.md RULE 2f).
	if lim := goheap.Cap(); lim > 0 {
		fmt.Fprintf(os.Stderr, "go memory limit %.2f GiB\n", float64(lim)/(1<<30))
	}

	var budget uint64
	if *maxmem != "" {
		b, err := hostFigure(*maxmem)
		if err != nil {
			fatal("-maxmem: %v", err)
		}
		budget = b
	}

	memFloorBytes, err := gpu.ParseBytes(*memFloor)
	if err != nil {
		fatal("-memory-floor: %v", err)
	}
	keep, err := gpu.ParseKeepFree(*keepFree)
	if err != nil {
		fatal("-keep-free: %v", err)
	}
	cacheSize, err := engine.ParsePageCache(*hostCache)
	if err != nil {
		fatal("-host-page-cache: %v", err)
	}

	var storeBytes uint64
	if *storeMax != "" {
		b, err := gpu.ParseBytes(*storeMax)
		if err != nil {
			fatal("-mem-cache-max: %v", err)
		}
		storeBytes = b
	}

	imageBytes, err := gpu.ParseBytes(*imageMax)
	if err != nil {
		fatal("-image-max: %v", err)
	}
	imageReqBytes, err := gpu.ParseBytes(*imageReqMax)
	if err != nil {
		fatal("-image-max-request: %v", err)
	}
	var ports []int
	for _, f := range strings.Split(*imagePorts, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			fatal("-image-fetch-ports: %q is not a port", f)
		}
		ports = append(ports, n)
	}
	images, err := server.ImagePolicy{FetchAllow: strings.Split(*imageAllow, ","), FetchHTTP: *imageHTTP,
		FetchPorts: ports, FetchConcurrency: *imageFetches, FetchTimeout: *imageTimeout,
		DecodeTimeout: *imageDecode, MaxBytes: int64(imageBytes), MaxRequestBytes: int64(imageReqBytes),
		MaxPixels: *imagePixels, MaxImages: *imageCount}.Validate()
	if err != nil {
		fatal("-image-fetch-allow: %v", err)
	}

	var hostBudget sched.Mem
	if *hostMem != "" {
		m, err := gpu.ParseMem(*hostMem)
		if err == nil && m.Share() {
			_, err = hostFigure(*hostMem)
		}
		if err != nil {
			fatal("-host-mem: %v", err)
		}
		hostBudget = m
	}

	joint, ok := map[string]server.JointSteps{
		"auto": server.JointMeasured, "always": server.JointAlways, "never": server.JointNever,
	}[*jointSteps]
	if !ok {
		fatal("-joint-steps %q: want auto, always or never", *jointSteps)
	}
	prompts, ok := map[string]server.JointSteps{
		"auto": server.JointMeasured, "always": server.JointAlways, "never": server.JointNever,
	}[*promptSteps]
	if !ok {
		fatal("-prompt-steps %q: want auto, always or never", *promptSteps)
	}
	var kvWidth *bool
	if wasSet(fs, "kv-f16") {
		kvWidth = kvF16
	}
	outgrowAs, err := engine.ParseHistoryRoom(*outgrow)
	if err != nil {
		fatal("-outgrow: %v", err)
	}
	var store engine.KVStore
	if *kvCache != "" {
		max, err := gpu.ParseBytes(*kvCacheMax)
		if err != nil {
			fatal("-kv-cache-max: %v", err)
		}
		fsStore, err := engine.NewFileStoreLimit(*kvCache, max)
		if err != nil {
			fatal("-kv-cache: %v", err)
		}
		store = fsStore
	}
	demand := server.LoadOptions{MaxDeviceBlocks: *gpuLayers, Sessions: *sessions, DeviceIDs: []string{"auto"}}
	if *devices != "" {
		demand.DeviceIDs = strings.Split(*devices, ",")
	}
	e := server.New(server.Config{
		OnDemand:         demand,
		NoOnDemand:       !*onDemand,
		Stores:           stores,
		KVF16:            kvWidth,
		NoReoffer:        !*reoffer,
		NoMemoryWatch:    !*memWatch,
		MemoryWindow:     *memWindow,
		MemoryFloor:      memFloorBytes,
		LoadCores:        *loadCores,
		ComposeKeep:      *composeKeep,
		KeepFree:         keep,
		HostPageCache:    &cacheSize,
		OffHeap:          goheap.OffHeap,
		GC:               sched.GCPlan{Reserve: goheap.Reserve()},
		PromptStore:      store,
		ModelDir:         *models,
		MaxBatchRows:     *maxBatch,
		NoOrchestrate:    !*orchestrate,
		NoHistoryRoom:    !*historyRoom,
		Outgrow:          outgrowAs,
		TurnLeases:       *turnLeases,
		TurnTTFT:         *turnTTFT,
		TurnTBT:          *turnTBT,
		PromptChunk:      *promptChunk,
		StepPromptTokens: *stepPrompt,
		StepCost:         *stepCost,
		Fairness:         fairness,
		JointSteps:       joint,
		PromptSteps:      prompts,
		DecodeGroups:     *decodeGroups,
		DefaultMaxSeq:    *maxSeq,
		Version:          *version,
		// The ROCm library directory; the server package reads no environment.
		ROCm:          rocmDir(),
		TuneStore:     openTuneStore(*tuneStore),
		NoMemCache:    *noStore,
		MemCacheBytes: storeBytes,
		HostBudget:    hostBudget,
		MaxQueue:      *maxQueue,
		RetryAfter:    *retry,
		WarmLoads:     *warm,
		Images:        images,
	})
	defer e.Close()

	if *load != "" {
		o := server.LoadOptions{
			Path:            *load,
			ModelID:         *modelID,
			PageBudgetBytes: budget,
			MaxDeviceBlocks: *gpuLayers,
			Sessions:        *sessions,
		}
		o.DeviceIDs = server.DefaultDevices(nil)
		if *devices != "" {
			o.DeviceIDs = strings.Split(*devices, ",")
		}
		start := time.Now()
		lm, err := e.LoadModel(o)
		if err != nil {
			// Print the engine's own error: for a GGUF it is the convert
			// command.
			fatal("%v", err)
		}
		fmt.Fprintf(os.Stderr, "loaded %s in %s\n", lm.ID(), time.Since(start).Round(time.Millisecond))
		fmt.Fprintln(os.Stderr, lm.Placement())
	}

	key := *apiKey
	if key == "" {
		key = os.Getenv("JITLLM_API_KEY")
	}
	guard := server.Guard{APIKey: key, Addr: *addr}
	for _, o := range strings.Split(*allowOrigin, ",") {
		if o = strings.TrimSpace(o); o != "" {
			guard.AllowOrigins = append(guard.AllowOrigins, o)
		}
	}
	if w := exposure(*addr, key); w != "" {
		fmt.Fprintln(os.Stderr, w)
	}

	handler := e.Handler()
	if *webui {
		handler = server.WithWebUI(handler)
	}
	tlsOpt := server.TLS{CertFile: *tlsCert, KeyFile: *tlsKey, SelfSigned: *tlsSelf, Hosts: server.TLSHosts(*addr)}
	scheme, fingerprint := "http", ""
	var tlsConf *tls.Config
	if tlsOpt.On() {
		if tlsConf, fingerprint, err = tlsOpt.Config(); err != nil {
			fatal("%v", err)
		}
		scheme = "https"
	} else if key != "" && !server.Loopback(*addr) {
		fmt.Fprintln(os.Stderr, "jitllmd: WARNING: listening on "+*addr+", which is not loopback, over plain HTTP: "+
			"the -api-key crosses the network in clear, and clients that refuse that will not connect. "+
			"Set -tls-cert and -tls-key, or -tls-self-signed.")
	}
	srv := &http.Server{
		TLSConfig: tlsConf,
		Addr:      *addr,
		Handler:   guard.Wrap(handler),
		// No WriteTimeout: a streaming generate on an over-committed model
		// can run for minutes. The write side is bounded by the client's
		// context.
		ReadHeaderTimeout: 20 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	lns, err := server.Listen(*addr)
	if err != nil {
		fatal("%v", err)
	}
	errc := make(chan error, len(lns))
	for _, ln := range lns {
		if tlsConf != nil {
			go func() { errc <- srv.ServeTLS(ln, "", "") }()
			continue
		}
		go func() { errc <- srv.Serve(ln) }()
	}
	fmt.Fprintf(os.Stderr, "jitllmd on %s\n", *addr)
	for _, ln := range lns {
		fmt.Fprintf(os.Stderr, "  listening %s\n", ln.Addr())
	}
	if fingerprint != "" {
		fmt.Fprintf(os.Stderr, "  tls       sha256 %s\n", fingerprint)
	}
	fmt.Fprintf(os.Stderr, "  connect   %s://%s/jitllm.v1.ModelService/ListModels\n", scheme, hostOf(*addr))
	fmt.Fprintf(os.Stderr, "  openai    %s://%s/v1/chat/completions\n", scheme, hostOf(*addr))
	fmt.Fprintf(os.Stderr, "  anthropic %s://%s/v1/messages\n", scheme, hostOf(*addr))
	fmt.Fprintf(os.Stderr, "  api       %s://%s/api/chat\n", scheme, hostOf(*addr))

	select {
	case err := <-errc:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			fatal("%v", err)
		}
	case <-ctx.Done():
		fmt.Fprintln(os.Stderr, "\nshutting down")
		sctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		srv.Shutdown(sctx)
	}
}

// misplacedFlag refuses a flag that arrived after the first positional, which
// Go's flag package would otherwise ignore silently (the same guard as
// cmd/jitllm). It matches the flags the set defines rather than a leading
// dash, so an argument that merely looks like a flag is still an argument.
func misplacedFlag(fs *flag.FlagSet) error {
	known := map[string]bool{}
	fs.VisitAll(func(f *flag.Flag) { known[f.Name] = true })
	for _, a := range fs.Args() {
		if !strings.HasPrefix(a, "-") {
			continue
		}
		name := strings.TrimLeft(a, "-")
		if i := strings.IndexByte(name, '='); i >= 0 {
			name = name[:i]
		}
		if known[name] {
			return fmt.Errorf("flag -%s came after a positional argument, where Go's flag "+
				"package stops parsing; put it before", name)
		}
	}
	return nil
}

// exposure is the warning for a server that listens beyond loopback with no
// API key, and "" for one that does not.
func exposure(addr, key string) string {
	if server.Loopback(addr) || key != "" {
		return ""
	}
	return "jitllmd: WARNING: listening on " + addr + ", which is not loopback, with no -api-key: " +
		"anyone who can reach this port can use the engine and its models. " +
		"Set -api-key (or JITLLM_API_KEY), or bind to " + defaultAddr + "."
}

func hostOf(addr string) string {
	if strings.HasPrefix(addr, ":") {
		return "localhost" + addr
	}
	return addr
}

func fatal(format string, a ...any) {
	fmt.Fprintf(os.Stderr, "jitllmd: "+format+"\n", a...)
	os.Exit(1)
}

// hostFigure reads a figure of the host's memory: bytes, or a share of the
// host's total as sched.HostFree reports it, which the cgroup and the NUMA
// node bound -- resolved here, once.
func hostFigure(s string) (uint64, error) {
	m, err := gpu.ParseMem(s)
	if err != nil || !m.Share() {
		return m.Bytes, err
	}
	_, total := sched.HostFree()
	if total == 0 {
		return 0, fmt.Errorf("this host reports no total memory to take %s of; give it in bytes", m)
	}
	return m.Of(total), nil
}
