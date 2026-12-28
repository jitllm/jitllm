package main

import (
	"cmp"
	"context"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"runtime"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jitllm/jitllm/engine/device/cpudev"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/cmd/goheap"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// speedCmd is the pp/tg measurement: a prompt of -p tokens and a
// greedy decode of -n, each timed on its own, -r times on fresh instances after
// one untimed warm-up of both.
//
// run's "prompt" figure is not a prefill rate: the first prompt of a process
// compiles and loads the batched kernels, which speed's untimed warm-up
// excludes.
func speedCmd(procStart time.Time, args []string) error {
	fs := flag.NewFlagSet("speed", flag.ExitOnError)
	dev := fs.String("devices", deviceDefault("speed"), "where to run the blocks, as run's -devices")
	p := fs.Int("p", 512, "prompt tokens")
	n := fs.Int("n", 128, "generated tokens")
	reps := fs.Int("r", 3, "timed repetitions")
	vram := memoryFlag(fs, "vram", "device weight budget, bytes or 3G/512M, or a percent of each device's total (80%); 0 asks each device what it has free")
	cpuProf := fs.String("cpuprofile", "", "write a CPU profile of the timed prompts (not the warm-up or the decodes) here; with -sessions, of each arm's first round as FILE.alone and FILE.joint")
	tgProf := fs.String("tgprofile", "", "write a CPU profile of the timed decodes here")
	gcStats := fs.Bool("gcstats", false, "print what the Go collector did during each timed prompt and decode: allocations a token, cycles, pauses, GC CPU")
	memProf := fs.String("memprofile", "", "write allocation profiles at every allocation (MemProfileRate 1) around the first timed prompt and decode, as PREFIX.{0,pp,tg0,tg}; diff with pprof -base")
	ttft := fs.Bool("ttft", false, "time to first token instead of pp/tg: cold (from opening the model to the "+
		"first prompt's first token) and warm (a fresh session tokenizing a -p token prompt, prefilling it and "+
		"sampling, -r times)")
	textFile := fs.String("text", "", "-ttft's prompt from this file (all of it; -p only sizes the default prose)")
	sessions := fs.Int("sessions", 0, "decode N sessions -n tokens, one after another and together "+
		"(model.Step), interleaved over -r rounds; with -ttft, after the cold request, time one request and N "+
		"arriving at once, each a distinct prompt stepped by the server's batcher (engine.Batcher), in place of the warm requests")
	ttftLens := fs.String("ttft-lengths", "", "with -ttft -sessions, the prompt lengths of the batched requests, "+
		"comma-separated, each at most -p (default -p)")
	depth := fs.Int("depth", 0, "prefill this many tokens into the decoding session first, so decode is timed at that context length")
	text := fs.String("depth-text", "", "with -depth, the file whose first -depth tokens are the history instead of the seed sentence repeated: a mixture's routing over real text, which a repeated sentence does not have")
	traceTokens := fs.Int("trace-tokens", 0, "print, for each of the first N decoded tokens, its time and what it cost the card: experts missed, submissions, replays, history growths, page spaces made, drain")
	kernBlock := fs.Int("kernel-clock", 0, "arm CUDA's kernel clock for N decoded tokens, then leave it off for N, alternating: "+
		"the armed tokens give the device's own timeline (each kernel's time and the device idle before it, which do not overlap) "+
		"and the two halves' walls give the instrument's own cost, measured in this same pass")
	kernAA := fs.Bool("kernel-clock-aa", false, "with -kernel-clock, never arm the clock: both halves are the same arm, the self-control for this harness")
	temp := fs.Float64("temp", 0, "decode with this sampling temperature, the device drawing each token as run's does; 0 decodes greedily")
	topK := fs.Int("top-k", 0, "with -temp, keep only the k most likely tokens; 0 = off")
	topP := fs.Float64("top-p", 0, "with -temp, nucleus sampling; 0 or 1 = off")
	repPen := fs.Float64("repeat-penalty", 1, "with -temp, penalise recently seen tokens; 1 = off")
	spec := addSpecFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	specOpts, err := spec.options()
	if err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: jitllm speed [-devices SPEC] [-p N] [-n N] [-r N] [-vram B] <model.jlm>")
	}
	if *memProf != "" {
		runtime.MemProfileRate = 1
	}
	t00 := time.Now() // cold time to first token counts from here
	// The collector is set up as run sets it, JITLLM_GOGC among it.
	goheap.Cap()
	// The runs are never idle, so they keep the load's growth (goheap.Loading).
	goheap.Loading()
	if *ttft && *cpuProf != "" {
		// -ttft profiles the cold path, open to the first token; ttftRun stops it.
		f, err := os.Create(*cpuProf)
		if err != nil {
			return err
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			return err
		}
	}
	mo, io := loadOpts(nil, 0)
	// The devices the blocks may run on, as run lists them: a spec without
	// the CPU composes no block on it that a card takes.
	io = append(io, engine.WithDevices(perfMapSpec(*dev)))
	io = append(io, engine.WithSpeculation(specOpts != nil))
	m, err := model.Open(fs.Arg(0), mo...)
	if err != nil {
		return err
	}
	defer m.Close()
	// One CPU device for the run: every instance it makes takes turns on its
	// workers and shares the model's forms.
	cd, err := engine.OpenCPU(io...)
	if err != nil {
		return err
	}
	defer cd.Close()
	io = append(io, engine.WithCPU(cd))
	// The CPU device keeps the model's forms and frames for the run: the
	// instances below come and go, and the last of them to close would
	// otherwise take them along. The first one makes the frames, under its
	// page quota, and a preload is waited for there.
	cd.HoldModel(m.Id)
	defer cd.ReleaseModel(m.Id)
	// The devices open beside the first instance's composition, as run's do;
	// "devices" is what is left to wait for once it is done.
	// -sessions decodes its sessions together as one ragged step across them
	// (engine.Step), so the device is told that width (gpu.Config.StepRows),
	// as batchCmd and the server's step loop tell it; every other arm steps
	// one session and reserves nothing for a step it never runs.
	stepRows := 0
	if *sessions > 0 {
		stepRows = engine.MaxStepRows
	}
	devices := openDevicesBeside(*dev, *vram, 0, m.StreamGroups(), stepRows)
	defer func() {
		if o := devices(); o.err == nil {
			o.close()
		}
	}()
	// -ttft's first request makes the frames and composes the CPU's parts
	// itself, beside the card's placement (engine.WithAttach), as a request
	// to a fresh process does.
	if !*ttft {
		first, err := engine.NewInstance(m, 1, io...)
		if err != nil {
			return err
		}
		err = preloadWait(first.FramesOn(nn.CPU))
		first.Close()
		if err != nil {
			return err
		}
	}
	tOpen := time.Since(t00)
	var d nn.LayerDevice
	var name string
	var ctr *backend.Counters
	// device waits for the devices once: -ttft's first request waits inside
	// its placement, beside the CPU's composition (engine.WithAttach), and its
	// "devices" is then 0.
	device := sync.OnceValue(func() error {
		o := devices()
		if o.err != nil {
			return o.err
		}
		d, name = o.dev, o.name
		ctr = tierCounters(d)
		ctr.SetCUDATiming(os.Getenv("JITLLM_CUDA_TIMING") == "1")
		ctr.SetCUDAKernelTiming(os.Getenv("JITLLM_CUDA_KERNEL_TIMING") == "1")
		return nil
	})
	var tDev time.Duration
	if !*ttft {
		if err := device(); err != nil {
			return err
		}
		tDev = time.Since(t00) - tOpen
	}
	seed := m.Vocab.Encode("The capital of France is", true)
	prompt := make([]int32, *p)
	for i := range prompt {
		prompt[i] = seed[i%len(seed)]
	}
	if *text != "" && *depth == 0 {
		b, rerr := os.ReadFile(*text)
		if rerr != nil {
			return rerr
		}
		ids := m.Vocab.Encode(string(b), true)
		if len(ids) < *p {
			return fmt.Errorf("-text holds %d tokens, -p wants %d", len(ids), *p)
		}
		copy(prompt, ids[:*p])
	}
	// attach puts a fresh instance of n positions on the device.
	attach := func(n int) (*engine.Instance, error) {
		open := func() (nn.LayerDevice, error) {
			err := device()
			return d, err
		}
		st, err := engine.NewInstance(m, n, append(slices.Clip(io), engine.WithAttach(open, -1))...)
		if err != nil {
			return nil, err
		}
		return st, nil
	}
	measuring := false
	one := func(timed bool) (pp, tg time.Duration, err error) {
		// The prompt's instance is closed before the decode's is opened: two
		// live sessions each hold a KV cache on every card, and the tier does
		// not budget a second one. pp and tg are separate runs.
		st, err := attach(*p + 1)
		if err != nil {
			return 0, 0, err
		}
		if timed && *cpuProf != "" {
			f, perr := os.Create(*cpuProf)
			if perr != nil {
				return 0, 0, perr
			}
			defer f.Close()
			// 2 kHz: a prompt is a few hundred ms, and the host's share of it
			// sits in gaps of a few ms that 100 Hz samples cannot see.
			runtime.SetCPUProfileRate(2000)
			cpudev.PoolOf(st.Devices()).SetRegionLabels(true) // attribution for generated code; see sched.WithRegionLabels
			if perr := pprof.StartCPUProfile(f); perr != nil {
				return 0, 0, perr
			}
		}
		if timed && *memProf != "" {
			if perr := writeAllocProfile(*memProf + ".0"); perr != nil {
				return 0, 0, perr
			}
		}
		ctr.CUDAKernelTimes() // clear: only the timed prompt is reported
		g0 := readGC()
		var ps0 gpu.Stats
		if g, ok := d.(*gpu.GPU); ok {
			ps0 = g.Stats()
		}
		t0 := time.Now()
		// The timer stops when Prefill returns: it hands back the last row's
		// logits read from the device, so the device has finished; that is
		// the pp boundary (decode of the batch with the last row's
		// logits, then a synchronize), with no sampling and no tokenizing.
		lg, err := st.Prefill(prompt)
		pp = time.Since(t0)
		if g, ok := d.(*gpu.GPU); ok && timed {
			printPromptStreams(os.Stdout, g.Stats(), ps0, *p, pp)
		}
		if err == nil {
			err = warmHonest(st, len(prompt), lg, m.Cfg.NVocab)
		}
		if timed {
			stepLine(st)
		}
		if *gcStats {
			gcDelta(fmt.Sprintf("pp%d", *p), g0, readGC(), *p)
		}
		if timed && *memProf != "" {
			if perr := writeAllocProfile(*memProf + ".pp"); perr != nil {
				return 0, 0, perr
			}
		}
		if timed && *cpuProf != "" {
			pprof.StopCPUProfile()
		}
		if timed && err == nil {
			printKernelTimes(os.Stdout, ctr, "a prompt", 1)
		}
		if g, ok := d.(*gpu.GPU); ok && measuring {
			fmt.Fprintln(os.Stdout, "vram with the prompt's instance:")
			printVRAM(os.Stdout, g.VRAM())
		}
		ppOn, spills, fails, tails := st.GPULayers(), st.Spills(), st.DeviceDemotions(), st.TailRowChunks()
		moves := st.Relocations() + st.Reclaims()
		st.Close()
		if err != nil {
			return 0, 0, err
		}
		// The decode starts on a fresh instance at position 1, so its boundary
		// is the baseline row's (RULE 1) and it is not a decode at the
		// prompt's depth. Speculation starts from the seed
		// sentence instead: a prediction block's acceptance is a property of
		// the text, and a one-token prompt has none to speak of.
		st2, err := attach(*n + *depth + len(seed) + 2)
		if err != nil {
			return 0, 0, err
		}
		defer st2.Close()
		textNext := int32(-1)
		if *depth > 0 {
			hist := make([]int32, *depth)
			for i := range hist {
				hist[i] = seed[i%len(seed)]
			}
			if *text != "" {
				b, rerr := os.ReadFile(*text)
				if rerr != nil {
					return 0, 0, rerr
				}
				ids := m.Vocab.Encode(string(b), true)
				if len(ids) < *depth {
					return 0, 0, fmt.Errorf("-text holds %d tokens, -depth wants %d", len(ids), *depth)
				}
				copy(hist, ids[:*depth])
				textNext, hist = hist[*depth-1], hist[:*depth-1]
			}
			if _, err = st2.Prefill(hist); err != nil {
				return 0, 0, err
			}
		}
		var sp *engine.Speculator
		var next int32
		if specOpts != nil {
			if sp, err = st2.Speculate(specOpts...); err != nil {
				return 0, 0, err
			}
			defer sp.Close()
			if next, err = sp.Start(seed, nil); err != nil {
				return 0, 0, err
			}
		} else {
			first := seed[0]
			if textNext >= 0 {
				first = textNext
			}
			if next, err = st2.ForwardGreedy(first); err != nil {
				return 0, 0, err
			}
		}
		if timed && *tgProf != "" {
			f, perr := os.Create(*tgProf)
			if perr != nil {
				return 0, 0, perr
			}
			defer f.Close()
			cpudev.PoolOf(st2.Devices()).SetRegionLabels(true) // attribution for generated code; see sched.WithRegionLabels
			if perr := pprof.StartCPUProfile(f); perr != nil {
				return 0, 0, perr
			}
			defer pprof.StopCPUProfile()
		}
		ctr.CUDAGraphTimes() // clear: only the timed decode is reported
		ctr.CUDAKernelTimes()
		if timed && *memProf != "" {
			if perr := writeAllocProfile(*memProf + ".tg0"); perr != nil {
				return 0, 0, perr
			}
		}
		g0 = readGC()
		var acct0 gpu.Stats
		dc0 := ctr.DriverCalls()
		gp, haveGPU := d.(*gpu.GPU)
		if haveGPU {
			acct0 = gp.Stats()
		}
		t0 = time.Now()
		if sp != nil {
			for got := 0; got < *n; {
				toks, err := sp.Next(nil)
				if err != nil {
					return 0, 0, err
				}
				got += len(toks)
			}
		} else if *temp > 0 {
			sm := &engine.Sampler{Temp: *temp, TopK: *topK, TopP: *topP, RepeatPen: *repPen, RepeatLastN: 64, Seed: 1}
			for i := 0; i < *n; i++ {
				sm.Observe(next)
				if next, err = st2.ForwardSample(next, sm); err != nil {
					return 0, 0, err
				}
			}
		} else {
			var trace []tokenStep
			var kc *kernelClock
			if measuring {
				kc = newKernelClock(ctr, *kernBlock, *kernAA)
			}
			for i := 0; i < *n; i++ {
				kc.at(i)
				ts := time.Now()
				if next, err = st2.ForwardGreedy(next); err != nil {
					return 0, 0, err
				}
				kc.token(time.Since(ts))
				if *traceTokens > 0 && measuring && haveGPU && i < *traceTokens {
					st := gp.Stats()
					trace = append(trace, tokenStep{took: time.Since(ts), misses: st.StreamCacheMisses, subs: st.Submits,
						replays: st.Replays, grows: st.KVGrows, spaces: st.SpacesMade, drain: st.TStreamWait})
				}
			}
			kc.finish()
			printTokenTrace(os.Stdout, acct0.StreamCacheMisses, acct0.Submits, acct0.Replays, acct0.KVGrows, acct0.SpacesMade, acct0.TStreamWait, trace)
			kc.print(os.Stdout, *n)
		}
		tg = time.Since(t0)
		if measuring && haveGPU {
			printTokenAccount(os.Stdout, acct0, gp.Stats(), *n, tg)
			printVRAM(os.Stdout, gp.VRAM())
		}
		if haveGPU && timed {
			printHostPerToken(os.Stdout, gp.Stats(), acct0, ctr.DriverCalls(), dc0, *n)
		}
		if sp != nil && timed {
			printSpec(os.Stdout, sp)
		}
		if *gcStats {
			gcDelta(fmt.Sprintf("tg%d", *n), g0, readGC(), *n)
		}
		if timed && *memProf != "" {
			if perr := writeAllocProfile(*memProf + ".tg"); perr != nil {
				return 0, 0, perr
			}
		}
		if timed {
			printKernelTimes(os.Stdout, ctr, "a token", *n)
		} else {
			ctr.CUDAKernelTimes()
		}
		if busy, gap := ctr.CUDAGraphTimes(); timed && len(busy) > 0 {
			// JITLLM_CUDA_TIMING=1: the device clock's view of the decode.
			fmt.Printf("cuda graph timing: %d replays, device %.1f us, gap before %.1f us (medians); wall %.1f us/token\n",
				len(busy), medianF32(busy), medianF32(gap), float64(tg.Microseconds())/float64(*n))
			// And the sums, which are the accounting. A replay's device time
			// and the device-clock gap before it are consecutive intervals of
			// one stream, so they do not overlap: their sum is the span the
			// replays covered, and a wall may be set against it without
			// assuming anything. Whatever is NOT in that span is the launches
			// issued one by one (they fall inside these gaps) and the host
			// before the first replay and after the last.
			sum := func(v []float32) float64 {
				t := 0.0
				for _, x := range v {
					if x >= 0 {
						t += float64(x)
					}
				}
				return t
			}
			wall := float64(tg.Microseconds()) / float64(*n)
			sb, sg := sum(busy)/float64(*n), sum(gap)/float64(*n)
			fmt.Printf("cuda graph timing: a token replays %.1f graph(s): device %.1f us, device idle before them %.1f us, "+
				"their span %.1f us of a %.1f us wall (%.1f%%); the span's remainder is the launches issued one by one and the host outside the replays\n",
				float64(len(busy))/float64(*n), sb, sg, sb+sg, wall, 100*(sb+sg)/max(wall, 1e-9))
			fmt.Printf("cuda graph timing: a token's replays sum to device %.1f us and gap %.1f us\n",
				sumF32(busy)/float64(*n), sumF32(gap)/float64(*n))
		}
		if timed && d != nil {
			fmt.Printf("device %s: prompt on %d/%d blocks, decode on %d, %d spill(s), %d relocation(s)+reclaim(s), %s\n", name,
				ppOn, m.Cfg.NLayer, st2.GPULayers(), spills+st2.Spills(),
				moves+st2.Relocations()+st2.Reclaims(), deviceStats(d))
			// JITLLM_SPEED_WALL=1: the decode as a fraction of the card's read
			// wall, measured here (RULE 1). The bytes are the resident
			// weights, each read once a token by a dense decode: what the card
			// holds less its scratch, its parts' buffers and its history pool,
			// whose sizes follow the split and the context, not the model.
			if g, ok := d.(*gpu.GPU); ok && os.Getenv("JITLLM_SPEED_WALL") == "1" {
				if wall, wname, werr := deviceReadWall(2048, 21); werr != nil {
					fmt.Printf("read wall: %v\n", werr)
				} else {
					rate := float64(*n) / tg.Seconds()
					st := g.Stats()
					gb := (float64(g.Bytes()) - float64(st.ScratchBytes+st.ComposedBytes+st.KVPoolBytes)) / 1e9
					fmt.Printf("eta: %s, %.3f GB/token x %.1f tok/s = %.1f GB/s of a %.1f GB/s read wall = %.1f%%\n",
						wname, gb, rate, gb*rate, wall, 100*gb*rate/wall)
				}
			}
			if tails > 0 {
				// engine/model/tailrows.go
				fmt.Printf("prompt: %d few-row chunk(s) ran as a ragged step\n", tails)
			}
		}
		// A demotion moves the blocks to the host mid-run: the rate is then the
		// host's, and printing it without saying so is a wrong row.
		if n := fails + st2.DeviceDemotions(); n > 0 && d != nil {
			fmt.Printf("★ the device failed %d time(s) and its blocks moved to the host: %s\n", n, deviceErr(d))
		}
		return pp, tg, nil
	}
	if *ttft {
		lens := []int{*p}
		if *ttftLens != "" {
			lens = lens[:0]
			for f := range strings.SplitSeq(*ttftLens, ",") {
				l, err := strconv.Atoi(strings.TrimSpace(f))
				if err != nil || l < 1 || l > *p {
					return fmt.Errorf("-ttft-lengths: %q is not a length from 1 to -p (%d)", f, *p)
				}
				lens = append(lens, l)
			}
		}
		return ttftRun(m, attach, *p, *n, *textFile, *reps, procStart, t00, tOpen, tDev, func() *backend.Counters { return ctr }, func() nn.LayerDevice { return d },
			*sessions, lens)
	}
	if *sessions > 0 {
		return sessionsRun(attach, prompt, *sessions, *n, *reps, ctr, d, *cpuProf)
	}
	if _, _, err := one(false); err != nil {
		return err
	}
	measuring = true
	var pps, tgs, read []float64
	for r := 0; r < *reps; r++ {
		b0 := m.Container.PagedBytes()
		pp, tg, err := one(r == 0)
		if err != nil {
			return err
		}
		ppr, err := perSecond(fmt.Sprintf("pp%d", *p), *p, pp)
		if err != nil {
			return err
		}
		// -n 0 times no decode (the prefill harness's warm row): its span is
		// whatever the clock read around nothing, zero on some runs, and a
		// refusal there threw away the prompt's rate with it.
		tgr := 0.0
		if *n > 0 {
			if tgr, err = perSecond(fmt.Sprintf("tg%d", *n), *n, tg); err != nil {
				return err
			}
		}
		pps = append(pps, ppr)
		tgs = append(tgs, tgr)
		read = append(read, float64(m.Container.PagedBytes()-b0)/(1<<20))
	}
	// The warm-up policy goes beside the rates, so a row says what it is.
	fmt.Printf("warm prefill, pp%d, no prefix reuse: 1 untimed warm-up prompt and decode, then %d timed, "+
		"every sample reported; each a fresh State at position 0, all %d rows computed (warmHonest), the "+
		"last row's logits read back before the timer stops\n", *p, *reps, *p)
	fmt.Printf("pp%d %s tok/s   tg%d %s tok/s\n", *p, rates(pps), *n, rates(tgs))
	fmt.Printf("file reads %s MiB a timed prompt and decode\n", rates(read))
	return nil
}

// printPromptStreams is what a timed prompt's streamed blocks cost the wall:
// the drain before each selection read, the fills' reads and puts, the bytes
// brought to the card and what the space found.
func printPromptStreams(w io.Writer, now, was gpu.Stats, rows int, wall time.Duration) {
	ms := func(a, b time.Duration) float64 { return float64((a - b).Microseconds()) / 1e3 }
	fmt.Fprintf(w, "prompt of %d rows, wall %.0f ms: streamed blocks drain %.0f ms, fill read %.0f ms, put %.0f ms (host-to-device %.0f ms for %.0f MiB, %.2f GiB/s); "+
		"%d fills, %d mid-block reads, %d missed pages, %d found, %d split steps (%d hit, %d missed); "+
		"missed experts uploaded %.1f MiB in %.1f ms, run on the host %.1f MiB in %.1f ms (an expert read once for every row that picked it: %d distinct experts)\n",
		rows, float64(wall.Microseconds())/1e3, ms(now.TStreamWait, was.TStreamWait), ms(now.TStreamRead, was.TStreamRead), ms(now.TStreamPut, was.TStreamPut),
		ms(now.TStreamH2D, was.TStreamH2D), float64(now.StreamBytes-was.StreamBytes)/(1<<20),
		float64(now.StreamBytes-was.StreamBytes)/(1<<30)/max((now.TStreamH2D-was.TStreamH2D).Seconds(), 1e-9),
		now.StreamFills-was.StreamFills, now.MidReads-was.MidReads, now.StreamCacheMisses-was.StreamCacheMisses,
		now.StreamCacheHits-was.StreamCacheHits, now.SplitSteps-was.SplitSteps, now.SplitHits-was.SplitHits, now.SplitMisses-was.SplitMisses,
		(now.MissUpBytes-was.MissUpBytes)/(1<<20), (now.MissUpSecs-was.MissUpSecs)*1e3,
		(now.MissHostBytes-was.MissHostBytes)/(1<<20), (now.MissHostSecs-was.MissHostSecs)*1e3, now.MissHostExperts-was.MissHostExperts)
}

// printHostPerToken prints a timed decode's streamed-expert, upload and driver

// counters per token over the decode's n. Where the host thread's wall went --
// staging, the submit closure with the waits inside it, the read -- is
// printTokenAccount's.
func printHostPerToken(w io.Writer, now, was gpu.Stats, dnow, dwas backend.DriverCalls, n int) {
	us := func(a, b time.Duration) float64 { return float64((a - b).Microseconds()) / float64(n) }
	fn := float64(n)
	fmt.Fprintf(w, "streamed experts per token: %.1f selected found, %.1f missed; %.1f fills; %.1f mid-block reads; split %.1f hit %.1f missed; "+
		"uploaded %.2f MiB in %.0f us, run on the host %.2f MiB in %.0f us; wait %.0f us, host read %.0f us, put %.0f us; %.1f card blocks, %.1f redone\n",
		float64(now.StreamCacheHits-was.StreamCacheHits)/fn, float64(now.StreamCacheMisses-was.StreamCacheMisses)/fn,
		float64(now.StreamFills-was.StreamFills)/fn, float64(now.MidReads-was.MidReads)/fn,
		float64(now.SplitHits-was.SplitHits)/fn, float64(now.SplitMisses-was.SplitMisses)/fn,
		(now.MissUpBytes-was.MissUpBytes)/fn/(1<<20), (now.MissUpSecs-was.MissUpSecs)*1e6/fn,
		(now.MissHostBytes-was.MissHostBytes)/fn/(1<<20), (now.MissHostSecs-was.MissHostSecs)*1e6/fn,
		us(now.TStreamWait, was.TStreamWait), us(now.TStreamRead, was.TStreamRead), us(now.TStreamPut, was.TStreamPut),
		float64(now.CardBlocks-was.CardBlocks)/fn, float64(now.CardRedone-was.CardRedone)/fn)
	for a, name := range [2]string{"uploaded", "run on the host"} {
		if steps := now.MissArmSteps[a] - was.MissArmSteps[a]; steps > 0 {
			pages := now.MissArmPages[a] - was.MissArmPages[a]
			secs := now.MissArmSecs[a] - was.MissArmSecs[a]
			fmt.Fprintf(w, "missing one-row steps %s: %.1f a token, %d pages, %.1f us a step, %.1f us a page, %.0f us a token\n",
				name, float64(steps)/fn, pages, secs*1e6/float64(steps), secs*1e6/float64(pages), secs*1e6/fn)
		}
	}
	for a, name := range [2]string{"uploaded", "run on the host"} {
		for m := 1; m < len(now.MissByN[a]); m++ {
			if c := now.MissByN[a][m] - was.MissByN[a][m]; c > 0 {
				fmt.Fprintf(w, "  %s, %d page(s) a step: %d steps, %.1f us a step\n", name, m, c, (now.MissBySecs[a][m]-was.MissBySecs[a][m])*1e6/float64(c))
			}
		}
	}
	fmt.Fprintf(w, "expert upload per token: sheet lookup %.0f us, gather %.0f us, host-to-device %.0f us for %.2f MiB (%.2f GiB/s); %.1f plane(s) direct, %.1f from frames, %.1f pinned, %.1f gathered, %.1f staged\n",
		us(now.TStreamSheet, was.TStreamSheet), us(now.TStreamCopy, was.TStreamCopy), us(now.TStreamH2D, was.TStreamH2D),
		float64(now.StreamBytes-was.StreamBytes)/fn/(1<<20),
		float64(now.StreamBytes-was.StreamBytes)/(1<<30)/max((now.TStreamH2D-was.TStreamH2D).Seconds(), 1e-9),
		float64(now.StreamDirect-was.StreamDirect)/fn, float64(now.StreamFromFrame-was.StreamFromFrame)/fn,
		float64(now.StreamPinned-was.StreamPinned)/fn, float64(now.StreamGathered-was.StreamGathered)/fn, float64(now.StreamStaged-was.StreamStaged)/fn)
	fmt.Fprintf(w, "space so far: %d slots, %d shrink(s), %d cache(s) dropped, %d space(s) made, %d yield(s), %d cross-block eviction(s), %d hits, %d misses\n",
		now.StreamCacheSize, now.SpaceShrinks, now.CachesDropped, now.SpacesMade, now.SpaceYields, now.CrossBlockEvictions, now.StreamCacheHits, now.StreamCacheMisses)
	fmt.Fprintf(w, "scan so far: %d lookups of %d selected\n", now.ScanLookups, now.ScanPages)
	fmt.Fprintf(w, "pieces per token: %.1f replayed, %.2f captured, %.2f declined\n",
		float64(now.PieceReplays-was.PieceReplays)/fn, float64(now.PieceCaptures-was.PieceCaptures)/fn, float64(now.PieceDeclined-was.PieceDeclined)/fn)
	per := func(a, b int64) float64 { return float64(a-b) / float64(n) }
	fmt.Fprintf(w, "driver per token: %.1f launches issued one by one, %.1f replays, %.1f writes (%.1f copies), %.1f waits\n",
		per(dnow.Launches, dwas.Launches), per(dnow.Replays, dwas.Replays), per(dnow.Writes, dwas.Writes),
		per(dnow.Copies, dwas.Copies), per(dnow.Syncs, dwas.Syncs))
}

// sumF32 is the sum of v's non-negative entries.
func sumF32(v []float32) float64 {
	t := 0.0
	for _, x := range v {
		if x >= 0 {
			t += float64(x)
		}
	}
	return t
}

// medianF32 is the median of v's non-negative entries, or -1.
func medianF32(v []float32) float32 {
	var w []float32
	for _, x := range v {
		if x >= 0 {
			w = append(w, x)
		}
	}
	if len(w) == 0 {
		return -1
	}
	slices.Sort(w)
	return w[len(w)/2]
}

// sessionsRun is speed -sessions: k sessions on the device, each prefilled
// with prompt, decode n tokens a round, alternately one session after another
// and all together through engine.Step. Each arm's rate is the k sessions'
// tokens over its wall; on a card, each arm's account follows it, a step of
// the k sessions' tokens at a time, and -cpuprofile (prof) profiles each
// arm's first round apart.
func sessionsRun(attach func(int) (*engine.Instance, error), prompt []int32, k, n, reps int, ctr *backend.Counters, d nn.LayerDevice, prof string) error {
	var alone, together []float64
	gp, haveGPU := d.(*gpu.GPU)
	for r := 0; r < 2*reps; r++ {
		joint := r%2 == 1
		sts := make([]*engine.Instance, k)
		toks := make([]int32, k)
		for i := range sts {
			// Closed at the end of the round; an error ends the process.
			st, err := attach(len(prompt) + n + 2)
			if err != nil {
				return err
			}
			lg, err := st.Prefill(prompt)
			if err != nil {
				return err
			}
			tok, err := st.Sample(nil, lg)
			if err != nil {
				return err
			}
			sts[i], toks[i] = st, tok
		}
		ctr.CUDAKernelTimes() // clear: only this arm's steps are reported
		var st0 gpu.Stats
		if haveGPU {
			st0 = gp.Stats()
		}
		dc0 := ctr.DriverCalls()
		_, rb0 := ctr.HostReads()
		cpu0, _ := processUsage()
		// -cpuprofile takes the first round of each arm, apart.
		var pf *os.File
		if prof != "" && r < 2 {
			name := prof + ".alone"
			if joint {
				name = prof + ".joint"
			}
			f, err := os.Create(name)
			if err != nil {
				return err
			}
			if r == 0 {
				runtime.SetCPUProfileRate(1000)
			}
			if err := pprof.StartCPUProfile(f); err != nil {
				f.Close()
				return err
			}
			pf = f
		}
		t0 := time.Now()
		for range n {
			if joint {
				lgs, err := engine.Step(sts, toks)
				if err != nil {
					return err
				}
				for i, lg := range lgs {
					if toks[i], err = sts[i].Sample(nil, lg); err != nil {
						return err
					}
				}
				continue
			}
			for i, st := range sts {
				lg, err := st.Forward(toks[i])
				if err != nil {
					return err
				}
				if toks[i], err = st.Sample(nil, lg); err != nil {
					return err
				}
			}
		}
		wall := time.Since(t0)
		if pf != nil {
			pprof.StopCPUProfile()
			pf.Close()
		}
		rate, err := perSecond(fmt.Sprintf("%d sessions x tg%d", k, n), k*n, wall)
		if err != nil {
			return err
		}
		arm := fmt.Sprintf("a step of %d sessions one after another", k)
		if joint {
			arm = fmt.Sprintf("a step of %d sessions together", k)
		}
		printKernelTimes(os.Stdout, ctr, arm, n)
		if haveGPU {
			// Each arm's counters a step of the k sessions' tokens, the
			// same tokens in both arms.
			cpu1, _ := processUsage()
			_, rb1 := ctr.HostReads()
			now := gp.Stats()
			fmt.Printf("arm: %s, %.2f tok/s; host CPU %.2f cores busy; %.2f MiB read back; %.2f ragged step(s), %.2f split step(s) (%.2f of several rows), "+
				"missed: %.2f uploaded / %.2f hosted / %.2f unoffered (one row), %.2f / %.2f / %.2f (rows)\n",
				arm, rate, (cpu1-cpu0)/wall.Seconds(), float64(rb1-rb0)/float64(n)/(1<<20), float64(now.RowsSteps-st0.RowsSteps)/float64(n),
				float64(now.SplitSteps-st0.SplitSteps)/float64(n), float64(now.SplitRowSteps-st0.SplitRowSteps)/float64(n),
				float64(now.MissUploads[0]-st0.MissUploads[0])/float64(n), float64(now.MissHosted[0]-st0.MissHosted[0])/float64(n),
				float64(now.MissUnoffered[0]-st0.MissUnoffered[0])/float64(n),
				float64(now.MissUploads[1]-st0.MissUploads[1])/float64(n), float64(now.MissHosted[1]-st0.MissHosted[1])/float64(n),
				float64(now.MissUnoffered[1]-st0.MissUnoffered[1])/float64(n))
			printTokenAccount(os.Stdout, st0, now, n, wall)
			printHostPerToken(os.Stdout, now, st0, ctr.DriverCalls(), dc0, n)
		}
		if joint {
			together = append(together, rate)
		} else {
			alone = append(alone, rate)
		}
		for _, st := range sts {
			st.Close()
		}
	}
	slices.Sort(alone)
	slices.Sort(together)
	fmt.Printf("sessions %d x tg%d: one after another %s tok/s, together %s tok/s (%.2fx)\n", k, n,
		rates(alone), rates(together), together[len(together)/2]/alone[len(alone)/2])
	return nil
}

// tierCounters is what the device tier d counts into, or Counters of their
// own, which nothing feeds, when the blocks run on the CPU alone.
func tierCounters(d nn.LayerDevice) *backend.Counters {
	if g, ok := d.(*gpu.GPU); ok {
		return g.Counters()
	}
	return &backend.Counters{}
}

// printKernelTimes prints and clears the per-kernel device time CUDA recorded
// (JITLLM_CUDA_KERNEL_TIMING=1), per unit over steps units; it prints nothing
// when nothing was recorded. A decode token's are event nodes inside its
// captured graph; a prompt's are an event pair around each launch, since a
// prompt chunk is not captured (scripts/kshim.c with KSHIM_DIRECT=1 takes the
// same of the baseline's prompt).
func printKernelTimes(w io.Writer, ctr *backend.Counters, unit string, steps int) {
	us, cnt := ctr.CUDAKernelTimes()
	if len(us) == 0 {
		return
	}
	// A background tuner's trials are timed apart (backend.TrialPrefix): they
	// ran beside the work, and a cold profile that summed them read the
	// output head's matvec twenty times into one 8B prompt.
	trialUS, trialN := 0.0, 0
	for k, v := range us {
		if strings.HasPrefix(k, backend.TrialPrefix) {
			trialUS, trialN = trialUS+v, trialN+cnt[k]
			delete(us, k)
		}
	}
	if trialN > 0 {
		fmt.Fprintf(w, "cuda kernel timing: %.1f us in %d tuner-trial launches beside the work, not counted below\n", trialUS, trialN)
	}
	names := slices.SortedFunc(maps.Keys(us), func(a, b string) int { return cmp.Compare(us[b], us[a]) })
	tot := 0.0
	for _, k := range names {
		tot += us[k]
	}
	fmt.Fprintf(w, "cuda kernel timing: %.1f us of kernels %s\n", tot/float64(steps), unit)
	rows := 25
	if v, err := strconv.Atoi(os.Getenv("JITLLM_CUDA_KERNEL_ROWS")); err == nil && v > 0 {
		rows = v
	}
	for _, k := range names[:min(rows, len(names))] {
		fmt.Fprintf(w, "  %9.1f us %6.1f  %s\n", us[k]/float64(steps), float64(cnt[k])/float64(steps), k)
	}
}

// perSecond is count over d, refusing a run the clock did not see. Go's clock
// on Windows advances once per timer interrupt, 0.5 to 15.6 ms, so a short run
// can measure zero, and count/0 printed "+Inf tok/s" as if it were a rate.
func perSecond(what string, count int, d time.Duration) (float64, error) {
	if d <= 0 {
		return 0, fmt.Errorf("%s ran in less time than the clock resolves; time more tokens", what)
	}
	return float64(count) / d.Seconds(), nil
}

func rates(v []float64) string {
	s := ""
	for i, x := range v {
		if i > 0 {
			s += " / "
		}
		s += fmt.Sprintf("%.2f", x)
	}
	return s
}

// deviceErr is the tier's last refusal, or "" for a device that has none.
func deviceErr(d nn.LayerDevice) string {
	if g, ok := d.(*gpu.GPU); ok {
		return g.Err()
	}
	return ""
}

// ttftText is -ttft's prompt: prose repeated until it tokenizes to at least p
// tokens, so the time to first token includes tokenizing it, as a request's
// does.
func ttftText(m *model.Model, p int) string {
	const s = "The river rose every spring until the bridges were islands, and the clerk counted barrels of salt on the upper floor. "
	t := s
	for len(m.Vocab.Encode(t, true)) < p {
		t += s
	}
	return t
}

// ttftRun is speed -ttft: a request is text in and one token out. The first is
// the process's -- the container opened, the blocks placed and uploaded, the
// kernels compiled -- and each after it is a fresh session on the loaded
// model's instance, as a server's request is: tokenize, take pages, prefill,
// sample.
func ttftRun(m *model.Model, attach func(int) (*engine.Instance, error), p, decode int, textFile string, reps int, procStart, t00 time.Time,
	tOpen, tDev time.Duration, counters func() *backend.Counters, card func() nn.LayerDevice, together int, lens []int) error {
	text := ttftText(m, p)
	if textFile != "" {
		b, err := os.ReadFile(textFile)
		if err != nil {
			return err
		}
		text = string(b)
	}
	ctx := context.Background()
	pool := engine.NewPool()
	var in *engine.Instance
	defer func() {
		if in != nil {
			pool.Unserve(in)
			in.Close()
		}
	}()
	var tAttach time.Duration
	var compiled, asked int64
	request := func() (time.Duration, int, error) {
		t0 := time.Now()
		ids := m.Vocab.Encode(text, true)
		cold := in == nil
		var a0 int64
		if !cold {
			a0 = composerAsks(in)
		} else {
			st, err := attach(len(ids) + 1 + decode)
			if err != nil {
				return 0, 0, err
			}
			if err := pool.Serve(st, 0); err != nil {
				st.Close()
				return 0, 0, err
			}
			in = st
			tAttach = time.Since(t0)
		}
		// Ready: the blocks are placed, every kernel compiled and the tuners
		// done. What follows, to the first token, must do none of either.
		c0 := counters().Compiles()
		sess, err := pool.NewSession(len(ids) + 1 + decode)
		if err != nil {
			return 0, 0, err
		}
		defer sess.Close()
		var lg []float32
		if err := sess.Run(ctx, engine.PhasePrefill, func(in *engine.Instance) error {
			if lg, err = in.Prefill(ids); err != nil {
				return err
			}
			_, err = in.Sample(nil, lg)
			return err
		}); err != nil {
			return 0, 0, err
		}
		el := time.Since(t0)
		if err := firstTokenHonest(sess, len(ids)); err != nil {
			return 0, 0, err
		}
		if !cold {
			asked = composerAsks(in) - a0
		}
		composeLine(in)
		stepLine(in)
		cardLine(card())
		if cold {
			compiled = counters().Compiles() - c0
			if decode > 0 {
				if err := sess.Run(ctx, engine.PhaseGenerate, func(in *engine.Instance) error {
					return decodeWindows(in, lg, decode, card())
				}); err != nil {
					return 0, 0, err
				}
			}
		}
		return el, len(ids), nil
	}
	el, _, err := request()
	if err != nil {
		return err
	}
	cold := time.Since(t00)
	pprof.StopCPUProfile()
	ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1e3 }
	fmt.Printf("cold: open %.0f ms, devices %.0f ms, attach %.0f ms (placement and upload), prompt %.0f ms\n",
		ms(tOpen), ms(tDev), ms(tAttach), ms(el-tAttach))
	// The two rows vs-llamacpp.sh reads: load is open to ready (the container
	// opened, the devices up, the kernels compiled, the tuners run, the blocks
	// placed and uploaded); ttft (model loaded) is ready to the first token of
	// the process's first prompt, tokenizing excluded as the baseline's
	// prompt row excludes it.
	if err := readyHonest(compiled); err != nil {
		return err
	}
	tStart := t00.Sub(procStart)
	fmt.Printf("load %.1f ms (start %.0f + open %.0f + devices %.0f + attach %.0f)   ttft-loaded %.1f ms (ready to the first token; %d compiles after ready)\n",
		ms(tStart+tOpen+tDev+tAttach), ms(tStart), ms(tOpen), ms(tDev), ms(tAttach), ms(el-tAttach), compiled)
	if together > 0 {
		return ttftTogether(m, pool, in, together, reps, lens, text, card())
	}
	var warm, read, asks []float64
	ntok := 0
	for r := 0; r < reps; r++ {
		b0 := m.Container.PagedBytes()
		el, n, err := request()
		if err != nil {
			return err
		}
		if asked != 0 {
			return fmt.Errorf("speed: a warm request asked the composer %d time(s): it made an instance, not a session", asked)
		}
		warm, ntok = append(warm, float64(el.Microseconds())/1e3), n
		read = append(read, float64(m.Container.PagedBytes()-b0)/(1<<20))
		asks = append(asks, float64(asked))
	}
	slices.Sort(warm)
	fmt.Printf("ttft %d tok   cold %.1f ms (open to the first prompt's token)   warm %s ms (median %.2f, a fresh session)\n",
		ntok, float64(cold.Microseconds())/1e3, rates(warm), warm[len(warm)/2])
	fmt.Printf("ttft warm file reads %s MiB a request\n", rates(read))
	fmt.Printf("ttft warm composer asks %s a request\n", rates(asks))
	return nil
}

// ttftTogether is speed -ttft -sessions: at each prompt length, one request
// and together arriving at once, alternated over reps rounds, through the
// batcher (batchedTTFT), after one untimed round of each at the first length;
// a round's figure for several requests is their mean time to the first
// token.
func ttftTogether(m *model.Model, pool *engine.Pool, in *engine.Instance, together, reps int, lens []int, text string, card nn.LayerDevice) error {
	if reps < 1 {
		return fmt.Errorf("speed: -ttft -sessions times -r rounds, and -r is %d", reps)
	}
	for i, l := range lens {
		var one, all, asks, took []float64
		for r := min(-1+i, 0); r < reps; r++ {
			for _, k := range [2]int{1, together} {
				if r%2 == 1 {
					k = together + 1 - k
				}
				a0, c0 := composerAsks(in), composing(in)
				got, err := batchedTTFT(m, pool, k, l, r, text)
				if err != nil {
					return err
				}
				if r >= 0 {
					asks = append(asks, float64(composerAsks(in)-a0))
					took = append(took, float64((composing(in)-c0).Microseconds())/1e3)
				}
				mean := 0.0
				for _, d := range got {
					mean += float64(d.Microseconds()) / 1e3 / float64(k)
				}
				switch {
				case r < 0:
				case k == 1:
					one = append(one, mean)
				default:
					all = append(all, mean)
				}
			}
		}
		slices.Sort(one)
		slices.Sort(all)
		fmt.Printf("ttft batched %d tok: 1 request %s ms (median %.2f)   %d at once %s ms (median %.2f, their mean)\n",
			l, rates(one), one[len(one)/2], together, rates(all), all[len(all)/2])
		last := ""
		if g, ok := card.(*gpu.GPU); ok {
			last = g.Stats().AskedLast
		}
		// A request is to compose nothing; one that does says so here, with
		// what it cost, rather than hide it in the figure above.
		fmt.Printf("ttft batched %d tok: composer asks %s a timed request, composing %s ms; the card asked last for %s\n",
			l, rates(asks), rates(took), cmp.Or(last, "nothing"))
	}
	return nil
}

// composing is the time the CPU and every device running a block of the
// instance have spent composing so far.
func composing(in *engine.Instance) time.Duration {
	devs := append([]string{nn.CPU}, in.Locations()...)
	slices.Sort(devs)
	var t time.Duration
	for _, dev := range slices.Compact(devs) {
		if dev != "" {
			t += in.Account(dev).Composing
		}
	}
	return t
}

// batchedTTFT is k requests arriving at once on pool's instance, each a
// distinct prompt of n tokens (round names it apart from every other
// round's, so no prefix is shared), admitted and stepped by an
// engine.Batcher as the server's step loop does: each request's time from
// its arrival, tokenized, to its first token.
func batchedTTFT(m *model.Model, pool *engine.Pool, k, n, round int, text string) ([]time.Duration, error) {
	b := engine.NewBatcher(m, pool, k, n+1)
	defer b.Close()
	seqs := make([]*engine.Seq, k)
	for i := range seqs {
		ids := m.Vocab.Encode(fmt.Sprintf("Request %d of round %d. %s", i, round, text), true)
		if len(ids) < n {
			return nil, fmt.Errorf("speed: the prompt holds %d tokens, a batched request wants %d", len(ids), n)
		}
		seqs[i] = &engine.Seq{Prompt: ids[:n], MaxTokens: 1}
	}
	got := make([]time.Duration, k)
	t0 := time.Now()
	for _, s := range seqs {
		b.Submit(s)
	}
	for left := k; left > 0; {
		done, err := b.Step()
		if err != nil {
			return nil, err
		}
		for _, s := range done {
			if s.Err != nil {
				return nil, s.Err
			}
			got[slices.Index(seqs, s)] = time.Since(t0)
			left--
		}
	}
	if st := b.Stats(); st.PromptRows != k*n {
		return nil, fmt.Errorf("speed: %d batched request(s) ran %d prompt rows, not their %d", k, st.PromptRows, k*n)
	}
	return got, nil
}

// firstTokenHonest refuses a request whose clock did not stop at its first
// token: the session has run the prompt's n rows and nothing after them.
func firstTokenHonest(sess *engine.Session, n int) error {
	if sess.Pos() != n || sess.PrefillRows() != n {
		return fmt.Errorf("speed: the request's clock stopped at position %d after %d prompt rows, not at the first token of %d", sess.Pos(), sess.PrefillRows(), n)
	}
	return nil
}

// composerAsks is the forms the CPU and every device running a block of the
// instance have been asked so far.
func composerAsks(in *engine.Instance) int64 {
	devs := append([]string{nn.CPU}, in.Locations()...)
	slices.Sort(devs)
	var n int64
	for _, dev := range slices.Compact(devs) {
		if dev != "" {
			n += in.Account(dev).Asks
		}
	}
	return n
}

// warmHonest refuses a timed prompt that was not the whole prompt computed
// from nothing: a fresh instance at position 0 that ran every row through its
// blocks (none restored from a prefix cache) and handed back the last row's
// logits, which the device must have finished to return.
func warmHonest(st *engine.Instance, n int, logits []float32, vocab int) error {
	switch {
	case st.KVRestored() != 0:
		return fmt.Errorf("speed: the timed prompt restored %d position(s) from a prefix cache", st.KVRestored())
	case st.PrefillRows() != n || st.Pos() != n:
		return fmt.Errorf("speed: the timed prompt ran %d of %d rows and ended at position %d", st.PrefillRows(), n, st.Pos())
	case len(logits) != vocab:
		return fmt.Errorf("speed: the timed prompt returned %d logits, not the %d of a row read back", len(logits), vocab)
	}
	return nil
}

// readyHonest refuses a ready mark that came too early: a kernel compiled
// between ready and the first token would put load work inside the ttft row.
func readyHonest(compiled int64) error {
	if compiled != 0 {
		return fmt.Errorf("speed: %d kernel compile(s) ran after the model was ready", compiled)
	}
	return nil
}

// decodeWindows decodes n tokens greedily from the logits lg of a prompt and
// prints the expert pages the card's page space was sent a token, by window
// of tokens from the first: the prompt's sweep of every block's experts has
// left the space, and decode has yet to take it back. It is a count, not a
// rate.
func decodeWindows(st *engine.Instance, lg []float32, n int, d nn.LayerDevice) error {
	g, ok := d.(*gpu.GPU)
	if !ok {
		return nil
	}
	bounds := []int{16, 64, 256, 1 << 30}
	prev, lo := g.Stats(), 0
	for _, hi := range bounds {
		hi = min(hi, n)
		if hi <= lo {
			continue
		}
		for range hi - lo {
			id, err := st.Sample(nil, lg)
			if err != nil {
				return err
			}
			if lg, err = st.Forward(id); err != nil {
				return err
			}
		}
		now := g.Stats()
		fmt.Printf("decode tokens %d-%d after the prompt: %.1f expert pages sent a token, %.1f held\n", lo, hi-1,
			float64(now.StreamCacheMisses-prev.StreamCacheMisses)/float64(hi-lo),
			float64(now.StreamCacheHits-prev.StreamCacheHits)/float64(hi-lo))
		prev, lo = now, hi
	}
	return nil
}

// cardLine prints what the card's expert page space did for the requests so
// far: the pages a placement filled it with from the saved expert use, and
// the selected experts it held and missed.
func cardLine(d nn.LayerDevice) {
	g, ok := d.(*gpu.GPU)
	if !ok {
		return
	}
	st := g.Stats()
	if st.StreamCacheHits+st.StreamCacheMisses+st.SeededPages > 0 {
		fmt.Printf("expert pages: %d seeded at placement; selected experts %d held, %d missed (%d pages sent from the host)\n",
			st.SeededPages, st.StreamCacheHits, st.StreamCacheMisses, st.HostExpertPages)
	}
}

// stepLine prints, for each device that ran linear blocks' prompt rows, how
// many of those steps ran their rows whole and how many a row at a time, and
// the first form the device refused: a prompt run a row at a time is a
// composed form declined, which a rate alone does not show.
func stepLine(st *engine.Instance) {
	for _, dev := range []string{nn.CPU, "cuda:0"} {
		a := st.Account(dev)
		if a.Steps.Whole > 0 || a.Steps.Stepped > 0 || a.FormErr != nil {
			fmt.Printf("steps %s: linear blocks' prompt steps %d whole, %d a row at a time; first form refused: %v\n",
				dev, a.Steps.Whole, a.Steps.Stepped, a.FormErr)
		}
		for _, d := range a.RowsDeclined {
			fmt.Printf("steps %s: block %d has no form of several rows (%v): %v\n", dev, d.Block, d.Why, d.Err)
		}
	}
}

// composeLine prints where composition went on the CPU and the first card so
// far: the forms asked, their time summed over side-by-side calls, and the
// passes that took most of it.
func composeLine(st *engine.Instance) {
	for _, dev := range []string{nn.CPU, "cuda:0"} {
		a := st.Account(dev)
		if a.Asks == 0 {
			continue
		}
		names := slices.Collect(maps.Keys(a.Passes))
		slices.SortFunc(names, func(x, y string) int { return cmp.Compare(a.Passes[y], a.Passes[x]) })
		var top []string
		for _, n := range names[:min(6, len(names))] {
			top = append(top, fmt.Sprintf("%s %.0f", n, float64(a.Passes[n].Microseconds())/1e3))
		}
		fmt.Printf("compose %s: %d asks, %.0f ms summed (ms: %s)\n", dev, a.Asks,
			float64(a.Composing.Microseconds())/1e3, strings.Join(top, ", "))
	}
}
