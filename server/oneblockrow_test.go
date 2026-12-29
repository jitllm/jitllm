package server

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestOneBlockRow is the row for the device's decline of a block the card
// holds with no prompt chunk's scratch beside it (AGENTS.md RULE 1, RULE 2),
// one model in each of three engines in one process, on the card
// JITLLM_TEST_DEVICES selects (default cuda:0). Each arm loads on a free
// card with block 27 placed on it and the rest and the head on the CPU, and
// the tier finds no room for a prompt width (gpu.Config.NoPromptWidth): the
// case on any card. JITLLM_ONEROW_LEAVE (MiB) loads each arm instead with
// another program holding all but that much of the card, as the embedder's
// was; a full card meets the case only in a window of a few MiB that one
// card has and the next lacks. Once the three have loaded and run a first
// generate each on the room the loads left, every generate starts on the
// card with 64 MiB free, or as little as another program's buffers take it
// to: room for the history a generate writes beside the block (about 10
// MiB), so no arm sends its block home mid-row and the case holds whatever
// the card. A and A' load on the
// tier before the decline (gpu.Config.KeepsRowlessBlock), B on the shipping
// tier: B's prompts run the block on the CPU, and its generation instance
// (makeGenInstance) holds the block on the card for decode.
//
// Each round runs the A/A pair and then the A/B pair: one generate on each
// arm of the pair, the order alternating, greedy, a fresh prefill each
// (NoMemCache). JITLLM_ONEROW_PASSES (2) passes of JITLLM_ONEROW_ROUNDS (20)
// rounds run. A row is the median of the per-round ratios of TTFT and of
// decode tok/s, with their IQR, refused above 0.10 (RULE 2).
// JITLLM_ONEROW_PROMPT (prompt tokens, 512) and JITLLM_ONEROW_GEN (generated
// tokens, 128) set the lengths.
//
// A second cell runs in the same rounds: JITLLM_ONEROW_MIXED (4) sessions
// on each arm arriving JITLLM_ONEROW_STAGGER (1000) ms apart, so a later
// session's prompt chunks step beside the earlier ones' decode rows, which
// on B is a step leasing both its instances. Its TTFT is the sessions' mean
// from each one's arrival, its decode their mean tokens after the first
// over the time from first to last, and its throughput every token over
// the run's wall. 0 sessions leaves the cell out. On a shared box each round takes the
// measurement lock JITLLM_ONEROW_LOCK names once for all its samples and
// gives it back after, taking it again only 15 s later. Inside the hold it
// asks JITLLM_ONEROW_QUIET (a shell command that succeeds when the box is
// quiet) once, giving the lock back and asking again a minute later while the
// box is busy (rowLock), and soaks JITLLM_ONEROW_SOAK seconds before its
// samples; the card's lock is the caller's. On a box where every process
// doing work on the measured cores must hold the lock, a round is its own
// process, run inside it: JITLLM_ONEROW_ROUND names its round (1-based),
// which sets the pair's order and the prompt, and a runner outside gathers
// the rounds' ratios. Each arm's decode is
// also its bytes a token times its rate, as a fraction of the host's read
// wall (probe.Host), measured after the rounds in this process: both arms
// decode on the host with one block on the card.
func TestOneBlockRow(t *testing.T) {
	if os.Getenv("JITLLM_ONEROW") == "" {
		t.Skip("JITLLM_ONEROW is unset: this row measured nothing")
	}
	rounds := envInt("JITLLM_ONEROW_ROUNDS", 20)
	first := envInt("JITLLM_ONEROW_ROUND", 1) - 1
	passes := envInt("JITLLM_ONEROW_PASSES", 2)
	promptLen := envInt("JITLLM_ONEROW_PROMPT", 512)
	genLen := envInt("JITLLM_ONEROW_GEN", 128)
	soak := time.Duration(envInt("JITLLM_ONEROW_SOAK", 0)) * time.Second
	mixed := envInt("JITLLM_ONEROW_MIXED", 4)
	stagger := time.Duration(envInt("JITLLM_ONEROW_STAGGER", 1000)) * time.Millisecond
	lockPath, quiet := os.Getenv("JITLLM_ONEROW_LOCK"), os.Getenv("JITLLM_ONEROW_QUIET")
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	h := &holding{d: otherProgram(t, spec)}
	defer h.d.Close()
	defer h.release(1 << 62)
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	devs := []string{spec, nn.CPU}
	keep := func(c *gpu.Config) { c.KeepsRowlessBlock = true }
	ship := func(*gpu.Config) {}
	blocks := func(lm *LoadedModel) int {
		n := 0
		lm.inst.With(func(in *engine.Instance) { n = in.GPULayers() })
		return n
	}
	genBlocks := func(lm *LoadedModel) int {
		n := 0
		if lm.gen != nil {
			lm.gen.With(func(in *engine.Instance) { n = in.GPULayers() })
		}
		return n
	}
	place := ""
	open := func(name string, tc func(*gpu.Config)) (*Engine, *LoadedModel, error) {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, Placement: place, tierConfig: tc})
		if err != nil {
			e.Close()
			return nil, nil, fmt.Errorf("%s: loading onto %v: %w", name, devs, err)
		}
		return e, lm, nil
	}
	leave := uint64(envInt("JITLLM_ONEROW_LEAVE", 0)) << 20
	setup := fmt.Sprintf("the card %d MiB free at each load", leave>>20)
	if leave == 0 {
		// A free card, block 27 placed on it and the rest and the head on
		// the CPU, no prompt width found room: the case a full card meets
		// only in a window of a few MiB that one card has and the next lacks.
		// The rest and the head are pinned to the CPU: unpinned, an arm's
		// later offer placed block 0 in the room another arm's step gave
		// back, and the arms no longer held the case.
		place = "27=" + spec + ",*=cpu!,head=cpu!"
		keep = func(c *gpu.Config) { c.KeepsRowlessBlock, c.NoPromptWidth = true, true }
		ship = func(c *gpu.Config) { c.NoPromptWidth = true }
		setup = "a free card at each load, block 27 placed on it, no prompt width found room (gpu.Config.NoPromptWidth)"
	}
	var ea, ec, eb *Engine
	var la, lc, lb *LoadedModel
	type load struct {
		name string
		e    **Engine
		lm   **LoadedModel
		tc   func(*gpu.Config)
	}
	for _, arm := range []load{{"A", &ea, &la, keep}, {"A'", &ec, &lc, keep}, {"B", &eb, &lb, ship}} {
		h.release(1 << 62)
		if leave > 0 {
			h.leave(leave)
		}
		rss, at := residentKiB(), time.Now()
		e, lm, err := open(arm.name, arm.tc)
		if err != nil {
			t.Fatal(err)
		}
		took := time.Since(at)
		var gs, gss uint64
		if lm.gen != nil {
			gs, gss = lm.gen.ScratchBytes(), lm.gen.StepScratchBytes()
		}
		t.Logf("load %s: %.2f s, the process's resident memory %+d MiB; host scratch %d KiB and step scratch %d KiB, its generation instance's %d and %d KiB",
			arm.name, took.Seconds(), (residentKiB()-rss)>>10, lm.inst.ScratchBytes()>>10, lm.inst.StepScratchBytes()>>10, gs>>10, gss>>10)
		*arm.e, *arm.lm = e, lm
		defer e.Close()
	}
	// Each generate starts on a card with settleFree free: the arms share
	// the card, and a step that kept a few MiB more, or gave some back,
	// would otherwise leave the next arm a different card. A card can
	// report more free than one buffer of it takes, so the holder takes
	// what it can in halving pieces. The first generate on each arm runs on
	// the room the loads left (cold): what an arm allocates at its first
	// generate is held before the card is taken down.
	const settleFree = 64 << 20
	cold := true
	settle := func() {
		if cold {
			return
		}
		if f := h.free(); f < settleFree {
			h.release(settleFree - f)
		}
		for i, f := 0, h.free(); f > settleFree && i < 64; i, f = i+1, h.free() {
			n := f - settleFree
			for n >= 1<<20 && !h.take(n) {
				n /= 2
			}
			if n < 1<<20 {
				break
			}
		}
	}
	nl := la.m.Cfg.NLayer
	rowsOf := func(lm *LoadedModel) int {
		if g := lm.gpuTier(); g != nil {
			return g.ChunkRows()
		}
		return 0
	}
	t.Logf("%s: %s, %d MiB free after; blocks on the card A %d, A' %d, B %d of %d; chunk rows A %d, A' %d, B %d; B generates with %d",
		spec, setup, h.free()>>20, blocks(la), blocks(lc), blocks(lb), nl, rowsOf(la), rowsOf(lc), rowsOf(lb), genBlocks(lb))
	if blocks(la) == 0 || rowsOf(la) != 1 || blocks(lc) != blocks(la) || rowsOf(lc) != 1 {
		t.Fatalf("A and A' do not both hold the case: the A/A is no control, and the row is refused")
	}
	if blocks(lb) != 0 {
		t.Fatalf("B holds %d block(s) at the free memory A holds its block with no prompt width at: the decline did not run", blocks(lb))
	}
	if genBlocks(lb) != blocks(la) || rowsOf(lb) == 1 {
		t.Fatalf("B's generation instance holds %d block(s) on the card where A holds %d, at chunk rows %d: the split did not run", genBlocks(lb), blocks(la), rowsOf(lb))
	}

	words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", promptLen)
	ids := la.m.Vocab.Encode(words, true)[:promptLen]
	// moves is an arm's blocks on the card, its chunk rows, and how often
	// its instance moved a block off the card and offered one back, read
	// after every generate: an arm whose placement moved is no longer the
	// case the row measures, and the failure names the generate that moved
	// it.
	type moves struct{ blocks, gen, rows, relocated, reoffered int }
	movesOf := func(lm *LoadedModel) moves {
		m := moves{blocks: blocks(lm), gen: genBlocks(lm), rows: rowsOf(lm)}
		lm.inst.With(func(in *engine.Instance) { m.relocated, m.reoffered = in.Relocations(), in.Reoffers() })
		return m
	}
	arms := []*LoadedModel{la, lc, lb}
	engines, names := []*Engine{ea, ec, eb}, []string{"A", "A'", "B"}
	var placed [3]moves
	for i, lm := range arms {
		placed[i] = movesOf(lm)
	}
	stillPlaced := func(when string) {
		for i, lm := range arms {
			if now := movesOf(lm); now.blocks != placed[i].blocks || now.gen != placed[i].gen || now.rows != placed[i].rows {
				t.Fatalf("%s: %s's placement moved: %+v at the load, %+v now; the card has %d MiB free", when, names[i], placed[i], now, h.free()>>20)
			}
		}
	}
	type sample struct{ ttft, tps, thru float64 }
	trace := os.Getenv("JITLLM_ONEROW_TRACE") != ""
	gen := func(e *Engine, r int) sample {
		settle()
		before := h.free()
		p := slices.Clone(ids)
		p[1] = int32(1000 + r)
		var first, last time.Time
		n := 0
		start := time.Now()
		err := e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
			MaxTokens: genLen, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				if n == 0 {
					first = time.Now()
				}
				last = time.Now()
				n++
			}
			return nil
		})
		if err != nil || n != genLen {
			t.Fatalf("a generate: %v, %d of %d tokens", err, n, genLen)
		}
		if trace {
			t.Logf("%s's generate of prompt %d: the card %d MiB free before, %d after; A %+v, A' %+v, B %+v",
				names[slices.Index(engines, e)], 1000+r, before>>20, h.free()>>20, movesOf(la), movesOf(lc), movesOf(lb))
		}
		stillPlaced(fmt.Sprintf("after %s's generate of prompt %d", names[slices.Index(engines, e)], 1000+r))
		return sample{first.Sub(start).Seconds(), float64(n-1) / last.Sub(first).Seconds(), 0}
	}
	genMixed := func(e *Engine, r int) sample {
		settle()
		var wg sync.WaitGroup
		ttft, tps := make([]float64, mixed), make([]float64, mixed)
		errs := make([]error, mixed)
		var mu sync.Mutex
		var end time.Time
		start := time.Now()
		for i := range mixed {
			wg.Add(1)
			go func() {
				defer wg.Done()
				time.Sleep(time.Until(start.Add(time.Duration(i) * stagger)))
				p := slices.Clone(ids)
				p[1], p[2] = int32(1000+r), int32(2000+i)
				var first, last time.Time
				n := 0
				at := time.Now()
				errs[i] = e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
					MaxTokens: genLen, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
					if ev.Kind == EventToken && ev.Token.ID >= 0 {
						now := time.Now()
						if n == 0 {
							first = now
						}
						last = now
						n++
					}
					return nil
				})
				if errs[i] == nil && n != genLen {
					errs[i] = fmt.Errorf("%d of %d tokens", n, genLen)
				}
				if n > 1 {
					ttft[i], tps[i] = first.Sub(at).Seconds(), float64(n-1)/last.Sub(first).Seconds()
				}
				mu.Lock()
				if last.After(end) {
					end = last
				}
				mu.Unlock()
			}()
		}
		wg.Wait()
		for i, err := range errs {
			if err != nil {
				t.Fatalf("session %d of %d of a staggered run: %v", i, mixed, err)
			}
		}
		stillPlaced(fmt.Sprintf("after %s's staggered run of prompt %d", names[slices.Index(engines, e)], 1000+r))
		var tt, tp float64
		for i := range mixed {
			tt, tp = tt+ttft[i], tp+tps[i]
		}
		return sample{tt / float64(mixed), tp / float64(mixed), float64(mixed*genLen) / end.Sub(start).Seconds()}
	}

	for _, e := range engines {
		gen(e, -4)
	}
	cold = false
	settle()
	t.Logf("after a first generate on each arm, the card taken down to %d MiB free", h.free()>>20)

	lk := &rowLock{path: lockPath, quiet: quiet}
	round := func(body func(waited time.Duration)) {
		waited, release := lk.take(t)
		defer release()
		for start := time.Now(); time.Since(start) < soak; {
			gen(ea, -3)
			gen(ec, -3)
			gen(eb, -3)
		}
		body(waited)
	}

	type series struct {
		label  string
		a, b   *Engine
		la, lb *LoadedModel
		at, bt int
		sa, sb []sample
		ttft   []float64
		tps    []float64
		thru   []float64
		run    func(*Engine, int) sample
	}
	report := func(s *series) {
		row := func(what string, r []float64, f func(sample) float64, unit string) bool {
			med, q1, q3 := ratioMedian(r)
			ok := med != 0 && (q3-q1)/med <= 0.10
			t.Logf("%s %s B/A %.4f IQR %.4f (IQR/median %.4f%s); A %.4g %s, B %.4g %s; %d rounds, %d prompt tokens, %d generated; blocks on the card A %d, B %d of %d; B generates with %d",
				s.label, what, med, q3-q1, (q3-q1)/med, map[bool]string{true: "", false: ", REFUSED"}[ok], medianOf(s.sa, f), unit, medianOf(s.sb, f), unit, rounds, promptLen, genLen, s.at, s.bt, nl, genBlocks(lb))
			return ok
		}
		ok := row("TTFT", s.ttft, func(v sample) float64 { return v.ttft * 1000 }, "ms")
		ok = row("decode", s.tps, func(v sample) float64 { return v.tps }, "tok/s") && ok
		if len(s.thru) > 0 {
			ok = row("throughput", s.thru, func(v sample) float64 { return v.thru }, "tok/s") && ok
		}
		if !ok {
			t.Errorf("%s: a ratio's IQR/median is over 0.10: the row is refused", s.label)
		}
	}
	var rates [][2]float64
	for pass := 1; pass <= passes; pass++ {
		aa := &series{label: fmt.Sprintf("pass %d A/A", pass), a: ea, b: ec, la: la, lb: lc, run: gen}
		ab := &series{label: fmt.Sprintf("pass %d A/B", pass), a: ea, b: eb, la: la, lb: lb, run: gen}
		ss := []*series{aa, ab}
		if mixed > 0 {
			cell := fmt.Sprintf(", %d sessions staggered %d ms", mixed, stagger.Milliseconds())
			ss = append(ss, &series{label: aa.label + cell, a: ea, b: ec, la: la, lb: lc, run: genMixed},
				&series{label: ab.label + cell, a: ea, b: eb, la: la, lb: lb, run: genMixed})
		}
		for _, s := range ss {
			s.at, s.bt = blocks(s.la), blocks(s.lb)
			s.run(s.a, -2)
			s.run(s.b, -2)
		}
		for r := first; r < first+rounds; r++ {
			round(func(waited time.Duration) {
				held := time.Now()
				for _, s := range ss {
					var x, y sample
					if r%2 == 0 {
						x = s.run(s.a, r)
						y = s.run(s.b, r)
					} else {
						y = s.run(s.b, r)
						x = s.run(s.a, r)
					}
					s.sa, s.sb = append(s.sa, x), append(s.sb, y)
					s.ttft = append(s.ttft, y.ttft/x.ttft)
					s.tps = append(s.tps, y.tps/x.tps)
					if x.thru > 0 {
						s.thru = append(s.thru, y.thru/x.thru)
					}
				}
				t.Logf("pass %d round %d of %d: %s waiting for the lock and the quiet cores, %s of samples; the card %d MiB free", pass, r+1, first+rounds, waited.Round(time.Second), time.Since(held).Round(time.Second), h.free()>>20)
			})
		}
		for _, s := range ss {
			report(s)
		}
		rates = append(rates, [2]float64{medianOf(ab.sa, func(v sample) float64 { return v.tps }), medianOf(ab.sb, func(v sample) float64 { return v.tps })})
	}

	hd, err := probe.Host()
	if err != nil {
		t.Fatalf("the host's read wall: %v", err)
	}
	perTok := float64(la.m.BytesPerToken())
	for i, r := range rates {
		for j, name := range []string{"A", "B"} {
			gbs := perTok * r[j] / 1e9
			t.Logf("pass %d %s: %.4f GB/token x %.2f tok/s = %.2f GB/s = %.1f%% of the %.2f GB/s host read wall (probe.Host), %d of %d blocks on the card",
				i+1, name, perTok/1e9, r[j], gbs, 100*gbs/(hd.Bandwidth/1e9), hd.Bandwidth/1e9, []int{blocks(la), genBlocks(lb)}[j], nl)
		}
	}
}

// residentKiB is the process's resident memory (VmRSS), 0 where
// /proc/self/status does not say.
func residentKiB() int64 {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for _, ln := range strings.Split(string(b), "\n") {
		if f := strings.Fields(ln); len(f) > 1 && f[0] == "VmRSS:" {
			n, _ := strconv.ParseInt(f[1], 10, 64)
			return n
		}
	}
	return 0
}
