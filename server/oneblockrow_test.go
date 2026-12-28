package server

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/filelock"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestOneBlockRow is the row for the device's decline of a block the card
// holds with no prompt chunk's scratch beside it (AGENTS.md RULE 1, RULE 2),
// one model in each of three engines in one process, on the card
// JITLLM_TEST_DEVICES selects (default cuda:0). Another program holds all but
// L bytes of the card at each load, L the middle of the first run of free
// memories, in 2 MiB steps from 128 to 640 MiB, at which the tier before the
// decline (gpu.Config.KeepsRowlessBlock) places a block with its prompts a row
// a call; JITLLM_ONEROW_LEAVE (MiB) names L and the search checks it alone.
// The window is a few MiB wide and moves from card to card. Once the three
// have loaded, the row takes the card down to 8 MiB free, as the embedder's
// card was. A and A' load on the tier before the decline, B on the
// shipping tier, which leaves the block to the CPU.
//
// Each round runs one generate on each arm of a pair, the order alternating,
// greedy, a fresh prefill each (NoMemCache); the A/A pair runs first, and
// JITLLM_ONEROW_PASSES (2) passes of JITLLM_ONEROW_ROUNDS (20) rounds run. A
// row is the median of the per-round B/A ratios of TTFT and of decode tok/s,
// with their IQR, refused above 0.10 (RULE 2). JITLLM_ONEROW_PROMPT (prompt
// tokens, 512) and JITLLM_ONEROW_GEN (generated tokens, 128) set the
// lengths. On a shared box each round takes the measurement lock
// JITLLM_ONEROW_LOCK names and gives it back after, taking it again only
// 15 s later, waits inside the hold for JITLLM_ONEROW_QUIET (a shell command
// that succeeds when the box is quiet) and soaks JITLLM_ONEROW_SOAK seconds
// before its samples; the card's lock is the caller's. Each arm's decode is
// also its bytes a token times its rate, as a fraction of the host's read
// wall (probe.Host), measured after the rounds in this process: both arms
// decode on the host, A with one block on the card.
func TestOneBlockRow(t *testing.T) {
	if os.Getenv("JITLLM_ONEROW") == "" {
		t.Skip("JITLLM_ONEROW is unset: this row measured nothing")
	}
	rounds := envInt("JITLLM_ONEROW_ROUNDS", 20)
	passes := envInt("JITLLM_ONEROW_PASSES", 2)
	promptLen := envInt("JITLLM_ONEROW_PROMPT", 512)
	genLen := envInt("JITLLM_ONEROW_GEN", 128)
	soak := time.Duration(envInt("JITLLM_ONEROW_SOAK", 0)) * time.Second
	lockPath, quiet := os.Getenv("JITLLM_ONEROW_LOCK"), os.Getenv("JITLLM_ONEROW_QUIET")
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	h := &holding{d: otherProgram(t, spec)}
	defer h.d.Close()
	defer h.release(1 << 62)
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	devs := []string{spec, nn.CPU}
	if testdevices.Selected() {
		devs = []string{"auto"}
	}
	keep := func(c *gpu.Config) { c.KeepsRowlessBlock = true }
	blocks := func(lm *LoadedModel) int {
		n := 0
		lm.inst.With(func(in *engine.Instance) { n = in.GPULayers() })
		return n
	}
	open := func(name string, tc func(*gpu.Config)) (*Engine, *LoadedModel) {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, tierConfig: tc})
		if err != nil {
			e.Close()
			t.Fatalf("%s: loading onto %v: %v", name, devs, err)
		}
		return e, lm
	}
	meets := func(l uint64) bool {
		h.release(1 << 62)
		h.leave(l)
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		defer e.Close()
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, tierConfig: keep})
		if err != nil {
			return false
		}
		g := lm.gpuTier()
		return g != nil && blocks(lm) > 0 && g.ChunkRows() == 1
	}
	lo, hi, step := uint64(128<<20), uint64(640<<20), uint64(2<<20)
	if n := envInt("JITLLM_ONEROW_LEAVE", 0); n > 0 {
		lo, hi = uint64(n)<<20, uint64(n)<<20
	}
	var met []uint64
	for l := lo; l <= hi; l += step {
		if meets(l) {
			met = append(met, l)
		} else if len(met) > 0 {
			break
		}
	}
	if len(met) == 0 {
		t.Fatalf("on %s no free memory from %d to %d MiB left the tier before the decline a block with its prompts a row a call: the row measures nothing", spec, lo>>20, hi>>20)
	}
	leave := met[len(met)/2]
	var ea, ec, eb *Engine
	var la, lc, lb *LoadedModel
	for _, arm := range []struct {
		name string
		e    **Engine
		lm   **LoadedModel
		tc   func(*gpu.Config)
	}{{"A", &ea, &la, keep}, {"A'", &ec, &lc, keep}, {"B", &eb, &lb, func(*gpu.Config) {}}} {
		h.release(1 << 62)
		h.leave(leave)
		*arm.e, *arm.lm = open(arm.name, arm.tc)
		defer (*arm.e).Close()
	}
	h.leave(8 << 20)
	nl := la.m.Cfg.NLayer
	rowsOf := func(lm *LoadedModel) int {
		if g := lm.gpuTier(); g != nil {
			return g.ChunkRows()
		}
		return 0
	}
	t.Logf("%s: each arm loaded with %d MiB of the card free, %d MiB free after; blocks on the card A %d, A' %d, B %d of %d; chunk rows A %d, A' %d, B %d",
		spec, leave>>20, h.free()>>20, blocks(la), blocks(lc), blocks(lb), nl, rowsOf(la), rowsOf(lc), rowsOf(lb))
	if blocks(la) == 0 || rowsOf(la) != 1 || blocks(lc) != blocks(la) || rowsOf(lc) != 1 {
		t.Fatalf("A and A' do not both hold the case: the A/A is no control, and the row is refused")
	}
	if blocks(lb) != 0 {
		t.Fatalf("B holds %d block(s) at the free memory A holds its block with no prompt width at: the decline did not run", blocks(lb))
	}

	words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", promptLen)
	ids := la.m.Vocab.Encode(words, true)[:promptLen]
	type sample struct{ ttft, tps float64 }
	gen := func(e *Engine, r int) sample {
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
		return sample{first.Sub(start).Seconds(), float64(n-1) / last.Sub(first).Seconds()}
	}

	const relock = 15 * time.Second
	var released time.Time
	round := func(a, b *Engine, body func()) {
		if lockPath != "" {
			f, err := os.OpenFile(lockPath, os.O_RDWR|os.O_CREATE, 0o644)
			if err != nil {
				t.Fatalf("the measurement lock: %v", err)
			}
			defer f.Close()
			if !released.IsZero() {
				time.Sleep(relock - time.Since(released))
			}
			if err := filelock.Lock(f); err != nil {
				t.Fatalf("the measurement lock: %v", err)
			}
			defer func() { released = time.Now() }()
			defer filelock.Unlock(f)
		}
		for quiet != "" && exec.Command("sh", "-c", quiet).Run() != nil {
			time.Sleep(5 * time.Second)
		}
		for start := time.Now(); time.Since(start) < soak; {
			gen(a, -3)
			gen(b, -3)
		}
		body()
	}

	pair := func(label string, a, b *Engine, la, lb *LoadedModel) (rateA, rateB float64) {
		at, bt := blocks(la), blocks(lb)
		gen(a, -2)
		gen(b, -2)
		var ttft, tps []float64
		var sa, sb []sample
		for r := range rounds {
			var x, y sample
			round(a, b, func() {
				if r%2 == 0 {
					x = gen(a, r)
					y = gen(b, r)
				} else {
					y = gen(b, r)
					x = gen(a, r)
				}
			})
			sa, sb = append(sa, x), append(sb, y)
			ttft = append(ttft, y.ttft/x.ttft)
			tps = append(tps, y.tps/x.tps)
		}
		if blocks(la) != at || blocks(lb) != bt || rowsOf(la) != 1 {
			t.Fatalf("%s: the placements moved during the row: A %d -> %d blocks (chunk rows %d), B %d -> %d", label, at, blocks(la), rowsOf(la), bt, blocks(lb))
		}
		row := func(what string, r []float64, a, b func(sample) float64, unit string) bool {
			med, q1, q3 := ratioMedian(r)
			ma, mb := medianOf(sa, a), medianOf(sb, b)
			ok := med != 0 && (q3-q1)/med <= 0.10
			t.Logf("%s %s B/A %.4f IQR %.4f (IQR/median %.4f%s); A %.4g %s, B %.4g %s; %d rounds, %d prompt tokens, %d generated; blocks on the card A %d, B %d of %d",
				label, what, med, q3-q1, (q3-q1)/med, map[bool]string{true: "", false: ", REFUSED"}[ok], ma, unit, mb, unit, rounds, promptLen, genLen, at, bt, nl)
			return ok
		}
		ok := row("TTFT", ttft, func(s sample) float64 { return s.ttft * 1000 }, func(s sample) float64 { return s.ttft * 1000 }, "ms")
		ok = row("decode", tps, func(s sample) float64 { return s.tps }, func(s sample) float64 { return s.tps }, "tok/s") && ok
		if !ok {
			t.Errorf("%s: a ratio's IQR/median is over 0.10: the row is refused", label)
		}
		return medianOf(sa, func(s sample) float64 { return s.tps }), medianOf(sb, func(s sample) float64 { return s.tps })
	}
	var rates [][2]float64
	for pass := 1; pass <= passes; pass++ {
		pair(fmt.Sprintf("pass %d A/A", pass), ea, ec, la, lc)
		a, b := pair(fmt.Sprintf("pass %d A/B", pass), ea, eb, la, lb)
		rates = append(rates, [2]float64{a, b})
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
				i+1, name, perTok/1e9, r[j], gbs, 100*gbs/(hd.Bandwidth/1e9), hd.Bandwidth/1e9, []int{blocks(la), blocks(lb)}[j], nl)
		}
	}
}
