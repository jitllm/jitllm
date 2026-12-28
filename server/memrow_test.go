package server

import (
	"context"
	"os"
	"os/exec"
	"slices"
	"strconv"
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

// TestMemoryWatchRow takes the memory watch's rows (AGENTS.md RULE 1, RULE 2),
// on the card JITLLM_TEST_DEVICES selects (default cuda:0), one model in each
// of three engines in one process:
//
//   - JITLLM_MEMROW=freed: the engines load while another program holds all
//     but 400 MiB of the card, so every block runs on the CPU; the program
//     then frees 2.5 GiB and keeps it free. The watched engine (the default
//     policy, the default 30 s window, the real clock) is the B arm, an
//     unwatched one (NoMemoryWatch) the A arm. On CUDA three engines leave
//     the card too little for a third context, and an auto load opens none
//     (gpu.ErrNoRoom): B's card is the policy's reopen.
//   - JITLLM_MEMROW=idle: the engines load on a card with room, every block
//     on it, and nothing moves: the watch reads the card every second in B
//     and not at all in A.
//
// The A/A control is A against the third engine, unwatched too and placed as
// A is. Each round runs the A/A pair and then the A/B pair: one generate on
// each arm of the pair, the order alternating, greedy, a fresh prefill each
// (NoMemCache); the row is the median of the per-round ratios of TTFT and of
// decode tok/s, with their IQR, refused above 0.10 (RULE 2).
// JITLLM_MEMROW_ROUNDS (default 20), JITLLM_MEMROW_PROMPT (prompt tokens,
// 512) and JITLLM_MEMROW_GEN (generated tokens, 128) set the lengths, which
// the row names. On a shared box each round takes the measurement lock
// JITLLM_MEMROW_LOCK names once for all its samples and gives it back after,
// taking it again only 15 s later, waits inside the hold for
// JITLLM_MEMROW_QUIET (a shell command that succeeds when the box is quiet)
// and soaks JITLLM_MEMROW_SOAK seconds before its samples; the card's lock is
// the caller's, held for the whole row. Each arm's decode is also its bytes a
// token times its rate, as a fraction of the read wall of where its blocks
// run, measured after the rounds in this process: the card's
// (probe.ReadRate), or the host's (probe.Host) for an arm on the CPU.
func TestMemoryWatchRow(t *testing.T) {
	kind := os.Getenv("JITLLM_MEMROW")
	if kind != "freed" && kind != "idle" {
		t.Skip("JITLLM_MEMROW is neither freed nor idle: this row measured nothing")
	}
	rounds := envInt("JITLLM_MEMROW_ROUNDS", 20)
	promptLen := envInt("JITLLM_MEMROW_PROMPT", 512)
	genLen := envInt("JITLLM_MEMROW_GEN", 128)
	soak := time.Duration(envInt("JITLLM_MEMROW_SOAK", 0)) * time.Second
	lockPath, quiet := os.Getenv("JITLLM_MEMROW_LOCK"), os.Getenv("JITLLM_MEMROW_QUIET")
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	other := otherProgram(t, spec)
	defer other.Close()
	h := &holding{d: other}
	defer h.release(1 << 62)
	const leave = 400 << 20
	if kind == "freed" {
		h.leave(leave)
	}
	devs := []string{spec, nn.CPU}
	if testdevices.Selected() {
		devs = []string{"auto"}
	}
	open := func(name string, watched bool) (*Engine, *LoadedModel) {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoMemoryWatch: !watched}))
		t.Cleanup(e.Close)
		lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m", DeviceIDs: devs})
		if err != nil {
			t.Fatalf("%s: loading onto %v: %v", name, devs, err)
		}
		return e, lm
	}
	ea, la := open("A", false)
	ec, lc := open("A'", false)
	eb, lb := open("B", true)
	nl := la.m.Cfg.NLayer
	t.Logf("%s, %s: loaded with %d MiB of the card free; blocks on the card A %d, A' %d, B %d of %d",
		kind, spec, h.free()>>20, instBlocks(la), instBlocks(lc), instBlocks(lb), nl)
	if instBlocks(la) != instBlocks(lc) {
		t.Errorf("A and A' placed %d and %d blocks on the card: the A/A is no control, and the row is refused", instBlocks(la), instBlocks(lc))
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

	if kind == "freed" {
		h.release(eagerFreed)
		start := time.Now()
		for instBlocks(lb) != nl {
			if time.Since(start) > 3*DefaultMemoryWindow {
				last, cnt := eb.Memory()
				var rooms []gpu.Room
				if g := lb.gpuTier(); g != nil {
					rooms = g.Rooms()
				}
				t.Fatalf("B: %d of %d blocks on the card %v after the program freed %d MiB; watch %+v; its last reading %+v, room %d MiB; its tier's rooms %+v (no device: %q)",
					instBlocks(lb), nl, time.Since(start).Round(time.Second), eagerFreed>>20, cnt, last.Cards, roomOf(last)>>20, rooms, why(lb))
			}
			gen(eb, -1)
		}
		t.Logf("B: every block on the card %v after the program freed %d MiB, the projection on it %v; A %d, A' %d",
			time.Since(start).Round(time.Second), eagerFreed>>20, headOn(lb), instBlocks(la), instBlocks(lc))
	}

	// A round holds the measurement lock (JITLLM_MEMROW_LOCK) once for both
	// pairs, released between rounds so a row elsewhere on the box takes its
	// turn, and taken again only 15 s after: a release wakes every waiter, and
	// one that locks at once wins nearly every race. Inside the hold it waits
	// for the box to be quiet (JITLLM_MEMROW_QUIET, a command that succeeds
	// when it is) and soaks every arm (JITLLM_MEMROW_SOAK seconds) before the
	// round's samples.
	const relock = 15 * time.Second
	var released time.Time
	round := func(body func(waited time.Duration)) {
		start := time.Now()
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
		waited := time.Since(start)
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
	}
	aa := &series{label: "A/A", a: ea, b: ec, la: la, lb: lc}
	ab := &series{label: "A/B", a: ea, b: eb, la: la, lb: lb}
	ss := []*series{aa, ab}
	for _, s := range ss {
		s.at, s.bt = instBlocks(s.la), instBlocks(s.lb)
		gen(s.a, -2)
		gen(s.b, -2)
	}
	for r := range rounds {
		round(func(waited time.Duration) {
			held := time.Now()
			for _, s := range ss {
				var x, y sample
				if r%2 == 0 {
					x = gen(s.a, r)
					y = gen(s.b, r)
				} else {
					y = gen(s.b, r)
					x = gen(s.a, r)
				}
				s.sa, s.sb = append(s.sa, x), append(s.sb, y)
				s.ttft = append(s.ttft, y.ttft/x.ttft)
				s.tps = append(s.tps, y.tps/x.tps)
			}
			t.Logf("round %d of %d: %s waiting for the lock and the quiet cores, %s of samples", r+1, rounds, waited.Round(time.Second), time.Since(held).Round(time.Second))
		})
	}
	for _, s := range ss {
		if instBlocks(s.la) != s.at || instBlocks(s.lb) != s.bt {
			t.Fatalf("%s: the placements moved during the row: A %d -> %d, B %d -> %d", s.label, s.at, instBlocks(s.la), s.bt, instBlocks(s.lb))
		}
		row := func(what string, r []float64, f func(sample) float64, unit string) bool {
			med, q1, q3 := ratioMedian(r)
			ok := med != 0 && (q3-q1)/med <= 0.10
			t.Logf("%s %s B/A %.4f IQR %.4f (IQR/median %.4f%s); A %.4g %s, B %.4g %s; %d rounds, %d prompt tokens, %d generated; blocks on the card A %d, B %d of %d",
				s.label, what, med, q3-q1, (q3-q1)/med, map[bool]string{true: "", false: ", REFUSED"}[ok], medianOf(s.sa, f), unit, medianOf(s.sb, f), unit, rounds, promptLen, genLen, s.at, s.bt, nl)
			return ok
		}
		ok := row("TTFT", s.ttft, func(v sample) float64 { return v.ttft * 1000 }, "ms")
		ok = row("decode", s.tps, func(v sample) float64 { return v.tps }, "tok/s") && ok
		if !ok {
			t.Errorf("%s: a ratio's IQR/median is over 0.10: the row is refused", s.label)
		}
	}
	rateA, rateB := medianOf(ab.sa, func(v sample) float64 { return v.tps }), medianOf(ab.sb, func(v sample) float64 { return v.tps })
	_, cnt := eb.Memory()
	t.Logf("B's watch: %+v", cnt)

	cardWall, err := probe.ReadRate(other, 512<<20, 21)
	if err != nil {
		t.Fatalf("the card's read wall: %v", err)
	}
	perTok := float64(la.m.BytesPerToken())
	arm := func(name string, lm *LoadedModel, rate float64) {
		wall, where := cardWall, spec+" read wall (probe.ReadRate)"
		if instBlocks(lm) == 0 {
			hd, err := probe.Host()
			if err != nil {
				t.Fatalf("the host's read wall: %v", err)
			}
			wall, where = hd.Bandwidth, "host read wall (probe.Host)"
		} else if instBlocks(lm) != nl {
			where += ", " + strconv.Itoa(instBlocks(lm)) + " of " + strconv.Itoa(nl) + " blocks on the card"
		}
		gbs := perTok * rate / 1e9
		t.Logf("%s: %.4f GB/token x %.2f tok/s = %.2f GB/s = %.1f%% of the %.2f GB/s %s", name, perTok/1e9, rate, gbs, 100*gbs/(wall/1e9), wall/1e9, where)
	}
	arm("A", la, rateA)
	arm("B", lb, rateB)
}

// roomOf is the room of the first card a reading holds, 0 for none.
func roomOf(c MemoryChange) uint64 {
	if len(c.Cards) == 0 {
		return 0
	}
	return c.Cards[0].Room()
}
