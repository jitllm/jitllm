package server

import (
	"cmp"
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

// TestSeatRow is one round of the row that weighs two ways for the card to
// rebuild the placement its load reached (AGENTS.md RULE 1, RULE 2): four
// engines in one process, each Qwen3-0.6B Q8_0 under JITLLM_SEATROW_MIB (512)
// on the card JITLLM_SEATROW_DEVICE (cuda:0) selects, the CPU beside it,
// loaded for JITLLM_SEATROW_SESSIONS+1 (17) sessions with the memory watch
// on. 0 and 0' run the tier before either (gpu.Config.HeadTakesSeats and
// ReclaimAsksEverySeat), A the projection keeping its blocks' seat room
// (ReclaimAsksEverySeat alone: fix/head-keeps-seats's tier), B a reclaim
// asking pages for the sessions holding history (HeadTakesSeats alone:
// fix/reclaim-attached-seats's tier). A round is its own process (the
// harness runs it inside the measurement lock); JITLLM_SEATROW_ROUND
// (1-based) sets the arms' order, through a balanced Latin square of four,
// and the prompts.
//
// Each arm first runs one generate and settles: no request running and its
// blocks unchanged for 35 s (past the watch's 30 s period), or none owed,
// at most JITLLM_SEATROW_SETTLE (120) s. Then three phases, each arm in the round's order:
//   - load: one session, JITLLM_SEATROW_REPS (3) generates, each after a
//     settle, of a JITLLM_SEATROW_PROMPT (512) token prompt and
//     JITLLM_SEATROW_GEN (128) greedy tokens: TTFT and decode tok/s, the
//     median of the reps;
//   - burst: JITLLM_SEATROW_SESSIONS generates at once, JITLLM_SEATROW_BURSTGEN
//     (64) tokens each: the mean TTFT, every token over the burst's wall,
//     and the blocks moved off the card and back during it;
//   - settled: after the burst's settle, the load phase again.
//
// Each phase's ratios 0'/0 (the self-control), A/0 and B/0 are logged; a runner
// gathers the rounds' (rowagg.py). Decode is also its bytes a token times
// its rate, as a fraction of the host's read wall (probe.Host), measured
// after the phases.
func TestSeatRow(t *testing.T) {
	if os.Getenv("JITLLM_SEATROW") == "" {
		t.Skip("JITLLM_SEATROW is unset: this row measured nothing")
	}
	r := envInt("JITLLM_SEATROW_ROUND", 1) - 1
	mib := envInt("JITLLM_SEATROW_MIB", 512)
	n := envInt("JITLLM_SEATROW_SESSIONS", 16)
	promptLen := envInt("JITLLM_SEATROW_PROMPT", 512)
	genLen := envInt("JITLLM_SEATROW_GEN", 128)
	burstGen := envInt("JITLLM_SEATROW_BURSTGEN", 64)
	reps := envInt("JITLLM_SEATROW_REPS", 3)
	settleMax := time.Duration(envInt("JITLLM_SEATROW_SETTLE", 120)) * time.Second
	spec := testdevices.Like(t, cmp.Or(os.Getenv("JITLLM_SEATROW_DEVICE"), "cuda:0"))
	card := spec + "=" + strconv.Itoa(mib<<20)

	type arm struct {
		name string
		e    *Engine
		lm   *LoadedModel
	}
	open := func(name string, tc func(*gpu.Config)) arm {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m",
			DeviceIDs: []string{card, nn.CPU}, Sessions: n + 1, tierConfig: tc})
		if err != nil {
			e.Close()
			t.Fatalf("%s: %v", name, err)
		}
		return arm{name, e, lm}
	}
	before := func(c *gpu.Config) { c.HeadTakesSeats, c.ReclaimAsksEverySeat = true, true }
	arms := [4]arm{open("0", before), open("0'", before),
		open("A", func(c *gpu.Config) { c.ReclaimAsksEverySeat = true }),
		open("B", func(c *gpu.Config) { c.HeadTakesSeats = true })}
	for _, x := range arms {
		defer x.e.Close()
	}
	nl := arms[0].lm.m.Cfg.NLayer
	loaded := [4]int{}
	for j, x := range arms {
		loaded[j] = instBlocks(x.lm)
	}
	t.Logf("seatrow round %d at the load: blocks on the card 0 %d, 0' %d, A %d, B %d of %d; %s, %d sessions",
		r+1, loaded[0], loaded[1], loaded[2], loaded[3], nl, card, n+1)

	words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 512)
	ids := arms[0].lm.m.Vocab.Encode(words, true)[:promptLen]
	type sample struct{ ttft, tps float64 }
	// gen runs one generate of max tokens, its prompt marked by i and tag so
	// no two share one.
	gen := func(x arm, i, tag, max int) (ttft float64, first, last time.Time, got int) {
		p := slices.Clone(ids)
		p[1], p[2] = int32(1000+i), int32(3000+tag)
		start := time.Now()
		err := x.e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
			MaxTokens: max, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				if got == 0 {
					first = time.Now()
				}
				last = time.Now()
				got++
			}
			return nil
		})
		if err != nil {
			t.Fatalf("%s: generate: %v", x.name, err)
		}
		return first.Sub(start).Seconds(), first, last, got
	}
	moves := func(x arm) (off, back int) {
		x.lm.inst.With(func(in *engine.Instance) { off, back = in.Relocations(), in.Reclaims()+in.Reoffers() })
		return
	}
	// settle waits for x's memory watch: no request running and its blocks
	// unchanged for 35 s, or none owed.
	settle := func(x arm) (int, time.Duration) {
		start := time.Now()
		last, stable := instBlocks(x.lm), time.Now()
		for time.Since(start) < settleMax {
			time.Sleep(500 * time.Millisecond)
			if now := instBlocks(x.lm); now != last {
				last, stable = now, time.Now()
			}
			if !x.e.generating(x.lm) && (x.lm.owes() == 0 || time.Since(stable) >= 35*time.Second) {
				break
			}
		}
		return last, time.Since(start)
	}
	tag := r * 1000
	one := func(x arm) (sample, string) {
		var tt, tp []float64
		var each strings.Builder
		for k := range reps {
			b, _ := settle(x)
			tag++
			ttft, first, last, got := gen(x, 0, tag, genLen)
			tt, tp = append(tt, ttft), append(tp, float64(got-1)/last.Sub(first).Seconds())
			fmt.Fprintf(&each, " %.1fms/%.1f (%d blocks)", ttft*1e3, tp[k], b)
		}
		slices.Sort(tt)
		slices.Sort(tp)
		return sample{tt[len(tt)/2], tp[len(tp)/2]}, each.String()
	}
	burst := func(x arm) sample {
		tag++
		var wg sync.WaitGroup
		ttft := make([]float64, n)
		lasts := make([]time.Time, n)
		start := time.Now()
		for i := range n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				ttft[i], _, lasts[i], _ = gen(x, i, tag, burstGen)
			}()
		}
		wg.Wait()
		var sum float64
		last := start
		for i := range n {
			sum += ttft[i]
			if lasts[i].After(last) {
				last = lasts[i]
			}
		}
		return sample{sum / float64(n), float64(n*burstGen) / last.Sub(start).Seconds()}
	}

	for _, x := range arms {
		tag++
		gen(x, 0, tag, genLen)
		b, took := settle(x)
		t.Logf("seatrow round %d %s: a first generate, then %d blocks on the card after %v", r+1, x.name, b, took.Round(time.Second))
	}
	orders := [4][4]int{{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}}
	order := orders[r%len(orders)]
	phases := []string{"load", "burst", "settled"}
	got := map[string]*[4]sample{}
	for _, ph := range phases {
		got[ph] = &[4]sample{}
		for _, j := range order {
			x := arms[j]
			switch ph {
			case "burst":
				b0, _ := settle(x)
				off0, back0 := moves(x)
				s := burst(x)
				off1, back1 := moves(x)
				b1 := instBlocks(x.lm)
				b2, took := settle(x)
				off2, back2 := moves(x)
				got[ph][j] = s
				t.Logf("seatrow round %d moves %s: burst %d off, %d back; settle %d off, %d back; %d blocks before it, %d after it, %d after its settle (%v); TTFT %.1f ms, %.1f tok/s",
					r+1, x.name, off1-off0, back1-back0, off2-off1, back2-back1, b0, b1, b2, took.Round(time.Second), s.ttft*1e3, s.tps)
			default:
				s, each := one(x)
				got[ph][j] = s
				t.Logf("seatrow round %d %s %s, TTFT/tok/s of each run:%s", r+1, ph, x.name, each)
			}
		}
	}
	at := [4]int{}
	for j, x := range arms {
		at[j] = instBlocks(x.lm)
	}
	for _, ph := range phases {
		s := got[ph]
		for k, pair := range []string{"0'/0", "A/0", "B/0"} {
			u, v := s[0], s[1+k]
			for _, m := range []struct {
				what, unit string
				f          func(sample) float64
			}{{"TTFT", "ms", func(x sample) float64 { return x.ttft * 1e3 }}, {"tok/s", "tok/s", func(x sample) float64 { return x.tps }}} {
				t.Logf("seatrow round %d %s %s %s second/first %.4f; first %.4g %s, second %.4g %s; blocks %d and %d of %d",
					r+1, ph, pair, m.what, m.f(v)/m.f(u), m.f(u), m.unit, m.f(v), m.unit, at[0], at[1+k], nl)
			}
		}
	}
	hd, err := probe.Host()
	if err != nil {
		t.Fatalf("the host's read wall: %v", err)
	}
	perTok := float64(arms[0].lm.m.BytesPerToken())
	for _, ph := range []string{"load", "settled"} {
		for j, name := range []string{"0", "A", "B"} {
			rate := got[ph][[]int{0, 2, 3}[j]].tps
			gbs := perTok * rate / 1e9
			t.Logf("seatrow round %d %s %s decode: %.4f GB/token x %.2f tok/s = %.2f GB/s = %.1f%% of the %.2f GB/s host read wall (probe.Host)",
				r+1, ph, name, perTok/1e9, rate, gbs, 100*gbs/(hd.Bandwidth/1e9), hd.Bandwidth/1e9)
		}
	}
}
