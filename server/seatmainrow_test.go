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
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestSeatMainRow is one arm of one sample of the row that sets a build's
// placement under history pressure against another build's (AGENTS.md
// RULE 1, RULE 2): one engine, Qwen3-0.6B Q8_0 under JITLLM_SEATMAIN_MIB
// (512) on the card JITLLM_SEATMAIN_DEVICE (cuda:0) selects, the CPU beside
// it, loaded for JITLLM_SEATMAIN_SESSIONS+1 (17) sessions. A harness runs
// each arm as its own process, the builds interleaved (seatmainround.sh).
// JITLLM_SEATMAIN_ROUND names the round's prompts.
//
// A first generate, then three phases, each after the build's settle (its
// blocks unchanged for 35 s, or none owed where the build counts what it
// owes: rowOwes):
//   - load: JITLLM_SEATMAIN_REPS (3) generates of a 512-token prompt and
//     128 greedy tokens: the median TTFT and decode tok/s;
//   - burst: JITLLM_SEATMAIN_SESSIONS generates at once, 64 tokens each: the
//     mean TTFT, every token over the burst's wall, and the blocks moved off
//     the card and back during it and its settle;
//   - settled: the load phase again.
//
// Each phase prints one "seatmain" line a harness reads.
func TestSeatMainRow(t *testing.T) {
	if os.Getenv("JITLLM_SEATMAIN") == "" {
		t.Skip("JITLLM_SEATMAIN is unset: this row measured nothing")
	}
	num := func(k string, def int) int {
		if v, err := strconv.Atoi(os.Getenv(k)); err == nil && v > 0 {
			return v
		}
		return def
	}
	r := num("JITLLM_SEATMAIN_ROUND", 1)
	mib := num("JITLLM_SEATMAIN_MIB", 512)
	n := num("JITLLM_SEATMAIN_SESSIONS", 16)
	reps := num("JITLLM_SEATMAIN_REPS", 3)
	arm := cmp.Or(os.Getenv("JITLLM_SEATMAIN_ARM"), "?")
	spec := testdevices.Like(t, cmp.Or(os.Getenv("JITLLM_SEATMAIN_DEVICE"), "cuda:0"))
	card := spec + "=" + strconv.Itoa(mib<<20)

	e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
	defer e.Close()
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m",
		DeviceIDs: []string{card, nn.CPU}, Sessions: n + 1})
	if err != nil {
		t.Fatal(err)
	}
	nl := lm.m.Cfg.NLayer
	fmt.Printf("seatmain %d %s loaded %d of %d blocks on the card; %s, %d sessions\n", r, arm, instBlocks(lm), nl, card, n+1)

	words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 512)
	ids := lm.m.Vocab.Encode(words, true)[:512]
	gen := func(i, tag, max int) (ttft float64, first, last time.Time, got int) {
		p := slices.Clone(ids)
		p[1], p[2] = int32(1000+i), int32(3000+tag)
		start := time.Now()
		err := e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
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
			t.Fatalf("generate: %v", err)
		}
		return first.Sub(start).Seconds(), first, last, got
	}
	moves := func() (off, back int) {
		lm.inst.With(func(in *engine.Instance) { off, back = in.Relocations(), in.Reclaims()+in.Reoffers() })
		return
	}
	settle := func() (int, time.Duration) {
		start := time.Now()
		last, stable := instBlocks(lm), time.Now()
		for time.Since(start) < 120*time.Second {
			if o := rowOwes(lm); o == 0 || time.Since(stable) >= 35*time.Second {
				break
			}
			time.Sleep(500 * time.Millisecond)
			if now := instBlocks(lm); now != last {
				last, stable = now, time.Now()
			}
		}
		return last, time.Since(start)
	}
	tag := r * 1000
	load := func(ph string) {
		var tt, tp []float64
		var each strings.Builder
		for range reps {
			b, _ := settle()
			tag++
			ttft, first, last, got := gen(0, tag, 128)
			tt, tp = append(tt, ttft), append(tp, float64(got-1)/last.Sub(first).Seconds())
			fmt.Fprintf(&each, " %.1fms/%.1f(%d)", ttft*1e3, tp[len(tp)-1], b)
		}
		slices.Sort(tt)
		slices.Sort(tp)
		fmt.Printf("seatmain %d %s %s %.3f %.3f each%s\n", r, arm, ph, tt[len(tt)/2]*1e3, tp[len(tp)/2], each.String())
	}

	tag++
	gen(0, tag, 128)
	b, took := settle()
	t.Logf("a first generate, then %d blocks on the card after %v", b, took.Round(time.Second))
	load("load")

	b0, _ := settle()
	off0, back0 := moves()
	tag++
	var wg sync.WaitGroup
	ttft := make([]float64, n)
	lasts := make([]time.Time, n)
	start := time.Now()
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ttft[i], _, lasts[i], _ = gen(i, tag, 64)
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
	off1, back1 := moves()
	b1 := instBlocks(lm)
	b2, took := settle()
	off2, back2 := moves()
	fmt.Printf("seatmain %d %s burst %.3f %.3f moves %d %d settle %d %d blocks %d %d %d settled-in %v\n", r, arm,
		sum/float64(n)*1e3, float64(n*64)/last.Sub(start).Seconds(), off1-off0, back1-back0, off2-off1, back2-back1, b0, b1, b2, took.Round(time.Second))

	load("settled")
	hd, err := probe.Host()
	if err != nil {
		t.Fatalf("the host's read wall: %v", err)
	}
	fmt.Printf("seatmain %d %s wall %.4f GB/token, host %.2f GB/s (probe.Host), %d of %d blocks on the card at the end\n", r, arm,
		float64(lm.m.BytesPerToken())/1e9, hd.Bandwidth/1e9, instBlocks(lm), nl)
}
