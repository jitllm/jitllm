//go:build jitllmbench && (amd64 || arm64)

// This file is a measurement instrument, not a gate, so it is opt-in by build
// tag rather than by a skip in every default run:
//
//	go test -tags jitllmbench -run TestOneBlockRow ./engine
//
// JITLLM_* variables select its parameters.

package engine

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/filelock"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestOneBlockRow is the row for a block that leaves its card no prompt
// chunk's scratch: the card capped at the least budget on which the tier
// places a block with no prompt width (gpu.Config.KeepsRowlessBlock, the
// tier before the decline), every prompt then a row a call. A and A' are two
// instances of that tier, B one of the shipping tier on the same budget,
// which leaves the block to the CPU. One model, three instances, one process,
// each on its own tier of one card (JITLLM_TEST_DEVICES, default cuda:0).
//
// Each round runs a fresh prefill of JITLLM_ONEROW_PROMPT tokens (512) and a
// greedy decode of JITLLM_ONEROW_GEN (128) on each arm of a pair, the order
// alternating (ABBA). The A/A pair runs first; each pass is A/A then A/B, and
// JITLLM_ONEROW_PASSES (2) passes of JITLLM_ONEROW_ROUNDS (20) rounds run.
// A row is the median of the per-round B/A ratios of TTFT and of decode
// tok/s with their IQR, refused above 0.10 (RULE 2). Decode is also bytes a
// token times the rate against the host's read wall (probe.Host), read in
// this process: both arms decode on the host, A with one block on the card.
//
// On a shared box each round takes the lock JITLLM_ONEROW_LOCK names and
// gives it back after, waits inside the hold for the pinned cores to be
// under 20% busy (coreBusy) and soaks both arms JITLLM_ONEROW_SOAK seconds
// (10) before its samples. JITLLM_ONEROW_MODEL is the model (Qwen3-0.6B).
func TestOneBlockRow(t *testing.T) {
	name := envOr("JITLLM_ONEROW_MODEL", "Qwen3-0.6B-Q8_0.jlm")
	rounds := envInt("JITLLM_ONEROW_ROUNDS", 20)
	passes := envInt("JITLLM_ONEROW_PASSES", 2)
	promptLen := envInt("JITLLM_ONEROW_PROMPT", 512)
	genLen := envInt("JITLLM_ONEROW_GEN", 128)
	soak := time.Duration(envInt("JITLLM_ONEROW_SOAK", 10)) * time.Second
	lockPath := os.Getenv("JITLLM_ONEROW_LOCK")
	spec := stepDevices()[0]

	path := testmodels.Path(name)
	if strings.HasSuffix(name, ".gguf") {
		path = jlmOf(t, path)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	nl := m.Cfg.NLayer
	maxSeq := promptLen + genLen + 8
	keep := func(c *gpu.Config) { c.KeepsRowlessBlock = true }
	ship := func(*gpu.Config) {}
	open := func(limit uint64, cfg func(*gpu.Config)) (*Instance, *gpu.GPU) {
		g := fitTier(t, spec, limit, cfg)
		in := testInstance(t, m, maxSeq)
		if err := in.SetDevice(g); err != nil {
			t.Fatalf("a budget of %d: %v", limit, err)
		}
		return in, g
	}
	shut := func(in *Instance, g *gpu.GPU) {
		in.Close()
		g.Close()
	}

	in, g := open(0, keep)
	lo, hi := uint64(0), g.Stats().BudgetUsed
	shut(in, g)
	for hi-lo > 1<<20 {
		mid := lo + (hi-lo)/2
		in, g := open(mid, keep)
		if in.GPULayers() > 0 {
			hi = mid
		} else {
			lo = mid
		}
		shut(in, g)
	}
	ia, ga := open(hi, keep)
	defer shut(ia, ga)
	ic, gc := open(hi, keep)
	defer shut(ic, gc)
	ib, gb := open(hi, ship)
	defer shut(ib, gb)
	sa, sb := ga.Stats(), gb.Stats()
	t.Logf("%s, %s: the least budget the tier places a block on is %d bytes (%d refused); A %d of %d blocks on the card, prompt width %d, chunk rows %d; A' %d; B %d, prompt width %d, chunk rows %d: %s",
		spec, name, hi, lo, ia.GPULayers(), nl, sa.ReservedPrompt, ga.ChunkRows(), ic.GPULayers(), ib.GPULayers(), sb.ReservedPrompt, gb.ChunkRows(), sb.LastErr)
	if ia.GPULayers() == 0 || ga.ChunkRows() != 1 || ic.GPULayers() != ia.GPULayers() {
		t.Fatalf("the budget does not make the case: A holds %d block(s) at chunk rows %d, A' %d; the row measures nothing", ia.GPULayers(), ga.ChunkRows(), ic.GPULayers())
	}
	if ib.GPULayers() != 0 {
		t.Fatalf("B holds %d block(s) on the budget A holds its block with no prompt width on: the decline did not run", ib.GPULayers())
	}

	ids := m.Vocab.Encode(strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", promptLen), true)[:promptLen]
	type sample struct{ ttft, tps float64 }
	gen := func(in *Instance, r int) sample {
		p := slices.Clone(ids)
		p[1] = int32(1000 + r)
		in.Reset()
		start := time.Now()
		logits, err := in.Prefill(p)
		if err != nil {
			t.Fatalf("a prefill: %v", err)
		}
		next := Greedy(logits)
		first := time.Now()
		for range genLen - 1 {
			if logits, err = in.Forward(next); err != nil {
				t.Fatalf("a decode: %v", err)
			}
			next = Greedy(logits)
		}
		return sample{first.Sub(start).Seconds(), float64(genLen-1) / time.Since(first).Seconds()}
	}
	round := func(a, b *Instance, body func()) {
		if lockPath != "" {
			f, err := os.OpenFile(lockPath, os.O_RDWR|os.O_CREATE, 0o644)
			if err != nil {
				t.Fatalf("the measurement lock: %v", err)
			}
			defer f.Close()
			if err := filelock.Lock(f); err != nil {
				t.Fatalf("the measurement lock: %v", err)
			}
			defer filelock.Unlock(f)
		}
		for {
			b, err := coreBusy(3 * time.Second)
			if err != nil || b < 20 {
				break
			}
			time.Sleep(5 * time.Second)
		}
		for start := time.Now(); time.Since(start) < soak; {
			gen(a, -3)
			gen(b, -3)
		}
		body()
	}
	quart := func(r []float64) (med, q1, q3 float64) {
		s := slices.Clone(r)
		slices.Sort(s)
		at := func(q float64) float64 { return s[int(q*float64(len(s)-1)+0.5)] }
		return at(0.5), at(0.25), at(0.75)
	}
	host, err := probe.Host()
	if err != nil {
		t.Fatalf("the host's read wall: %v", err)
	}
	perTok := float64(m.BytesPerToken())
	if busy, err := coreBusy(3 * time.Second); err == nil {
		t.Logf("the pinned cores are %.1f%% busy; the host's read wall %.2f GB/s (probe.Host); %.4f GB a token", busy, host.Bandwidth/1e9, perTok/1e9)
	}
	pair := func(label string, a, b *Instance) bool {
		gen(a, -2)
		gen(b, -2)
		var ttft, tps []float64
		var xa, xb []sample
		for r := range rounds {
			var x, y sample
			round(a, b, func() {
				if r%2 == 0 {
					x, y = gen(a, r), gen(b, r)
				} else {
					y, x = gen(b, r), gen(a, r)
				}
			})
			xa, xb = append(xa, x), append(xb, y)
			ttft = append(ttft, y.ttft/x.ttft)
			tps = append(tps, y.tps/x.tps)
		}
		med := func(s []sample, f func(sample) float64) float64 {
			v := make([]float64, len(s))
			for i := range s {
				v[i] = f(s[i])
			}
			return median(v)
		}
		ok := true
		for _, row := range []struct {
			what string
			r    []float64
			f    func(sample) float64
			unit string
		}{
			{"TTFT", ttft, func(s sample) float64 { return s.ttft * 1000 }, "ms"},
			{"decode", tps, func(s sample) float64 { return s.tps }, "tok/s"},
		} {
			md, q1, q3 := quart(row.r)
			gated := md != 0 && (q3-q1)/md <= 0.10
			ok = ok && gated
			t.Logf("%s %s B/A %.4f IQR %.4f (IQR/median %.4f%s); A %.4g %s, B %.4g %s; %d rounds, %d prompt tokens, %d generated",
				label, row.what, md, q3-q1, (q3-q1)/md, map[bool]string{true: "", false: ", REFUSED"}[gated],
				med(xa, row.f), row.unit, med(xb, row.f), row.unit, rounds, promptLen, genLen)
		}
		for _, arm := range []struct {
			name string
			s    []sample
			in   *Instance
		}{{"A", xa, a}, {"B", xb, b}} {
			gbs := perTok * med(arm.s, func(s sample) float64 { return s.tps }) / 1e9
			t.Logf("%s %s: %.2f GB/s = %.1f%% of the host's %.2f GB/s wall, %d of %d blocks on the card", label, arm.name, gbs, 100*gbs/(host.Bandwidth/1e9), host.Bandwidth/1e9, arm.in.GPULayers(), nl)
		}
		return ok
	}
	for pass := 1; pass <= passes; pass++ {
		if !pair(fmt.Sprintf("pass %d A/A", pass), ia, ic) {
			t.Errorf("pass %d: the A/A is refused, and so is the A/B beside it", pass)
		}
		if !pair(fmt.Sprintf("pass %d A/B", pass), ia, ib) {
			t.Errorf("pass %d: an A/B ratio's IQR/median is over 0.10: the row is refused", pass)
		}
	}
}
