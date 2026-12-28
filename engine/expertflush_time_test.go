//go:build (amd64 || arm64) && jitllmbench

package engine

import (
	"os"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestExpertFlushTime prices in time what TestLongPrefillFlushesDecodeExperts
// counts in page-ins: the wall time of the second K decode tokens, and of its
// first token, after nothing (arm A) or after a long prefill (arm B), paired
// and interleaved in one process. JITLLM_FLUSH_TIME_MODE=aa runs A against A.
//
//	JITLLM_FLUSH_MODEL=m.jlm JITLLM_FLUSH_FRACS=0.4 JITLLM_FLUSH_ROUNDS=20 \
//	  go test -tags jitllmbench ./engine -run TestExpertFlushTime -v
func TestExpertFlushTime(t *testing.T) {
	path := os.Getenv("JITLLM_FLUSH_MODEL")
	if path == "" {
		t.Skip("set JITLLM_FLUSH_MODEL")
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	text, err := os.ReadFile("../AGENTS.md")
	if err != nil {
		t.Fatal(err)
	}
	all := m.Vocab.Encode(string(text), true)
	short, long, k := 16, envInt("JITLLM_FLUSH_LONG", 1500), envInt("JITLLM_FLUSH_K", 32)
	rounds := envInt("JITLLM_FLUSH_ROUNDS", 20)
	aa := os.Getenv("JITLLM_FLUSH_TIME_MODE") == "aa"
	shortP, longP, cont := all[:short], all[:long], all[long:long+k]
	var pageBytes uint64
	for i := 0; i < m.Container.NPages(); i++ {
		pageBytes += m.Container.PageBytes(i)
	}

	readWall := func() float64 {
		fr, err := m.NewFrames()
		if err != nil {
			t.Fatal(err)
		}
		defer fr.Close()
		first := int(m.Container.H.NBlocks) + int(m.Container.H.NRunBlocks)
		var n uint64
		t0 := time.Now()
		for i := 0; i < 1500; i++ {
			p := first + (i*7919)%int(m.Container.H.NExpPages)
			if err := fr.EnsurePage(p); err != nil {
				t.Fatal(err)
			}
			n += m.Container.PageBytes(p)
		}
		return float64(n) / time.Since(t0).Seconds() / 1e9
	}

	type obs struct {
		wall, first float64
		bytes       uint64
	}
	run := func(budget uint64, flush bool) obs {
		st := testInstance(t, m, long+short+long+3*k+8, WithPageBudget(sched.Bytes(budget)))
		defer st.Close()
		if _, err := st.Prefill(shortP); err != nil {
			t.Fatal(err)
		}
		for _, id := range cont {
			if _, err := st.Forward(id); err != nil {
				t.Fatal(err)
			}
		}
		if flush {
			if _, err := st.Prefill(longP); err != nil {
				t.Fatal(err)
			}
		}
		in0, _ := st.fr.ExpertFaults()
		var o obs
		t0 := time.Now()
		for i, id := range cont {
			if _, err := st.Forward(id); err != nil {
				t.Fatal(err)
			}
			if i == 0 {
				o.first = time.Since(t0).Seconds()
			}
		}
		o.wall = time.Since(t0).Seconds()
		in1, _ := st.fr.ExpertFaults()
		o.bytes = uint64(in1-in0) * m.Container.H.ExpPageSize
		return o
	}

	for _, frac := range strings.Split(envOr("JITLLM_FLUSH_FRACS", "0.4"), ",") {
		f, _ := strconv.ParseFloat(frac, 64)
		budget := uint64(f * float64(pageBytes))
		run(budget, false) // warm-up, discarded
		var rW, rF []float64
		var aW, bW, aF, bF, aB, bB []float64
		for r := 0; r < rounds; r++ {
			var a, b obs
			if r%2 == 0 {
				a = run(budget, false)
				b = run(budget, !aa)
			} else {
				b = run(budget, !aa)
				a = run(budget, false)
			}
			rW, rF = append(rW, b.wall/a.wall), append(rF, b.first/a.first)
			aW, bW = append(aW, a.wall), append(bW, b.wall)
			aF, bF = append(aF, a.first), append(bF, b.first)
			aB, bB = append(aB, float64(a.bytes)), append(bB, float64(b.bytes))
		}
		med := func(x []float64) float64 {
			y := append([]float64(nil), x...)
			sort.Float64s(y)
			return y[len(y)/2]
		}
		iqr := func(x []float64) float64 {
			y := append([]float64(nil), x...)
			sort.Float64s(y)
			return y[len(y)*3/4] - y[len(y)/4]
		}
		wall := readWall()
		t.Logf("frac=%s aa=%v n=%d K=%d budget=%d MiB", frac, aa, rounds, k, budget>>20)
		t.Logf("  second-K wall ratio B/A median %.4f IQR/median %.4f; first-token ratio median %.4f IQR/median %.4f",
			med(rW), iqr(rW)/med(rW), med(rF), iqr(rF)/med(rF))
		t.Logf("  A: %.2f tok/s, first token %.1f ms, %.2f MB/token, %.2f GB/s read", float64(k)/med(aW), med(aF)*1e3, med(aB)/1e6/float64(k), med(aB)/med(aW)/1e9)
		t.Logf("  B: %.2f tok/s, first token %.1f ms, %.2f MB/token, %.2f GB/s read", float64(k)/med(bW), med(bF)*1e3, med(bB)/1e6/float64(k), med(bB)/med(bW)/1e9)
		t.Logf("  page-read wall in this process: %.2f GB/s", wall)
	}
}
