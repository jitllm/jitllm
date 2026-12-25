//go:build amd64 || arm64

package engine

import (
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestLongPrefillFlushesDecodeExperts measures whether a long prefill displaces
// the decode working set from the host expert arena: page-ins during K decode
// tokens after a short prompt against after a long one, same model, same
// budget, same teacher-forced tokens.
//
//	JITLLM_FLUSH_MODEL=/path/model.jlm JITLLM_FLUSH_FRACS=0.3,0.5 go test ./engine -run TestLongPrefillFlushesDecodeExperts -v
func TestLongPrefillFlushesDecodeExperts(t *testing.T) {
	path := os.Getenv("JITLLM_FLUSH_MODEL")
	if path == "" {
		t.Skip("set JITLLM_FLUSH_MODEL")
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if !m.Cfg.MoE() {
		t.Fatalf("%s is not a mixture of experts", path)
	}
	text, err := os.ReadFile("../AGENTS.md")
	if err != nil {
		t.Fatal(err)
	}
	all := m.Vocab.Encode(string(text), true)
	short := envInt("JITLLM_FLUSH_SHORT", 16)
	long := envInt("JITLLM_FLUSH_LONG", 1500)
	k := envInt("JITLLM_FLUSH_K", 32)
	if len(all) < long+short+2*k {
		t.Fatalf("only %d tokens of text", len(all))
	}
	shortP := all[:short]
	longP := all[:long]
	cont := all[long : long+k]

	fracs := []float64{0, 0.2, 0.35, 0.5, 0.7}
	if v := os.Getenv("JITLLM_FLUSH_FRACS"); v != "" {
		fracs = nil
		for _, f := range strings.Split(v, ",") {
			x, err := strconv.ParseFloat(f, 64)
			if err != nil {
				t.Fatal(err)
			}
			fracs = append(fracs, x)
		}
	}
	var pageBytes uint64
	for i := 0; i < m.Container.NPages(); i++ {
		pageBytes += m.Container.PageBytes(i)
	}
	t.Logf("model: %d layers, %d experts, %d used; %d pages, %d MiB of pages", m.Cfg.NLayer, m.Cfg.NExpert, m.Cfg.NExpertUsed, m.Container.NPages(), pageBytes>>20)
	if m.Cfg.NExpertUsed < 2 {
		t.Fatalf("routes %d expert(s) per token", m.Cfg.NExpertUsed)
	}

	type counts struct{ in, out, expIn, expOut int64 }
	run := func(budget uint64, prompt []int32, mode int) (first, second counts, bud uint64) {
		opts := []Option{}
		if budget > 0 {
			opts = append(opts, WithPageBudget(sched.Bytes(budget)))
		}
		st := testInstance(t, m, long+short+long+3*k+8, opts...)
		defer st.Close()
		if _, err := st.Prefill(prompt); err != nil {
			t.Fatal(err)
		}
		snap := func() counts {
			in, out := st.fr.Faults()
			ei, eo := st.fr.ExpertFaults()
			return counts{in, out, ei, eo}
		}
		decode := func() counts {
			c0 := snap()
			for _, id := range cont {
				if _, err := st.Forward(id); err != nil {
					t.Fatal(err)
				}
			}
			c1 := snap()
			return counts{c1.in - c0.in, c1.out - c0.out, c1.expIn - c0.expIn, c1.expOut - c0.expOut}
		}
		first = decode()
		switch mode {
		case 1: // a long prefill between the two decodes
			if _, err := st.Prefill(longP); err != nil {
				t.Fatal(err)
			}
			second = decode()
		case 2: // the control: nothing between them
			second = decode()
		}
		return first, second, st.fr.Budget()
	}

	for _, frac := range fracs {
		var budget uint64
		if frac > 0 {
			budget = uint64(frac * float64(pageBytes))
		}
		sA, _, bud := run(budget, shortP, 0)
		lA, _, _ := run(budget, longP, 0)
		t.Logf("A frac=%.2f budget=%d MiB: prompt then K decode, all/expert page-ins (expert evictions): short %d/%d (%d)  long %d/%d (%d)",
			frac, bud>>20, sA.in, sA.expIn, sA.expOut, lA.in, lA.expIn, lA.expOut)
		f1, s1, _ := run(budget, shortP, 1)
		f2, s2, _ := run(budget, shortP, 2)
		t.Logf("B frac=%.2f: first K expert page-ins %d (all %d); second K after a %d-token prefill %d (all %d, expert evictions %d); second K with no prefill %d (all %d, expert evictions %d); first K again %d",
			frac, f1.expIn, f1.in, long, s1.expIn, s1.in, s1.expOut, s2.expIn, s2.in, s2.expOut, f2.expIn)
		if frac > 0 && f1.expOut+s1.expOut == 0 {
			t.Errorf("frac %.2f: no expert page was evicted in the prefill arm; the budget did not bind and the row proves nothing", frac)
		}
		if frac > 0 && s1.expIn <= s2.expIn {
			t.Errorf("frac %.2f: the second K after a prefill paged in %d expert pages, no more than the %d of the same K with nothing between", frac, s1.expIn, s2.expIn)
		}
	}
}
