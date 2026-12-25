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

	run := func(budget uint64, prompt []int32, twoPhase bool) (decIn, decOut int64, bud uint64) {
		opts := []Option{}
		if budget > 0 {
			opts = append(opts, WithPageBudget(sched.Bytes(budget)))
		}
		st := testInstance(t, m, long+short+4*k+8, opts...)
		defer st.Close()
		if _, err := st.Prefill(prompt); err != nil {
			t.Fatal(err)
		}
		decode := func() {
			for _, id := range cont {
				if _, err := st.Forward(id); err != nil {
					t.Fatal(err)
				}
			}
		}
		if twoPhase {
			decode()
		}
		in0, out0 := st.fr.Faults()
		decode()
		in1, out1 := st.fr.Faults()
		return in1 - in0, out1 - out0, st.fr.Budget()
	}

	for _, frac := range fracs {
		var budget uint64
		if frac > 0 {
			budget = uint64(frac * float64(pageBytes))
		}
		sIn, sOut, bud := run(budget, shortP, false)
		lIn, lOut, _ := run(budget, longP, false)
		t.Logf("A frac=%.2f budget=%d MiB (frames %d MiB): decode page-ins short=%d (evicted %d) long=%d (evicted %d)",
			frac, budget>>20, bud>>20, sIn, sOut, lIn, lOut)
	}
}
