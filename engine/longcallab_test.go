package engine

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/dev/bench"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestLongCallsAB is the composer's long calls entered as system calls
// against every call entered directly (cpudev.Forms.EnterLong), in one
// process, interleaved (RULE 2): an A/A of the system-call arm first, then
// the comparison twice. Both arms are one instance whose forms switch entry
// before each turn, so they share a pool, a cache and a history. A turn is
// run decoded tokens, or with JITLLM_AB_PP=n a prompt of n tokens prefilled
// from an empty history. Ratios are direct/system-call time: below 1, the
// system-call entry is slower.
//
//	JITLLM_LONGCALL_AB=1 JITLLM_MODEL=Llama-3.2-1B-Instruct-Q4_K_M.gguf \
//	  [JITLLM_AB_DEPTH=64] [JITLLM_AB_ROUNDS=20] [JITLLM_AB_PP=n]
func TestLongCallsAB(t *testing.T) {
	if os.Getenv("JITLLM_LONGCALL_AB") == "" {
		t.Skip("set JITLLM_LONGCALL_AB=1")
	}
	p := testmodels.Resolve(os.Getenv("JITLLM_MODEL"))
	if p == "" {
		t.Skip("set JITLLM_MODEL")
	}
	num := func(k string, d int) int {
		if n, err := strconv.Atoi(os.Getenv(k)); err == nil && n > 0 {
			return n
		}
		return d
	}
	depth, rounds, pp := num("JITLLM_AB_DEPTH", 64), num("JITLLM_AB_ROUNDS", 20), num("JITLLM_AB_PP", 0)
	work := int64(num("JITLLM_AB_LONGCALL", 0))
	run := 16
	if pp > 0 {
		run = 1
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s := testInstance(t, m, max(depth+6*2*(rounds+1)*run+8, pp+8), WithDevices("cpu"), WithPageBudget(sched.Bytes(1<<40)), WithLongCalls(work))
	defer s.Close()
	prompt := m.Vocab.Encode(strings.Repeat("The river rose every spring until the bridges were islands. ", 1+max(pp, depth)/8), true)
	if _, err := s.Prefill(prompt[:depth]); err != nil {
		t.Fatal(err)
	}
	forms := cpuOf(s).Forms(m.Id)
	arm := func(name string, long bool) bench.Case {
		return bench.Case{Name: name, Fn: func(iters int) {
			forms.EnterLong(long)
			for i := range iters {
				if pp > 0 {
					s.Reset()
					if _, err := s.Prefill(prompt[:pp]); err != nil {
						t.Fatal(err)
					}
					continue
				}
				if _, err := s.ForwardGreedy(int32(1 + i%100)); err != nil {
					t.Fatal(err)
				}
			}
		}}
	}
	long := 0
	for _, f := range forms.All() {
		for i := range f.Codes {
			if f.Codes[i].Profile().Long {
				long++
			}
		}
	}
	if long == 0 {
		t.Fatal("no code is long: the arms are one path")
	}
	what := fmt.Sprintf("decode at depth %d+, %d tokens a turn", depth, run)
	if pp > 0 {
		what = fmt.Sprintf("prefill of %d tokens a turn", pp)
	}
	per := func(r bench.Result) string {
		n := float64(run)
		if pp > 0 {
			n = float64(pp)
		}
		return fmt.Sprintf("direct %.2f tok/s, system-call %.2f tok/s", n/r.AMedian.Seconds(), n/r.BMedian.Seconds())
	}
	aa := bench.AB(arm("syscall-A", true), arm("syscall-B", true), rounds, run)
	if aa.Err != nil {
		t.Fatal(aa.Err)
	}
	t.Logf("A/A, %s, %d codes long: %s", what, long, aa)
	for pass := 1; pass <= 2; pass++ {
		r := bench.AB(arm("direct", false), arm("syscall", true), rounds, run)
		if r.Err != nil {
			t.Fatal(r.Err)
		}
		t.Logf("pass %d, %s: %s -- %s", pass, what, r, per(r))
	}
}
