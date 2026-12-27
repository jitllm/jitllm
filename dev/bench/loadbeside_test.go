package bench

import (
	"os"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestALoadLeavesADecoderItsCores: a session decoding on the CPU while
// another model's instance is made beside it on the same crews -- a server
// loading a second model -- keeps its token gaps near its own step. The
// worst gap that overlaps the composition stays under loadGapBound times the
// session's median gap before it. A timing, so it lives here and not beside
// the correctness gates (AGENTS.md RULE 4).
//
// Without the lend (engine.WithComposeCores(-1)) the composer's goroutines,
// as many as the process has Ps, take a P from a worker mid-region and the
// token waits for that worker: a 1B decoding beside a 7B mixture composing,
// on a Xeon E5-2680 v4's twelve cores, read worst gaps of 8-14 steps.
func TestALoadLeavesADecoderItsCores(t *testing.T) {
	dec := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")
	load := testmodels.Path("olmoe-1b-7b-0924-instruct-Q4_K_M.jlm")
	for _, p := range []string{dec, load} {
		fresh.Must(t, p)
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS) -- this floor proved nothing", err)
		}
	}
	crews := sched.NewCrews()
	opts := []engine.Option{engine.WithDevices("cpu"), engine.WithPool(cpu.WithSched(sched.WithCrews(crews)))}

	md, err := model.Open(dec)
	if err != nil {
		t.Fatal(err)
	}
	defer md.Close()
	const seq = 4096
	st := testInstance(t, md, seq, opts...)
	defer st.Close()
	lg, err := st.Prefill(md.Vocab.Encode("The quick brown fox jumps over the lazy dog while the farmer watches.", true))
	if err != nil {
		t.Fatal(err)
	}
	next, err := st.Sample(nil, lg)
	if err != nil {
		t.Fatal(err)
	}

	// The decoder's token times, until stop closes or the context fills.
	var mu sync.Mutex
	var at []time.Time
	stop := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		for n := 0; n < seq-64; n++ {
			select {
			case <-stop:
				done <- nil
				return
			default:
			}
			lg, err := st.Forward(next)
			if err == nil {
				next, err = st.Sample(nil, lg)
			}
			if err != nil {
				done <- err
				return
			}
			mu.Lock()
			at = append(at, time.Now())
			mu.Unlock()
		}
		done <- nil
	}()
	tokens := func() int {
		mu.Lock()
		defer mu.Unlock()
		return len(at)
	}
	for tokens() < 160 {
		time.Sleep(5 * time.Millisecond)
	}

	ml, err := model.Open(load)
	if err != nil {
		t.Fatal(err)
	}
	defer ml.Close()
	t0 := time.Now()
	in, err := engine.NewInstance(ml, seq, opts...)
	t1 := time.Now()
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	time.Sleep(300 * time.Millisecond)
	close(stop)
	if err := <-done; err != nil {
		t.Fatal(err)
	}

	var before, during []float64
	for i := 1; i < len(at); i++ {
		a, b := at[i-1], at[i]
		g := float64(b.Sub(a)) / 1e6
		switch {
		case b.Before(t0) && i > 32:
			before = append(before, g)
		case b.After(t0) && a.Before(t1):
			during = append(during, g)
		}
	}
	if len(before) < 64 || len(during) < 32 {
		t.Fatalf("%d gaps before the composition and %d during its %v: too few to measure", len(before), len(during), t1.Sub(t0))
	}
	slices.Sort(before)
	slices.Sort(during)
	step, worst := before[len(before)/2], during[len(during)-1]
	t.Logf("composition %v beside the decoder: median gap %.1f ms before, %.1f ms during, worst %.1f ms (%.1f steps), %d tokens",
		t1.Sub(t0).Round(time.Millisecond), step, during[len(during)/2], worst, worst/step, len(during))
	if worst > loadGapBound*step {
		t.Fatalf("the decoder's worst gap during the composition was %.1f ms, %.1f of its %.1f ms steps (bound %v)",
			worst, worst/step, step, loadGapBound)
	}
}

// loadGapBound is TestALoadLeavesADecoderItsCores' bound on the worst gap, in
// the decoder's own steps: lent cores held a 1B's worst at 3.2-3.5 steps on a
// Xeon E5-2680 v4, where the cores taken read 8-14.
const loadGapBound = 5
