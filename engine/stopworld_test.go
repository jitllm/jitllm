//go:build wallclock

package engine

import (
	"runtime"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// This gate holds a wall-clock bound, which a shared runner cannot keep, so it
// runs only on a quiet box:
//
//	go test ./engine -tags wallclock -run TestDecodeDoesNotHoldTheCollector
//
// TestDecodeDoesNotHoldTheCollector times runtime.GC() while another
// goroutine decodes on the CPU device. A call into generated code is no safe
// point a signal can preempt, so the collection's stops of the world and
// its passes over every goroutine wait for it to return; the calls the
// composer counts long enter as system calls (WithLongCalls), which the
// runtime takes their P from and leaves alone. The head's calls, each a
// worker's share of the vocabulary, run milliseconds, the projections'
// hundreds of microseconds. The violation, every call entered directly,
// runs beside it: its collections take a quarter again as long or more
// (1.5 times on a four-core M4, twice on a twelve-core Xeon).
func TestDecodeDoesNotHoldTheCollector(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("one P: the collector and the decode cannot run side by side")
	}
	path := jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"))
	const collections = 40
	held := func(work int64) (median time.Duration, long int) {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		st := testInstance(t, m, 4096, WithDevices("cpu"), WithPageBudget(sched.Bytes(1<<40)), WithLongCalls(work))
		defer st.Close()
		for _, f := range cpuOf(st).Forms(m.Id).All() {
			for i := range f.Codes {
				if f.Codes[i].Profile().Long {
					long++
				}
			}
		}
		l, err := st.Prefill(m.Vocab.Encode("The river rose every spring until", true))
		if err != nil {
			t.Fatal(err)
		}
		tok := int32(argmax(l))
		var stop atomic.Bool
		var toks atomic.Int64
		done := make(chan error, 1)
		go func() {
			for !stop.Load() {
				lg, err := st.Forward(tok)
				if err != nil {
					done <- err
					return
				}
				tok = int32(argmax(lg))
				toks.Add(1)
			}
			done <- nil
		}()
		for toks.Load() < 4 {
			time.Sleep(time.Millisecond)
		}
		t0 := toks.Load()
		took := make([]time.Duration, 0, collections)
		for i := range collections {
			g0 := time.Now()
			runtime.GC()
			took = append(took, time.Since(g0))
			time.Sleep(time.Duration(1+i%7) * time.Millisecond)
		}
		n := toks.Load() - t0
		stop.Store(true)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if n < collections/4 {
			t.Fatalf("%d tokens decoded beside %d collections: the decode did not run beside them", n, collections)
		}
		slices.Sort(took)
		t.Logf("work %d: %d codes long, %d tokens beside %d collections, runtime.GC() took %v median, %v to %v",
			work, long, n, collections, took[len(took)/2], took[0], took[len(took)-1])
		return took[len(took)/2], long
	}
	sys, long := held(0)
	direct, dLong := held(-1)
	if long == 0 || dLong != 0 {
		t.Fatalf("%d codes long by default and %d with every call entered directly: the arms did not select their entries", long, dLong)
	}
	if 4*direct < 5*sys {
		t.Fatalf("a collection took %v median with the long calls entered as system calls and %v with every call entered directly: the long calls held it", sys, direct)
	}
}
