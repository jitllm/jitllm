//go:build linux

package engine

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/internal/offheap"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

func rssKB(t *testing.T) int {
	t.Helper()
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		t.Skipf("no /proc/self/status: %v", err)
	}
	for _, ln := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(ln, "VmRSS:") {
			f := strings.Fields(ln)
			n, _ := strconv.Atoi(f[1])
			return n
		}
	}
	return 0
}

func openFDs(t *testing.T) int {
	t.Helper()
	e, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		t.Skipf("no /proc/self/fd: %v", err)
	}
	return len(e)
}

// hostCycle is a model an open/close leak gate cycles: its instance's
// options, the rounds and the tokens each decodes. keep, set by a
// violation, is handed each round's model and instance after their Close.
type hostCycle struct {
	name                 string
	warm, rounds, tokens int
	maxSeq               int
	opts                 func(m *model.Model) []Option
	// paged says the budget is below the model: every round must evict and
	// re-read, or the arm proves nothing of the frames.
	paged bool
	keep  func(m *model.Model, in *Instance)
}

// hostLeakHeapSlack is how far the Go live heap may sit past its baseline
// and be the same state: what the runtime and the test's own slices keep. A
// round's model or instance kept is caught by name, still reachable,
// whatever its size. The runtime's own high-water marks grow over the first
// rounds and level off: the goroutines composing forms side by side leave
// their g records in the runtime's free list at the most there were at once,
// and syscall's table of live mappings keeps its size. Over forty rounds of
// the tiny model they took the heap from 2.8 MiB at the first close to 3.7
// at the eighth and 4.0 at the sixteenth, 4.09 at the fortieth; the arm warms
// eight rounds, so less than half the slack is left for them.
const hostLeakHeapSlack = 1 << 20

// hostLeakSettles is how many collections a count is given to come back
// after the last Close: a finalizer the last collection queued, or a worker
// on its way out, is back by a later one; a leak never is.
const hostLeakSettles = 50

// hostLeakRun opens, decodes and closes c's model c.rounds times after
// c.warm warm rounds and returns what did not come back: the engine's off-heap
// mappings ([anon:jitllm], the host's ledger by the kernel's count) and what
// of them is resident, the generated code's mappings, the Go live heap, file
// descriptors, goroutines, and each round's model and instance, which must be
// unreachable.
func hostLeakRun(t *testing.T, path string, c hostCycle) []string {
	t.Helper()
	var gone []func() bool
	round := func(r, maxSeq, tokens int, measured bool) {
		m, err := model.Open(path)
		if err != nil {
			t.Fatalf("round %d: %v", r, err)
		}
		var opts []Option
		if c.opts != nil {
			opts = c.opts(m)
		}
		in := cycleInstance(t, m, maxSeq, opts...)
		reads, hits := m.Container.Reads(), in.PageCache().Stats().Counts.Hits
		for k := 0; k < tokens; k++ {
			if _, err := in.Forward(int32(1 + k)); err != nil {
				t.Fatalf("round %d: %v", r, err)
			}
		}
		if measured && r == 0 {
			if h := hostMemNow(t); h.mapped == 0 {
				t.Fatalf("no [anon:%s] mapping with a model open: the kernel names no mapping, and the host's off-heap bytes are not measured", offheap.MappingName)
			}
			// A page-in is a file read or a page taken back from the page
			// cache.
			if n := m.Container.Reads() - reads + in.PageCache().Stats().Counts.Hits - hits; c.paged && n <= int64(m.Cfg.NLayer) {
				t.Fatalf("%d page-in(s) for %d tokens of %d blocks: the budget did not page the model, and the arm proves nothing of the frames", n, tokens, m.Cfg.NLayer)
			}
		}
		in.Close()
		m.Close()
		if measured {
			gone = append(gone, goneOnce(m), goneOnce(in))
			if c.keep != nil {
				c.keep(m, in)
			}
		}
	}
	// Warm: the first opens map code, build the tokenizer tables and grow
	// the heap to its working size. Measuring from zero would measure the
	// warm-up.
	for r := 0; r < c.warm; r++ {
		round(r, c.maxSeq/2, 1, false)
	}
	base, fd0 := hostSettled(t), openFDs(t)
	for r := 0; r < c.rounds; r++ {
		round(r, c.maxSeq, c.tokens, true)
	}
	var left []string
	var now hostMem
	var fd1 int
	for i := 0; i < hostLeakSettles; i++ {
		now, fd1 = hostSettled(t), openFDs(t)
		if left = hostLeft(base, now, fd0, fd1, gone); len(left) == 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Logf("%s, %d open/close cycles: off-heap mapped %d -> %d (resident %d -> %d), code %d -> %d, live heap %d -> %d KiB, fds %d -> %d, goroutines %d -> %d",
		c.name, c.rounds, base.mapped, now.mapped, base.resident, now.resident, base.code, now.code,
		base.heap>>10, now.heap>>10, fd0, fd1, base.goroutines, now.goroutines)
	return left
}

// hostSettled is hostMemNow after a collection whose finalizers have begun
// to run.
func hostSettled(t *testing.T) hostMem {
	t.Helper()
	runtime.GC()
	type sentinel struct{ p *int }
	done := make(chan struct{})
	s := &sentinel{}
	runtime.SetFinalizer(s, func(*sentinel) { close(done) })
	s = nil
	runtime.GC()
	<-done
	return hostMemNow(t)
}

// hostLeft is every count of now past base, and each watched object still
// reachable.
func hostLeft(base, now hostMem, fd0, fd1 int, gone []func() bool) []string {
	var out []string
	over := func(what string, b, n, slack uint64) {
		if n > b+slack {
			out = append(out, fmt.Sprintf("%d bytes more %s (%d -> %d)", n-b, what, b, n))
		}
	}
	over("off-heap mapped", base.mapped, now.mapped, 0)
	over("off-heap resident", base.resident, now.resident, 0)
	over("generated code mapped", base.code, now.code, 0)
	over("Go live heap", base.heap, now.heap, hostLeakHeapSlack)
	if fd1 > fd0 {
		out = append(out, fmt.Sprintf("file descriptors %d -> %d: a container handle is not closed", fd0, fd1))
	}
	if now.goroutines > base.goroutines {
		out = append(out, fmt.Sprintf("goroutines %d -> %d", base.goroutines, now.goroutines))
	}
	for i, g := range gone {
		if !g() {
			out = append(out, fmt.Sprintf("round %d's %s is still reachable after Close, and everything it holds on the heap",
				i/2, [2]string{"model", "instance"}[i%2]))
		}
	}
	return out
}

// hostCycles are the open/close leak gates' arms: a model the pager holds
// whole, and one under a budget too small to hold it, where every round
// allocates frames, evicts, re-reads and must give all of it back.
func hostCycles() (tiny, paged hostCycle) {
	tiny = hostCycle{name: "stories15M-q8_0.gguf", warm: 8, rounds: 12, tokens: 4, maxSeq: 32}
	paged = hostCycle{name: "tinyllama-1.1b-q3_K_M.gguf", warm: 2, rounds: 6, tokens: 3, maxSeq: 24, paged: true,
		opts: func(m *model.Model) []Option { return []Option{WithPageBudget(sched.Bytes(4 * m.PageSize()))} }}
	return tiny, paged
}

// TestModelOpenCloseDoesNotLeak drives the whole host path -- container, pager,
// JIT, worker pool, instance -- through repeated open/close and requires the
// process to come back: the engine's off-heap mappings and what of them is
// resident, the generated code's mappings, the live heap, file descriptors
// and goroutines at their baseline, and every round's model and instance
// unreachable. It reads the live heap and the kernel's count of the
// engine's mappings, not RSS, which is the allocator's and, under -race, the
// detector's too (RULE 2f).
//
// VIOLATION: TestModelOpenCloseSeesALeak.
func TestModelOpenCloseDoesNotLeak(t *testing.T) {
	c, _ := hostCycles()
	for _, l := range hostLeakRun(t, jlmOf(t, testmodels.Path(c.name)), c) {
		t.Error(l)
	}
}

// TestPagedModelOpenCloseDoesNotLeak is the same question where the pager is
// actually doing work: a real model under a budget too small to hold it, so
// every round allocates frames, evicts, re-reads and must give all of it back.
//
// The tiny-model arm cannot see a frame leak: stories15M pages nothing.
func TestPagedModelOpenCloseDoesNotLeak(t *testing.T) {
	if testing.Short() {
		t.Skip("opens a real model repeatedly")
	}
	_, c := hostCycles()
	for _, l := range hostLeakRun(t, jlmOf(t, testmodels.Path(c.name)), c) {
		t.Error(l)
	}
}

// TestModelOpenCloseSeesALeak runs the open/close gates against two
// violations, each of which they must name: every round's model and instance
// kept past their Close, with everything they hold on the heap; and every
// round mapping off-heap memory it never unmaps, as a frame or a dense region
// left behind would.
func TestModelOpenCloseSeesALeak(t *testing.T) {
	tiny, paged := hostCycles()
	arms := []hostCycle{tiny}
	if !testing.Short() {
		arms = append(arms, paged)
	}
	for _, c := range arms {
		path := jlmOf(t, testmodels.Path(c.name))
		t.Run(c.name+"/kept", func(t *testing.T) {
			var kept []any
			c.keep = func(m *model.Model, in *Instance) { kept = append(kept, m, in) }
			left := hostLeakRun(t, path, c)
			for _, l := range left {
				t.Log(l)
			}
			if !hostNamed(left, "still reachable") || !hostNamed(left, "Go live heap") {
				t.Errorf("VIOLATION NOT SEEN: %d model(s) and instance(s) kept past Close, and the gate named %q", len(kept)/2, left)
			}
			runtime.KeepAlive(kept)
		})
		t.Run(c.name+"/unmapped", func(t *testing.T) {
			var maps [][]byte
			c.keep = func(m *model.Model, _ *Instance) {
				b, _, err := offheap.MapOffHeap(int(min(m.PageSize(), 4<<20)))
				if err != nil {
					t.Fatal(err)
				}
				b[0] = 1
				maps = append(maps, b)
			}
			left := hostLeakRun(t, path, c)
			for _, b := range maps {
				offheap.UnmapOffHeap(b)
			}
			for _, l := range left {
				t.Log(l)
			}
			if !hostNamed(left, "off-heap mapped") || !hostNamed(left, "off-heap resident") {
				t.Errorf("VIOLATION NOT SEEN: %d off-heap mapping(s) never unmapped, and the gate named %q", len(maps), left)
			}
		})
	}
}

func hostNamed(left []string, what string) bool {
	for _, l := range left {
		if strings.Contains(l, what) {
			return true
		}
	}
	return false
}
