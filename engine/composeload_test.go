package engine

import (
	"cmp"
	"fmt"
	"os"
	"runtime"
	"runtime/metrics"
	"runtime/pprof"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestComposeAtLoad measures what making an instance composes on the CPU:
// the forms asked and formed, how many of those formed are alike by their
// codes, each pass's time, the process's CPU time and the collector's share,
// for a first instance, a second on the same device, and one of the model
// opened again on a device of its own, sharing the first's composition and
// not. A measurement: JITLLM_COMPOSE_LOAD=1,
// the model JITLLM_COMPOSED_MODEL; JITLLM_COMPOSE_PPROF names a CPU
// profile of the first instance's making.
func TestComposeAtLoad(t *testing.T) {
	if os.Getenv("JITLLM_COMPOSE_LOAD") == "" {
		t.Skip("a measurement: set JITLLM_COMPOSE_LOAD=1")
	}
	path := cmp.Or(os.Getenv("JITLLM_COMPOSED_MODEL"), "olmoe-1b-7b-0924-instruct-Q4_K_M.jlm")
	path = testmodels.Resolve(path)
	if !strings.HasSuffix(path, ".jlm") {
		path = jlmOf(t, path)
	}
	const seq = 4096
	comps := cpudev.NewComposers(1 << 30)
	opts := []Option{WithDevices("cpu"), WithComposers(comps)}

	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	cd := sharedCPU(t, opts...)
	var st *Instance
	usage := measureLoad(t, "first instance", os.Getenv("JITLLM_COMPOSE_PPROF"), func() {
		st = testInstance(t, m, seq, append(opts, cd)...)
	})
	reportForms(t, st, m, usage)
	if p := os.Getenv("JITLLM_COMPOSE_MEMPROF"); p != "" {
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := pprof.Lookup("allocs").WriteTo(f, 0); err != nil {
			t.Fatal(err)
		}
		f.Close()
	}
	n, _ := comps.Kept()
	t.Logf("  forms the shared composition keeps: %d", n)

	formed := execOf(st).Composer().FormedHere()
	var st2 *Instance
	measureLoad(t, "second instance, same model and device", "", func() {
		st2 = testInstance(t, m, seq, append(opts, cd)...)
	})
	t.Logf("  forms formed afresh: %d", execOf(st2).Composer().FormedHere()-formed)
	st2.Close()

	for _, shared := range []bool{true, false} {
		m2, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		o := []Option{WithDevices("cpu")}
		if shared {
			o = opts
		}
		var st3 *Instance
		measureLoad(t, fmt.Sprintf("the model opened again, a device of its own, the composition shared %v", shared), "", func() {
			st3 = testInstance(t, m2, seq, o...)
		})
		t.Logf("  forms formed afresh: %d", execOf(st3).Composer().FormedHere())
		st3.Close()
		m2.Close()
	}
	st.Close()
	n, idle := comps.Kept()
	t.Logf("every instance closed: the shared composition keeps %d forms, %.1f MiB", n, float64(idle)/(1<<20))
}

// loadUsage is what one making of an instance took.
type loadUsage struct {
	wall, cpu, gc, user time.Duration
	allocs              uint64
	cycles              uint64
}

var loadMetrics = []string{"/cpu/classes/gc/total:cpu-seconds", "/cpu/classes/user:cpu-seconds",
	"/gc/heap/allocs:bytes", "/gc/cycles/total:gc-cycles"}

func readLoadMetrics() []metrics.Sample {
	s := make([]metrics.Sample, len(loadMetrics))
	for i, n := range loadMetrics {
		s[i].Name = n
	}
	metrics.Read(s)
	return s
}

func cpuTime() time.Duration {
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		return 0
	}
	return time.Duration(ru.Utime.Nano() + ru.Stime.Nano())
}

// measureLoad runs make, logging its wall and CPU time, the collector's
// CPU time and the bytes allocated, with a CPU profile written to prof
// where it is named.
func measureLoad(t *testing.T, what, prof string, make func()) loadUsage {
	t.Helper()
	runtime.GC()
	if prof != "" {
		f, err := os.Create(prof)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			t.Fatal(err)
		}
		defer pprof.StopCPUProfile()
	}
	m0, c0, t0 := readLoadMetrics(), cpuTime(), time.Now()
	make()
	wall, c1, m1 := time.Since(t0), cpuTime(), readLoadMetrics()
	sec := func(i int) time.Duration {
		return time.Duration((m1[i].Value.Float64() - m0[i].Value.Float64()) * 1e9)
	}
	u := loadUsage{wall: wall, cpu: c1 - c0, gc: sec(0), user: sec(1),
		allocs: m1[2].Value.Uint64() - m0[2].Value.Uint64(), cycles: m1[3].Value.Uint64() - m0[3].Value.Uint64()}
	t.Logf("%s: wall %v, process CPU %v (%.1f cores), the collector's %v, user %v, %d MiB allocated, %d cycles, GOMAXPROCS %d",
		what, u.wall.Round(time.Millisecond), u.cpu.Round(time.Millisecond), u.cpu.Seconds()/u.wall.Seconds(),
		u.gc.Round(time.Millisecond), u.user.Round(time.Millisecond), u.allocs>>20, u.cycles, runtime.GOMAXPROCS(0))
	return u
}

// reportForms logs what st's CPU composition asked and formed.
func reportForms(t *testing.T, st *Instance, m *model.Model, u loadUsage) {
	t.Helper()
	a := st.Account(nn.CPU)
	c := execOf(st).Composer()
	fs := cpuOf(st).Forms(m.Id)
	ds, err := c.Digests()
	if err != nil {
		t.Fatal(err)
	}
	byDigest := map[uint64]int{}
	for _, d := range ds {
		byDigest[d]++
	}
	alike := 0
	for _, n := range byDigest {
		alike += n - 1
	}
	rp, wk := c.Replays()
	t.Logf("  asks %d, forms held %d, keys formed %d, distinct codes %d (%d keys formed codes another key formed); composing %v summed, forming %v summed; replays %d of %d walks",
		a.Asks, fs.Count(), len(ds), len(byDigest), alike, a.Composing.Round(time.Millisecond), a.Forming.Round(time.Millisecond), rp, rp+wk)
	type pt struct {
		name string
		d    time.Duration
	}
	var ps []pt
	var sum time.Duration
	for n, d := range a.Passes {
		ps = append(ps, pt{n, d})
		sum += d
	}
	slices.SortFunc(ps, func(x, y pt) int { return cmp.Compare(y.d, x.d) })
	var b strings.Builder
	fmt.Fprintf(&b, "  passes summed %v (%.0f%% of the process's CPU):\n", sum.Round(time.Millisecond), 100*sum.Seconds()/u.cpu.Seconds())
	for _, p := range ps {
		if p.d >= time.Millisecond {
			fmt.Fprintf(&b, "    %-28s %9v %5.1f%%\n", p.name, p.d.Round(time.Millisecond), 100*p.d.Seconds()/sum.Seconds())
		}
	}
	type kind struct {
		rows, codes int
		first       string
	}
	kinds := map[kind]int{}
	for _, f := range fs.All() {
		k := kind{rows: f.Rows, codes: len(f.Codes)}
		if len(f.Codes) > 0 {
			k.first = f.Codes[0].Profile().Name
		}
		kinds[k]++
	}
	ks := slices.SortedFunc(func(yield func(kind) bool) {
		for k := range kinds {
			if !yield(k) {
				return
			}
		}
	}, func(x, y kind) int {
		return cmp.Or(cmp.Compare(kinds[y], kinds[x]), cmp.Compare(x.rows, y.rows), cmp.Compare(x.first, y.first))
	})
	fmt.Fprintf(&b, "  forms by rows, codes and first code:\n")
	for _, k := range ks {
		fmt.Fprintf(&b, "    %3d x rows %4d codes %3d  %.60s\n", kinds[k], k.rows, k.codes, k.first)
	}
	if os.Getenv("JITLLM_COMPOSE_DUMP") != "" {
		var big *cpudev.Form
		for _, f := range fs.All() {
			if big == nil || len(f.Codes) > len(big.Codes) {
				big = f
			}
		}
		names, bodies := map[string]int{}, map[string]int{}
		strip := func(s string) string {
			return strings.Map(func(r rune) rune {
				if r >= '0' && r <= '9' {
					return '#'
				}
				return r
			}, s)
		}
		for _, c := range big.Codes {
			names[strip(c.Profile().Name)]++
			bodies[fmt.Sprint(c.Profile().Bytes)]++
		}
		fmt.Fprintf(&b, "  the largest form, %d codes: %d names apart from their numbers, %d code lengths\n", len(big.Codes), len(names), len(bodies))
		for n, c := range names {
			fmt.Fprintf(&b, "    %5d  %.100s\n", c, n)
		}
	}
	t.Log(b.String())
}
