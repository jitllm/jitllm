package bench

import (
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// measuredModels is the models the estimate is held to measured steps on:
// JITLLM_EST_MODELS, comma-separated, else two dense models of different
// widths and formats.
func measuredModels() []string {
	if v := strings.TrimSpace(os.Getenv("JITLLM_EST_MODELS")); v != "" {
		return strings.Split(v, ",")
	}
	return []string{"Qwen3-0.6B-Q8_0.jlm", "Llama-3.2-1B-Instruct-Q4_K_M.jlm"}
}

// stepBand is how far an estimate of a whole decode step may sit from the
// step measured on the same device: the estimate prices the IR's kernels
// from a probe's numbers, and the step adds what no kernel holds (the
// host's dispatch between them, sampling's copy of the logits).
const stepLow, stepHigh = 0.5, 2.0

// coreBusyLimit is the share of the process's cores, in percent, that other
// processes may take while a step is measured.
const coreBusyLimit = 20

// measuredDecode is the median seconds of a decode token of model m on
// instance st, its prompt the first positions, n tokens timed after warm. It
// skips the test where other processes took over coreBusyLimit of the cores
// meanwhile: a step timed on shared cores passes and fails nothing.
func measuredDecode(t *testing.T, st *engine.Instance, prompt []int32, warm, n int) float64 {
	t.Helper()
	was, busyErr := readCoreTicks()
	lg, err := st.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	next, err := st.Sample(nil, lg)
	if err != nil {
		t.Fatal(err)
	}
	var ds []float64
	for i := range warm + n {
		t0 := time.Now()
		lg, err := st.Forward(next)
		if err != nil {
			t.Fatal(err)
		}
		if next, err = st.Sample(nil, lg); err != nil {
			t.Fatal(err)
		}
		if i >= warm {
			ds = append(ds, time.Since(t0).Seconds())
		}
	}
	slices.Sort(ds)
	if busyErr == nil {
		now, err := readCoreTicks()
		if err != nil {
			t.Fatal(err)
		}
		if p := now.foreign(was); p > coreBusyLimit {
			t.Skipf("NOT JUDGED, CORES BUSY: other processes took %.0f%% of this process's cores while the step was measured (limit %d%%), "+
				"so its %.3f ms passes and fails nothing; to judge it, run where they take %d%% or less (scripts/corebusy.py on the taskset list)",
				p, coreBusyLimit, ds[len(ds)/2]*1e3, coreBusyLimit)
		}
	}
	return ds[len(ds)/2]
}

// TestEstimateMatchesTheMeasuredStep holds the estimate of one decode step
// of a real model, every part on the CPU and every part on a card, each
// priced with the profile the engine prices that device with (the hardware
// table, cost.Known), to the step the engine runs there: within
// [stepLow, stepHigh] of the median measured token. The CPU arm's workers
// are the process's (taskset one socket's cores where the table's profile
// was probed on one).
func TestEstimateMatchesTheMeasuredStep(t *testing.T) {
	for _, file := range measuredModels() {
		t.Run(strings.TrimSuffix(file, ".jlm"), func(t *testing.T) {
			path := testmodels.Path(file)
			fresh.Must(t, path)
			if _, err := os.Stat(path); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS)", err)
			}
			host := measuredHost(t)
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			f := m.Composing()
			prompt := m.Vocab.Encode("The quick brown fox jumps over the lazy dog, and then it", true)
			const warm, n = 8, 32
			keys := len(prompt) + warm + n/2
			s := composer.Step{Rows: 1, Page: 64, Keys: keys}
			r := cost.Keep(composer.Default(), f)
			t.Run("cpu", func(t *testing.T) {
				st, err := engine.NewInstance(m, keys+n)
				if err != nil {
					t.Fatal(err)
				}
				defer st.Close()
				d := host.Device
				workers := len(sched.DecodeCores())
				d.Device = cpudev.Target(cpu.Probe().ISA(), workers)
				d.Device.Launch = host.Device.LaunchWords()
				got := measuredDecode(t, st, prompt, warm, n)
				est, err := cost.Estimate(r, f, s, func(composer.Part) cost.Device { return d })
				if err != nil {
					t.Fatal(err)
				}
				hold(t, host.Name, est, got)
			})
			t.Run("card", func(t *testing.T) {
				g, err := gpu.OpenWith(gpu.WithAdmit(testdevices.Admit()), gpu.WithDevices(testdevices.Like(t, "cuda:0")), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || g == nil {
					t.Skipf("NO CUDA DEVICE (%v)", err)
				}
				defer g.Close()
				card, p, ok := g.Priced(0)
				if !ok {
					t.Fatalf("no profile of %q in the hardware table", card)
				}
				st, err := engine.NewInstance(m, keys+n)
				if err != nil {
					t.Fatal(err)
				}
				defer st.Close()
				if err := st.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if st.GPULayers() != m.Cfg.NLayer || !st.HeadOnDevice() {
					t.Fatalf("%d of %d blocks on the card, head there %v", st.GPULayers(), m.Cfg.NLayer, st.HeadOnDevice())
				}
				got := measuredDecode(t, st, prompt, warm, n)
				est, err := cost.Estimate(r, f, s, func(composer.Part) cost.Device { return p.Device })
				if err != nil {
					t.Fatal(err)
				}
				hold(t, card, est, got)
			})
		})
	}
}

// hold holds estimate est to the measured step of got seconds.
func hold(t *testing.T, device string, est cost.Cost, got float64) {
	t.Helper()
	x := est.Seconds / got
	t.Logf("%s: estimate %.3f ms (%.1f MB, %d launches, mem %.3f compute %.3f chain %.3f wait %.3f launch %.3f ms), measured %.3f ms: %.2fx",
		device, est.Seconds*1e3, float64(est.Bytes)/1e6, est.Launches, est.MemSeconds*1e3, est.ComputeSeconds*1e3, est.ChainSeconds*1e3,
		est.WaitSeconds*1e3, est.LaunchSeconds*1e3, got*1e3, x)
	if x < stepLow || x > stepHigh {
		t.Errorf("%s: the estimate is %.2fx the measured step, outside [%.1f, %.1f]", device, x, stepLow, stepHigh)
	}
}

// TestBookTracksTheMeasuredStep measures a real model's decode step with
// its first k blocks on a card, for k at every quarter of its blocks, and
// holds a Book's prediction to tracking it better once it has observed the
// two ends (every block on the host, every block on the card): the mean
// error, relative to the step, of the placements it did not observe below
// its mean error before it observed any.
func TestBookTracksTheMeasuredStep(t *testing.T) {
	file := measuredModels()[0]
	path := testmodels.Path(file)
	fresh.Must(t, path)
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS)", err)
	}
	host := measuredHost(t)
	host.Device.Device = cpudev.Target(cpu.Probe().ISA(), len(sched.DecodeCores()))
	host.Device.Device.Launch = host.Device.LaunchWords()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	g, err := gpu.OpenWith(gpu.WithAdmit(testdevices.Admit()), gpu.WithDevices(testdevices.Like(t, "cuda:0")), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		t.Skipf("NO CUDA DEVICE (%v)", err)
	}
	defer g.Close()
	cardName, card, ok := g.Priced(0)
	if !ok {
		t.Fatalf("no profile of %q in the hardware table", cardName)
	}
	f := m.Composing()
	b, err := cost.NewBook(f)
	if err != nil {
		t.Fatal(err)
	}
	prompt := m.Vocab.Encode("The quick brown fox jumps over the lazy dog, and then it", true)
	const warm, n = 8, 32
	keys := len(prompt) + warm + n/2
	s := composer.Step{Rows: 1, Page: 64, Keys: keys}
	if err := b.Form(composer.Default(), s, host.Device, card.Device); err != nil {
		t.Fatal(err)
	}
	blocks := m.Cfg.NLayer
	type row struct {
		k        int
		head     bool
		measured float64
	}
	var rows []row
	for _, k := range []int{0, blocks / 4, blocks / 2, 3 * blocks / 4, blocks} {
		st, err := engine.NewInstance(m, keys+n)
		if err != nil {
			t.Fatal(err)
		}
		if k > 0 {
			if err := st.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if got := st.SetGPULayers(k); got != k {
				t.Fatalf("asked for %d blocks on the card, it holds %d", k, got)
			}
		}
		r := row{k: k, head: st.HeadOnDevice()}
		r.measured = measuredDecode(t, st, prompt, warm, n)
		st.Close()
		rows = append(rows, r)
	}
	errOf := func(r row) float64 {
		p := b.Price(b.FirstOn(r.k, r.head, host.Device, card.Device), s)
		return math.Abs(p.Seconds-r.measured) / r.measured
	}
	var before, after float64
	held := rows[1 : len(rows)-1]
	for _, r := range held {
		before += errOf(r) / float64(len(held))
	}
	for _, r := range []row{rows[0], rows[len(rows)-1]} {
		b.Observe(b.FirstOn(r.k, r.head, host.Device, card.Device), s, r.measured)
	}
	for _, r := range held {
		after += errOf(r) / float64(len(held))
	}
	for _, r := range rows {
		p := b.Price(b.FirstOn(r.k, r.head, host.Device, card.Device), s)
		t.Logf("k=%2d head on the card %v: measured %.3f ms, predicted %.3f ms (%d of %d parts formed, %d steps observed)",
			r.k, r.head, r.measured*1e3, p.Seconds*1e3, p.Formed, p.Parts, p.Observed)
	}
	t.Logf("held-out placements' mean error: %.1f%% before observing, %.1f%% after", before*100, after*100)
	if after >= before {
		t.Errorf("observing the ends left the held-out error at %.1f%%, from %.1f%%", after*100, before*100)
	}
}

// measuredHost is the hardware table's profile of this host. It is read after
// the model is found, so a host with no model reads MODEL MISSING first; a
// host with the model and no profile fails, since the profile is the gate's
// other half.
func measuredHost(t *testing.T) cost.Profile {
	t.Helper()
	name, err := probe.HostName()
	if err != nil {
		t.Fatal(err)
	}
	host, ok := cost.Known(name, runtime.GOARCH)
	if !ok {
		t.Fatalf("no profile of %q on %s in the hardware table (%s)", name, runtime.GOARCH, cost.HardwareCommand)
	}
	return host
}
