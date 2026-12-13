package engine

import (
	"sync/atomic"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	jcost "github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/model"
)

// gateProbes is a tune store's probes for a gate, counted, each a fixed
// profile.
type gateProbes struct{ host, card atomic.Int64 }

func (p *gateProbes) options(name string) []tune.Option {
	return []tune.Option{
		tune.WithHostName(func() (string, error) { return name, nil }),
		tune.WithProbes(
			func(*cpu.Target) (jcost.Device, error) {
				p.host.Add(1)
				return jcost.Device{Device: composer.Device{Kind: composer.DeviceCPU, Slots: 6, Lanes: 8}, Bandwidth: 3e10, Launch: 2e-7}, nil
			},
			func(backend.Device) (jcost.Device, error) {
				p.card.Add(1)
				return jcost.Device{Device: composer.Device{Kind: composer.DeviceGPU, Slots: 80, Lanes: 32}, Bandwidth: 8e11, Launch: 5e-6}, nil
			}),
	}
}

// TestASecondStartReusesTheTuneStore makes an instance with a tune store
// over a directory, as a first start does: its CPU is measured once, at its
// first composition, and each card its tier opens once, at the open. A
// second start -- a new store over the same directory, a new instance, a
// new tier -- measures nothing; a host of another model measures its CPU;
// and an instance with no store measures nothing and keeps nothing.
func TestASecondStartReusesTheTuneStore(t *testing.T) {
	path, ok := existingModel(models()["stories260K"])
	if !ok {
		t.Fatal("stories260K is missing")
	}
	m, err := model.Open(jlmOf(t, path))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	dir := t.TempDir()
	start := func(name string, p *gateProbes) *tune.Store {
		s, err := tune.Open(dir, p.options(name)...)
		if err != nil {
			t.Fatal(err)
		}
		in := testInstance(t, m, 32, WithTuneStore(s))
		if _, err := in.Prefill([]int32{1, 2, 3}); err != nil {
			t.Fatal(err)
		}
		in.Close()
		return s
	}
	var first, second, other gateProbes
	start("gate host", &first)
	if first.host.Load() != 1 {
		t.Fatalf("the first start measured its CPU %d times, want once", first.host.Load())
	}
	start("gate host", &second)
	if second.host.Load() != 0 {
		t.Fatalf("the second start measured its CPU %d times, want none", second.host.Load())
	}
	start("another host", &other)
	if other.host.Load() != 1 {
		t.Fatalf("a host of another model measured its CPU %d times, want once", other.host.Load())
	}
	in := testInstance(t, m, 32)
	if _, err := in.Prefill([]int32{1, 2, 3}); err != nil {
		t.Fatal(err)
	}
	in.Close()

	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) {
			var a, b gateProbes
			open := func(p *gateProbes) {
				s, err := tune.Open(dir, p.options("gate host")...)
				if err != nil {
					t.Fatal(err)
				}
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithTuneStore(s)}, testTierOpts(t)...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				name, pr, ok := g.Priced(0)
				if !ok || pr.Device.Bandwidth != 8e11 {
					t.Fatalf("%s is priced from %+v %v, want the store's measurement", name, pr.Device, ok)
				}
			}
			open(&a)
			if a.card.Load() != 1 {
				t.Fatalf("the first open measured the card %d times, want once", a.card.Load())
			}
			open(&b)
			if b.card.Load() != 0 {
				t.Fatalf("the second open measured the card %d times, want none", b.card.Load())
			}
		})
	}
}
