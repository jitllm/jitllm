package tune_test

import (
	"os"
	"runtime"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
	"github.com/jitllm/jitllm/model"
)

// TestTheEstimatorPricesTheSavedProfile prices a model on the host and on
// a card from the store's profiles: with the machine measured, at what the
// store saved, its estimate the saved profile's; with nothing saved, at the
// table's row of the hardware model, its estimate the table's; and a host
// the table holds no row of has no profile until it is measured.
func TestTheEstimatorPricesTheSavedProfile(t *testing.T) {
	name := "synth-ernie45.jlm"
	fresh.Must(t, testmodels.Path(name))
	if _, err := os.Stat(testmodels.Path(name)); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", testmodels.Path(name))
	}
	m, err := model.Open(testmodels.Path(name))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f := m.Composing()
	step := composer.Step{Rows: 1, Page: 64, Keys: 64}
	price := func(d cost.Device) float64 {
		c, err := cost.Estimate(composer.Default(), f, step, func(composer.Part) cost.Device { return d })
		if err != nil {
			t.Fatal(err)
		}
		if !(c.Seconds > 0) {
			t.Fatalf("priced %v", c.Seconds)
		}
		return c.Seconds
	}
	// What a V100's driver states of it, which is what pairs it with the
	// table's row of that hardware (cost.Row). Its name is carried for
	// messages and pairs nothing: a card stating only a name is a card
	// nothing is known of, and takes the derivation.
	a := v100("aa", "cuda13000")
	tableH, ok := cost.Known(tableHost(), runtime.GOARCH)
	tableC, ok2 := cost.Known(tableCard, "ptx")
	if !ok || !ok2 {
		t.Fatal("the table holds no row of the gate's host or card")
	}

	empty, _ := counted(tune.NewMemory(), tableHost(), 1e9)
	h, ok := empty.Host(nil)
	c, ok2 := empty.Card(a)
	if !ok || !ok2 || h.Device != tableH.Device || c.Device != tableC.Device {
		t.Fatal("with nothing saved the profiles are not the table's rows")
	}
	if price(h.Device) != price(tableH.Device) || price(c.Device) != price(tableC.Device) {
		t.Fatal("with nothing saved the estimate is not the table's")
	}

	e := tune.NewMemory()
	s, n := counted(e, tableHost(), 0)
	saveProfile(t, e, cpu.New(), a, tableH.Device, tableC.Device)
	if *n != [2]int{} {
		t.Fatalf("saving by hand probed %v", *n)
	}
	h, ok = s.Host(nil)
	c, ok2 = s.Card(a)
	if !ok || !ok2 || h.Device.Bandwidth != tableH.Device.Bandwidth/4 || c.Device.Bandwidth != tableC.Device.Bandwidth/4 {
		t.Fatalf("with the machine measured the profiles are %v and %v, not the saved", h.Device.Bandwidth, c.Device.Bandwidth)
	}
	for _, x := range [][2]cost.Device{{h.Device, tableH.Device}, {c.Device, tableC.Device}} {
		if saved, table := price(x[0]), price(x[1]); !(saved > table) {
			t.Fatalf("a profile four times slower priced %v against the table's %v", saved, table)
		}
	}

	unknown, n2 := counted(tune.NewMemory(), "A CPU no table holds", 3e10)
	if _, ok := unknown.Host(nil); ok {
		t.Fatal("a host the table holds no row of has a profile before it is measured")
	}
	if err := unknown.Measure(cpu.New(), nil, false); err != nil || *n2 != [2]int{1, 0} {
		t.Fatalf("probed %v (%v)", *n2, err)
	}
	if p, ok := unknown.Host(nil); !ok || p.Device.Bandwidth != 3e10 {
		t.Fatalf("the measured host is priced from %+v %v", p.Device, ok)
	}
}

// saveProfile saves host and card profiles four times slower than h and c
// at everything into e, as a probe that measured them would, through a
// store whose probes return them.
func saveProfile(t *testing.T, e tune.Entries, tg *cpu.Target, a backend.Device, h, c cost.Device) {
	t.Helper()
	h, c = slower(h), slower(c)
	s := tune.New(e,
		tune.WithProbes(func(*cpu.Target) (cost.Device, error) { return h, nil }, func(backend.Device) (cost.Device, error) { return c, nil }),
		tune.WithHostName(func() (string, error) { return tableHost(), nil }))
	if err := s.Measure(tg, []backend.Device{a}, false); err != nil {
		t.Fatal(err)
	}
}

// slower is d four times slower at every rate and launch.
func slower(d cost.Device) cost.Device {
	d.Bandwidth /= 4
	d.Thread /= 4
	d.Launch *= 4
	d.Floor *= 4
	for i := range d.Caches {
		d.Caches[i].Rate.Thread /= 4
		d.Caches[i].Rate.Total /= 4
	}
	for i := range d.Rates {
		d.Rates[i].Thread /= 4
		d.Rates[i].Total /= 4
	}
	d.Issue.Thread /= 4
	d.Issue.Total /= 4
	return d
}
