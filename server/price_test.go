package server

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestPlacementPricesEveryK prices a model's first k blocks on its card for
// every k, in milliseconds, before and after a generate: the generate's
// decode steps are observed in the model's price book and move its prices.
//
// VIOLATION SIGNATURE. A generate whose decode is not observed
// (LoadedModel.observe not called) leaves the book with no step seen.
func TestPlacementPricesEveryK(t *testing.T) {
	card := testdevices.Take(t, 1, "cuda:0")
	store, err := tune.Open(t.TempDir(), tune.WithLog(testLog{t}), tableProbes())
	if err != nil {
		t.Fatal(err)
	}
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, TuneStore: store}))
	t.Cleanup(e.Close)
	lm := e.mustLoad(t, "a", "Qwen3-0.6B-Q8_0.jlm", card[0])
	price := func() []float64 {
		t0 := time.Now()
		ps, err := e.PlacementPrices("a", 64)
		if err != nil {
			t.Fatal(err)
		}
		took := time.Since(t0)
		if n := int(lm.m.Cfg.NLayer) + 1; len(ps) != n {
			t.Fatalf("%d prices, want one for each of k = 0..%d", len(ps), n-1)
		}
		if took > 50*time.Millisecond {
			t.Errorf("pricing %d placements took %v", len(ps), took)
		}
		out := make([]float64, len(ps))
		for k, p := range ps {
			out[k] = p.Seconds
		}
		t.Logf("%d placements in %v: k=0 %.3f ms, k=%d %.3f ms, %d steps observed", len(ps), took, out[0]*1e3, len(ps)-1, out[len(out)-1]*1e3, ps[0].Observed)
		return out
	}
	before := price()
	err = e.Generate(context.Background(), GenerateOptions{ModelID: "a",
		Prompt: Prompt{Kind: PromptText, Text: "Once upon a time"}, MaxTokens: 2 * observedTokens},
		func(Event) error { return nil })
	if err != nil {
		t.Fatal(err)
	}
	b, err := lm.book()
	if err != nil {
		t.Fatal(err)
	}
	if b.Observed() == 0 {
		t.Fatalf("a generate of %d tokens left no step observed", 2*observedTokens)
	}
	after := price()
	if after[len(after)-1] == before[len(before)-1] {
		t.Errorf("the observed step left the card's price at %.3f ms", after[len(after)-1]*1e3)
	}
}

// TestTheBookStartsWhereTheLastRunLeftIt has a model observe a generate's
// decode with a tune store, which keeps the book's scale of each device the
// decode ran on; a second engine over the same store starts the model's book at
// those scales before it observes a step, and one with no store at none.
//
// VIOLATION SIGNATURE. A book that does not take the store's scales
// (priorScales not called) starts with none.
func TestTheBookStartsWhereTheLastRunLeftIt(t *testing.T) {
	card := testdevices.Take(t, 1, "cuda:0")
	dir := t.TempDir()
	run := func(store bool, generate bool) *cost.Book {
		c := Config{Version: "test", NoMemCache: true}
		if store {
			s, err := tune.Open(dir, tune.WithLog(testLog{t}), tableProbes())
			if err != nil {
				t.Fatal(err)
			}
			c.TuneStore = s
		}
		e := New(admitConfig(c))
		defer e.Close()
		lm := e.mustLoad(t, "a", "Qwen3-0.6B-Q8_0.jlm", card[0])
		b, err := lm.book()
		if err != nil {
			t.Fatal(err)
		}
		if generate {
			err := e.Generate(context.Background(), GenerateOptions{ModelID: "a",
				Prompt: Prompt{Kind: PromptText, Text: "Once upon a time"}, MaxTokens: 2 * observedTokens},
				func(Event) error { return nil })
			if err != nil {
				t.Fatal(err)
			}
			if b.Observed() == 0 {
				t.Fatal("the generate left no step observed")
			}
		}
		return b
	}
	first := run(true, true).Scales()
	if len(first) == 0 {
		t.Fatal("the first run's book scales no device")
	}
	second := run(true, false)
	if second.Observed() != 0 {
		t.Fatal("the second run observed a step before it generated")
	}
	got := second.Scales()
	if len(got) != len(first) {
		t.Fatalf("the second run's book starts at %v, want the first's %v", got, first)
	}
	for d, sc := range first {
		if g, ok := got[d]; !ok || math.Abs(g.Scale-min(max(sc.Scale, 0.1), 10)) > 1e-9 || g.Steps != sc.Steps {
			t.Fatalf("the second run's book starts %+v at %+v, want the first's %+v; it starts %+v", d, g, sc, got)
		}
	}
	if s := run(false, false).Scales(); len(s) != 0 {
		t.Fatalf("with no store the book starts at %v", s)
	}
}

// testLog is a tune store's log in a test's.
type testLog struct{ t *testing.T }

func (l testLog) Write(b []byte) (int, error) {
	l.t.Log(strings.TrimSpace(string(b)))
	return len(b), nil
}

// tableProbes measures each device as a hardware table row: the price gates
// need a profile that is the same at each start, which a probe under the
// race detector need not measure. A model the table holds no row of takes a
// row of its API, a card of an API with none a CUDA card's: these gates read
// what the book does with a profile, not the figures in it.
func tableProbes() tune.Option {
	row := func(name string, apis ...string) (cost.Device, error) {
		if p, ok := cost.Known(name, apis[0]); ok {
			return p.Device, nil
		}
		for _, api := range apis {
			for _, p := range cost.Hardware() {
				if p.API == api {
					return p.Device, nil
				}
			}
		}
		return cost.Device{}, fmt.Errorf("the table holds no row of %s", apis[0])
	}
	return tune.WithProbes(
		func(*cpu.Target) (cost.Device, error) {
			name, err := probe.HostName()
			if err != nil {
				return cost.Device{}, err
			}
			return row(name, runtime.GOARCH)
		},
		func(d backend.Device) (cost.Device, error) {
			return row(probe.GPUName(d), d.API(), "ptx")
		})
}
