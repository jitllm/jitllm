package engine

import (
	"encoding/json"
	"os"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// seededEntries is a tune store's entries that hold the miss rates seed for
// every card until a process saves its own.
type seededEntries struct {
	mu   sync.Mutex
	seed []byte
	m    map[tune.Key][]byte
}

func (e *seededEntries) Load(k tune.Key) ([]byte, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if b, ok := e.m[k]; ok {
		return b, true
	}
	if k.Tuner == "gpu.miss.rates" {
		return e.seed, true
	}
	return nil, false
}

func (e *seededEntries) Save(k tune.Key, b []byte) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.m[k] = append([]byte(nil), b...)
	return nil
}

// saved is the miss rates a process saved, false for none.
func (e *seededEntries) saved() (up, host float64, ok bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for k, b := range e.m {
		if k.Tuner != "gpu.miss.rates" {
			continue
		}
		var v struct{ Up, Host float64 }
		if json.Unmarshal(b, &v) == nil {
			return v.Up, v.Host, true
		}
	}
	return 0, 0, false
}

// TestMissRatesStartFromTheStore: a process prices its first missed steps
// at the miss rates the tune store holds of the card (gpu's primeMissRates),
// and saves the rates its steps measured there at Close, so two processes
// on one saved store make the same choices where neither has measured yet.
// synth-hf-ergo, every block on the card, a space of one selection a block,
// the rates not stated; the store holds an upload at 1 MB/s and the host at
// 1 TB/s. Each of two fresh tiers on a store of that content runs the same
// prompt and one token: both start primed (Stats.MissRatesPrimed), the
// token's steps run their misses on the host (the prompt measured only the
// upload), and the two tiers' counts for the token, uploaded and run on the
// host, are equal. The first tier's Close saves measured rates, neither
// the seed's.
//
// VIOLATION SIGNATURE. The second tier opened without the store
// (JITLLM_RATES_VIOLATION=1): "the second tier did not start from the
// store's rates".
func TestMissRatesStartFromTheStore(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { missRatesFromStore(t, path, spec) })
	}
}

func missRatesFromStore(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m); k < 2 || e <= k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, fewer than the experts, over two blocks", k, e, mix)
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	seed, err := json.Marshal(struct{ Up, Host float64 }{1e6, 1e12})
	if err != nil {
		t.Fatal(err)
	}
	type counts struct {
		primed     bool
		up, hosted int
	}
	run := func(e *seededEntries) counts {
		opts := []gpu.Option{gpu.WithDevices(spec)}
		if e != nil {
			opts = append(opts, gpu.WithTuneStore(tune.New(e)))
		}
		g, err := openGPU(t, append(opts, streamedSpace(splitSlots(m))...)...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		s := testInstance(t, m, len(prompt)+9, WithKVF16(false))
		defer s.Close()
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Prefill(prompt); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Forward(1); err != nil {
			t.Fatal(err)
		}
		st := g.Stats()
		c := counts{primed: st.MissRatesPrimed, up: st.MissUploads[0], hosted: st.MissHosted[0]}
		t.Logf("primed %v: the first token uploaded %d steps' misses and ran %d on the host", c.primed, c.up, c.hosted)
		return c
	}
	first := &seededEntries{seed: seed, m: map[tune.Key][]byte{}}
	second := &seededEntries{seed: seed, m: map[tune.Key][]byte{}}
	a := run(first)
	if os.Getenv("JITLLM_RATES_VIOLATION") == "1" {
		second = nil
	}
	b := run(second)
	switch {
	case !a.primed:
		t.Fatal("the first tier did not start from the store's rates")
	case !b.primed:
		t.Fatal("the second tier did not start from the store's rates")
	case a.hosted == 0:
		t.Fatalf("the first token ran no misses on the host, the store pricing the host's rate a million times the upload's")
	case a != b:
		t.Fatalf("two tiers on one store: the first token uploaded %d steps' misses and ran %d on the host on the first, %d and %d on the second", a.up, a.hosted, b.up, b.hosted)
	}
	up, host, ok := first.saved()
	if !ok || up <= 0 || host <= 0 || up == 1e6 || host == 1e12 {
		t.Fatalf("the first tier's Close kept %v: upload %.3g B/s, host %.3g B/s; want both measured", ok, up, host)
	}
	t.Logf("kept: upload %.3g B/s, host %.3g B/s", up, host)
}
