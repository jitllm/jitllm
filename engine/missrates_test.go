package engine

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"maps"
	"math"
	"os"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestProcessesOnOneStoreAgree: a process prices every missed step at the
// miss rates the tune store holds of the card (gpu's missRates, frozen), so
// processes on one saved store choose the same side for every step and give
// the same logits; a process on an empty store prices its steps at what
// they measure and keeps those rates at Close (keepMissRates).
// synth-hf-ergo, every block on the card, a space of one selection a block,
// the rates not stated. A first tier on an empty store runs a prompt and
// 16 tokens and keeps the rates it measured. Then 8 fresh tiers on stores
// holding those rates run the same: each is frozen at them
// (Stats.MissRatesFrozen), and their per-side counts and every logit are
// equal, bit for bit. A frozen tier keeps nothing at Close. A tier on a
// store holding a decode token's rates alone (as one kept before the phases
// were priced apart) is frozen at them for prompts too.
//
// VIOLATION SIGNATURE. The 8 tiers following their own measurements
// (WithMissLive, JITLLM_RATES_VIOLATION=1): "tier N was not frozen at the
// store's rates".
func TestProcessesOnOneStoreAgree(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { processesAgree(t, path, spec) })
	}
}

func processesAgree(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m); k < 2 || e <= k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, fewer than the experts, over two blocks", k, e, mix)
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	ids := make([]int32, 16)
	for i := range ids {
		ids[i] = int32(1 + 4*i)
	}
	type result struct {
		frozen     bool
		up, hosted [2]int
		logits     []byte
	}
	run := func(e *keptEntries, live bool) result {
		opts := []gpu.Option{gpu.WithDevices(spec), gpu.WithTuneStore(tune.New(e)), gpu.WithMissLive(live)}
		g, err := openGPU(t, append(opts, streamedSpace(splitSlots(m))...)...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		s := testInstance(t, m, len(prompt)+len(ids)+8, WithKVF16(false))
		defer s.Close()
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		var r result
		put := func(l []float32) {
			for _, v := range l {
				r.logits = binary.LittleEndian.AppendUint32(r.logits, math.Float32bits(v))
			}
		}
		l, err := s.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		put(l)
		for p, id := range ids {
			l, err := s.Forward(id)
			if err != nil {
				t.Fatalf("token %d: %v (%s)", p, err, g.Err())
			}
			put(l)
		}
		st := g.Stats()
		r.frozen, r.up, r.hosted = st.MissRatesFrozen, st.MissUploads, st.MissHosted
		return r
	}
	first := &keptEntries{m: map[tune.Key][]byte{}}
	run(first, false)
	kept := savedRates(t, first)
	if r := kept[""]; r.Up <= 0 || r.Host <= 0 {
		t.Fatalf("the tier on an empty store kept %v; want a decode token's upload and host rates both measured", kept)
	}
	t.Logf("kept: %v", kept)
	live := os.Getenv("JITLLM_RATES_VIOLATION") == "1"
	var want result
	for n := range 8 {
		e := copyEntries(t, first)
		r := run(e, live)
		t.Logf("tier %d: frozen %v, uploaded %v, hosted %v", n, r.frozen, r.up, r.hosted)
		switch {
		case !r.frozen:
			t.Fatalf("tier %d was not frozen at the store's rates", n)
		case n == 0:
			want = r
		case r.up != want.up || r.hosted != want.hosted:
			t.Fatalf("tier %d uploaded %v and hosted %v of its missed steps, tier 0 %v and %v", n, r.up, r.hosted, want.up, want.hosted)
		case !bytes.Equal(r.logits, want.logits):
			t.Fatalf("tier %d's logits differ from tier 0's", n)
		}
		if got := savedRates(t, e); !maps.Equal(got, kept) {
			t.Fatalf("frozen tier %d rewrote the store: %v; it held %v", n, got, kept)
		}
	}
	one := copyEntries(t, first)
	for k := range one.m {
		if k.Tuner == "gpu.miss.rates" && k.Shape != "" {
			delete(one.m, k)
		}
	}
	if r := run(one, live); !r.frozen {
		t.Fatalf("a tier on a store holding one phase's rates was not frozen at them in both phases")
	}
}

// keptEntries is a tune store's entries the gate can list.
type keptEntries struct {
	mu sync.Mutex
	m  map[tune.Key][]byte
}

func (e *keptEntries) Load(k tune.Key) ([]byte, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	b, ok := e.m[k]
	return b, ok
}

func (e *keptEntries) Save(k tune.Key, b []byte) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.m[k] = append([]byte(nil), b...)
	return nil
}

// missRatesKept is the miss rates a store holds of one phase.
type missRatesKept struct{ Up, Host float64 }

// savedRates is the miss rates e holds, by the key's shape (a phase).
func savedRates(t *testing.T, e *keptEntries) map[string]missRatesKept {
	t.Helper()
	e.mu.Lock()
	defer e.mu.Unlock()
	m := map[string]missRatesKept{}
	for k, b := range e.m {
		var v missRatesKept
		if k.Tuner == "gpu.miss.rates" && json.Unmarshal(b, &v) == nil {
			m[k.Shape] = v
		}
	}
	return m
}

// copyEntries is a fresh store holding what e holds.
func copyEntries(t *testing.T, e *keptEntries) *keptEntries {
	t.Helper()
	e.mu.Lock()
	defer e.mu.Unlock()
	c := &keptEntries{m: map[tune.Key][]byte{}}
	for k, b := range e.m {
		c.m[k] = append([]byte(nil), b...)
	}
	return c
}
