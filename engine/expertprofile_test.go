//go:build amd64 || arm64

package engine

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// decodeFor runs a short prompt and n decode steps on a CPU instance of path
// over store, and returns the instance's expert uses before closing it.
func decodeFor(t *testing.T, path string, store *tune.Store, n int, opts ...Option) (uses []float64, tokens, seeded int) {
	t.Helper()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	toks := m.Vocab.Encode("The capital of France is Paris and the history of Europe is long.", true)
	opts = append([]Option{WithDevices("cpu"), WithTuneStore(store), WithExpertProfile(true)}, opts...)
	s := testInstance(t, m, len(toks)+n+1, opts...)
	seeded = s.ExpertProfileSeeded()
	lg, err := s.Prefill(toks)
	if err != nil {
		t.Fatal(err)
	}
	for range n {
		if lg, err = s.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
	}
	uses, tokens = s.ExpertUses()
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	return uses, tokens, seeded
}

// seededUses is the uses a fresh instance of path over store starts with,
// before any token: its seeded count and each layer's uses.
func seededUses(t *testing.T, path string, store *tune.Store, opts ...Option) (uses []float64, seeded int) {
	t.Helper()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	opts = append([]Option{WithDevices("cpu"), WithTuneStore(store), WithExpertProfile(true)}, opts...)
	s := testInstance(t, m, 8, opts...)
	defer s.Close()
	seeded = s.ExpertProfileSeeded()
	if seeded > 0 {
		uses, _ = s.ExpertUses()
	}
	return uses, seeded
}

// topExpert is the index of the largest of v's n values from at.
func topExpert(v []float64, at, n int) int {
	best := 0
	for i := 1; i < n; i++ {
		if v[at+i] > v[at+best] {
			best = i
		}
	}
	return best
}

// TestASavedExpertProfileSeedsTheNextInstance holds the saved profile to
// what it is for: an instance of the same weights opens with the counts the
// last one measured, each layer's hottest expert still among its hottest,
// and a profile of other weights, none, or a profile that is not this
// model's seeds nothing. The violation is the profile with its experts
// rotated, which a gate that only asks "was it seeded" would pass.
func TestASavedExpertProfileSeedsTheNextInstance(t *testing.T) {
	for _, name := range []string{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf"} {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			store := tune.New(tune.NewMemory())
			first, n, seeded := decodeFor(t, path, store, 3*expertSaveMin)
			if seeded != 0 {
				t.Fatalf("an instance over an empty store was seeded with %d experts", seeded)
			}
			if n < expertSaveMin || first == nil {
				t.Fatalf("the first instance counted %d tokens", n)
			}
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			nExpert, nLayer := int(m.Cfg.NExpert), m.Cfg.NLayer
			moe := make([]bool, nLayer)
			for li := range nLayer {
				moe[li] = m.Cfg.MoEAt(li)
			}
			m.Close()

			uses, seeded := seededUses(t, path, store)
			if seeded == 0 || uses == nil {
				t.Fatal("the saved profile seeded nothing: the configuration under test was not selected")
			}
			agree, layers := 0, 0
			for li := range nLayer {
				if !moe[li] {
					continue
				}
				layers++
				top := topExpert(first, li*nExpert, nExpert)
				// The saved top expert is among the seeded top three.
				rank := 0
				for e := range nExpert {
					if uses[li*nExpert+e] > uses[li*nExpert+top] {
						rank++
					}
				}
				if rank < 3 {
					agree++
				}
			}
			if agree*10 < layers*9 {
				t.Fatalf("the seeded counts kept the measured top expert in %d of %d layers", agree, layers)
			}
			t.Logf("seeded %d experts; the measured top expert is in the seeded top three of %d of %d layers", seeded, agree, layers)

			if _, off := seededUses(t, path, store, WithExpertProfile(false)); off != 0 {
				t.Fatalf("an instance told to keep no profile was seeded with %d experts", off)
			}
			if _, other := seededUses(t, path, tune.New(tune.NewMemory())); other != 0 {
				t.Fatalf("an instance over an empty store was seeded with %d experts", other)
			}

			// The violation: the same profile with every layer's experts
			// rotated by a third of them must no longer agree.
			f, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			key, err := expertProfileKey(f.Container)
			f.Close()
			if err != nil {
				t.Fatal(err)
			}
			raw, ok := store.Entries().Load(key)
			if !ok {
				t.Fatal("the profile is not under the key the engine reads")
			}
			var p expertProfile
			if err := json.Unmarshal(raw, &p); err != nil {
				t.Fatal(err)
			}
			rot := slices.Clone(p.Counts)
			for li := range nLayer {
				row := rot[li*nExpert : (li+1)*nExpert]
				slices.Reverse(row)
				k := nExpert / 3
				slices.Reverse(row[:k])
				slices.Reverse(row[k:])
			}
			p.Counts = rot
			raw, err = json.Marshal(&p)
			if err != nil {
				t.Fatal(err)
			}
			bad := tune.New(tune.NewMemory())
			if err := bad.Entries().Save(key, raw); err != nil {
				t.Fatal(err)
			}
			buses, bseeded := seededUses(t, path, bad)
			if bseeded == 0 {
				t.Fatal("the rotated profile seeded nothing")
			}
			agreeBad := 0
			for li := range nLayer {
				if !moe[li] {
					continue
				}
				top := topExpert(first, li*nExpert, nExpert)
				rank := 0
				for e := range nExpert {
					if buses[li*nExpert+e] > buses[li*nExpert+top] {
						rank++
					}
				}
				if rank < 3 {
					agreeBad++
				}
			}
			if agreeBad*10 >= layers*9 {
				t.Fatalf("a rotated profile still kept the measured top expert in %d of %d layers: the gate cannot see the order", agreeBad, layers)
			}
		})
	}
}
