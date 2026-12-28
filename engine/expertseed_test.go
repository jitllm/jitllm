//go:build amd64 || arm64

package engine

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestPlacementFillsThePageSpaceInRankOrder holds a card's expert page space
// to being filled at the end of a placement from the saved expert use of the
// model's last instance: the fill is the pages the counts rank first, taken
// coldest first so the hottest are the last used, none of them a step's
// miss, and the same decode then misses fewer pages than one that starts
// empty. The violation is the same profile with its experts rotated, which
// fills as many pages and ranks none of them right: it must miss more than
// the ranked fill. The logits are the unseeded run's: a seeded page is the
// expert it is named for.
func TestPlacementFillsThePageSpaceInRankOrder(t *testing.T) {
	const file = "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf"
	path := testmodels.Path(file)
	if _, err := os.Stat(fixtureSource(path)); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
	}
	src := jlmOf(t, path)
	m, err := model.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	prompt := m.Vocab.Encode("The capital of France is", true)
	ids := prompt[:1]
	toks, _ := trainedToks(t, m, prompt, 2*expertSaveMin)
	toks = append(append([]int32(nil), prompt[1:]...), toks...)
	nExp, used := int(m.Cfg.NExpert), int(m.Cfg.NExpertUsed)
	moe := 0
	for li := range m.Cfg.NLayer {
		if m.Cfg.MoEAt(li) {
			moe++
		}
	}
	key, err := expertProfileKey(m.Container)
	if err != nil {
		t.Fatal(err)
	}
	m.Close()
	slots := max(used+1, nExp/4) * moe
	stream := gpu.WithConfig(func(c *gpu.Config) {
		c.StreamExperts, c.SpacePages, c.NoStreamWarm, c.SeedSpace = true, slots, true, true
	})
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			decode := func(store *tune.Store, opts ...Option) ([][]float32, gpu.Stats) {
				t.Helper()
				m, err := model.Open(src)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				got, st, _ := composedDecode(t, m, append([]Option{WithTuneStore(store), WithSplitSelection(false)}, opts...), dev, ids, toks, device.ComposedBlock, false, false, stream)
				if st.StreamBlocks < moe {
					t.Fatalf("%d blocks placed streamed of the %d mixtures: the configuration under test was not selected", st.StreamBlocks, moe)
				}
				return got, st
			}
			store := tune.New(tune.NewMemory())
			on := WithExpertProfile(true)
			_, first := decode(store, on)
			if first.SeededPages != 0 {
				t.Fatalf("a placement over an empty store filled %d pages", first.SeededPages)
			}
			want, empty := decode(store)
			if empty.SeededPages != 0 {
				t.Fatalf("a placement over a saved profile it was not told to read filled %d pages", empty.SeededPages)
			}
			got, seeded := decode(store, on)
			if seeded.SeededPages == 0 {
				t.Fatal("the placement filled no page from the saved profile: the configuration under test was not selected")
			}
			if seeded.SeededPages != len(seeded.SeedOrder) || seeded.SeededPages > slots {
				t.Fatalf("%d pages counted as seeded, %d in the order, of %d slots", seeded.SeededPages, len(seeded.SeedOrder), slots)
			}
			if !slices.IsSortedFunc(seeded.SeedOrder, func(a, b gpu.SeededPage) int { return int(a.Uses) - int(b.Uses) }) {
				t.Fatalf("the fill did not take the coldest pages first: %v", seeded.SeedOrder[:min(8, len(seeded.SeedOrder))])
			}
			if hot := seeded.SeedOrder[len(seeded.SeedOrder)-1].Uses; hot <= seeded.SeedOrder[0].Uses {
				t.Fatalf("the seeded pages' uses are all %d: the profile ranks nothing", hot)
			}
			worst := 0.0
			for i := range want {
				e := logitNMSE(want[i], got[i])
				if math.IsNaN(e) {
					t.Fatalf("step %d: NaN logits", i)
				}
				worst = max(worst, e)
			}
			if worst > 1e-10 {
				t.Fatalf("the seeded space's logits are %.3e from the empty space's", worst)
			}
			if seeded.StreamCacheMisses >= empty.StreamCacheMisses {
				t.Fatalf("the seeded space missed %d pages against the empty space's %d", seeded.StreamCacheMisses, empty.StreamCacheMisses)
			}

			// The violation: the profile with each block's experts rotated.
			raw, ok := store.Entries().Load(key)
			if !ok {
				t.Fatal("the profile is not under the key the engine reads")
			}
			var p expertProfile
			if err := json.Unmarshal(raw, &p); err != nil {
				t.Fatal(err)
			}
			for li := range p.Blocks {
				row := p.Counts[li*p.Experts : (li+1)*p.Experts]
				slices.Reverse(row)
				k := p.Experts / 3
				slices.Reverse(row[:k])
				slices.Reverse(row[k:])
			}
			if raw, err = json.Marshal(&p); err != nil {
				t.Fatal(err)
			}
			bad := tune.New(tune.NewMemory())
			if err := bad.Entries().Save(key, raw); err != nil {
				t.Fatal(err)
			}
			_, shuffled := decode(bad, on)
			if shuffled.SeededPages == 0 {
				t.Fatal("the rotated profile filled no page")
			}
			if shuffled.StreamCacheMisses <= seeded.StreamCacheMisses {
				t.Fatalf("a rotated profile missed %d pages against the ranked fill's %d: the gate cannot see the ranking", shuffled.StreamCacheMisses, seeded.StreamCacheMisses)
			}
			t.Logf("%d slots: %d pages seeded; misses %d seeded, %d empty, %d rotated; worst NMSE %.3e",
				slots, seeded.SeededPages, seeded.StreamCacheMisses, empty.StreamCacheMisses, shuffled.StreamCacheMisses, worst)
		})
	}
}
