package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// oneSpaceModels is the mixtures the one-space gates run: a model with two or
// more mixture blocks of one sheet shape and a selection of two or more.
func oneSpaceModels() []string { return []string{"synth-hf-ergo"} }

// TestCardPagesShareOneSpace: a card's expert pages are one space for the
// model, not a cache per block. The mixture with every block on the card and
// its experts streamed into a space of K = 2k-1 sheets for a selection of k,
// fewer than two blocks' selections: every streamed block joins the one
// space, and a block that misses takes the least recently used slot
// whichever block's page it holds -- another block's
// (Stats.CrossBlockEvictions > 0), which a cache per block cannot take. The
// card's logits are the streamed card's without a space bit for bit (the
// space moves where a sheet is, not what is computed), and its greedy ids
// are the CPU's, teacher-forced.
//
// The space's size is stated (Config.StreamCacheSlots), not left to the
// budget: at placement the space takes the room before the projection's
// rows, the history's pool and the forms' per-sheet buffers do, so its size
// under a budget follows them rather than the budget; ordering those by use
// rate is the planner's.
//
// VIOLATION SIGNATURE. A space per block (sizeAutoCaches giving each block a
// space of its own) leaves each block's misses to its own pages: the
// counter stays 0.
func TestCardPagesShareOneSpace(t *testing.T) {
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { cardPagesShareOneSpace(t, path, spec) })
			}
		})
	}
}

func cardPagesShareOneSpace(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k := m.Cfg.NExpertUsed
	if k < 2 || 2*k-1 > m.Cfg.NExpert {
		t.Fatalf("the fixture routes %d of %d experts; the gate needs 2 <= k and 2k-1 experts", k, m.Cfg.NExpert)
	}
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61}
	io := []Option{WithKVF16(false), WithStreamTrial(false)}
	cpuIDs := func() []int32 {
		s := testInstance(t, m, len(ids)+8, io...)
		defer s.Close()
		out := make([]int32, len(ids))
		for i, id := range ids {
			l, err := s.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = Greedy(l)
		}
		return out
	}()
	plain, _ := oneSpaceRun(t, m, spec, len(ids)+8, ids, streamedSpace(-1), io...)
	got, st := oneSpaceRun(t, m, spec, len(ids)+8, ids, streamedSpace(2*k-1), io...)
	checkOneSpace(t, st, k)
	if st.CacheBytes == 0 {
		t.Fatalf("a %d-sheet space holding no bytes on the card", st.StreamCacheSize)
	}
	for p := range ids {
		for i := range plain[p] {
			if plain[p][i] != got[p][i] {
				t.Fatalf("pos %d logit %d: %v in one space, %v on the plain bank", p, i, got[p][i], plain[p][i])
			}
		}
		if g := Greedy(got[p]); g != cpuIDs[p] {
			t.Fatalf("pos %d: the card's greedy id %d, the CPU's %d", p, g, cpuIDs[p])
		}
	}
}

// checkOneSpace fails a card that did not run its streamed blocks out of one
// space of 2k-1 sheets, misses taking other blocks' pages. It reads the
// counters, which outlive the instance.
func checkOneSpace(t *testing.T, st gpu.Stats, k int) {
	t.Helper()
	t.Logf("%d streamed blocks, a %d-sheet space of %d bytes for a selection of %d: %d hits, %d misses, %d of them taking another block's page",
		st.StreamBlocks, st.StreamCacheSize, st.CacheBytes, k, st.StreamCacheHits, st.StreamCacheMisses, st.CrossBlockEvictions)
	switch {
	case st.StreamBlocks < 2:
		t.Fatalf("%d streamed blocks: one space needs two blocks to share it", st.StreamBlocks)
	case st.StreamCacheSize != 2*k-1 || st.CachesDropped != 0:
		t.Fatalf("a %d-sheet space, given back %d time(s): the run did not keep one space of %d sheets",
			st.StreamCacheSize, st.CachesDropped, 2*k-1)
	case st.StreamCacheMisses == 0:
		t.Fatal("no miss: the space was never asked for a slot")
	case st.CrossBlockEvictions == 0:
		t.Fatalf("%d misses and none took another block's page: each block caches in a space of its own", st.StreamCacheMisses)
	}
}

// streamedSpace is a card that streams every mixture block's experts into a
// page space of slots sheets, or none (-1).
func streamedSpace(slots int) []gpu.Option {
	return []gpu.Option{gpu.WithDeviceTune(gpu.TuneOff), gpu.WithConfig(func(c *gpu.Config) {
		c.StreamExperts, c.StreamCacheSlots = true, slots
	})}
}

// oneSpaceRun is the logits of ids, teacher-forced, on an instance of maxSeq
// positions with every block on the card, and the card's counters.
func oneSpaceRun(t *testing.T, m *model.Model, spec string, maxSeq int, ids []int32, opts []gpu.Option, io ...Option) ([][]float32, gpu.Stats) {
	t.Helper()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, opts...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, maxSeq, io...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if s.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
	}
	out := make([][]float32, len(ids))
	for i, id := range ids {
		l, err := s.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = append([]float32(nil), l...)
	}
	return out, g.Stats()
}
