package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// oneSpaceModels is the mixtures the one-space gates run: a model with two or
// more mixture blocks and a selection of two or more.
func oneSpaceModels() []string {
	return []string{"synth-hf-ergo", mixedSpaceModel}
}

// mixedSpaceModel is a mixture whose blocks' banks are of more than one
// format (its recipe stores some blocks' down banks wider), so one space
// holds pages of several layouts.
const mixedSpaceModel = "Qwen3-MOE-4x0.6B-Q4_K_M.gguf"

// TestCardPagesShareOneSpace: a card's expert pages are one space for the
// model, not a cache per block. The mixture with every block on the card and
// its experts streamed into a space of K = 2k-1 sheets for a selection of k,
// fewer than two blocks' selections: every streamed block joins the one
// space, and a block that misses takes the least recently used slot
// whichever block's page it holds -- another block's
// (Stats.CrossBlockEvictions > 0), which a cache per block cannot take. The
// card's logits are the streamed card's without a space bit for bit (the
// space moves where a sheet is, not what is computed), and its greedy ids
// are the CPU's, teacher-forced (a real checkpoint's within the card's band
// of the CPU, cardBand).
//
// The space's size is stated (Config.SpacePages), not left to the
// budget: at placement the space takes the room before the projection's
// rows, the history's pool and the forms' per-sheet buffers do, so its size
// under a budget follows them rather than the budget; ordering those by use
// rate is the planner's.
//
// A block that leaves the card and comes back joins the space it left
// (spaceTakesABlockBack): one space is made, every streamed block in it.
//
// A block paged out at a step, under a budget one byte short of what the
// card holds (the mixed model, whose blocks page past the card's slack), pages its base alone and keeps its place in the space: its
// page-in reads the space at once, with no placement in between
// (spaceKeepsAPagedBlock). Pinning a streamed block pages nothing
// (StreamPageOuts 0); a page-out that leaves the space leaves the block on
// its plain bank (SpaceBlocks below Streaming) until a placement ends.
//
// VIOLATION SIGNATURE. A space per block (makeSpace giving each block a
// space of its own) leaves each block's misses to its own pages: the
// counter stays 0. A space per bank format leaves the mixed model's blocks
// of the other formats out of it (SpaceBlocks below Streaming, one format).
// A block placed after the space was made, left out of it, is the same
// shortfall after the move.
func TestCardPagesShareOneSpace(t *testing.T) {
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { cardPagesShareOneSpace(t, path, spec, name == mixedSpaceModel) })
				t.Run(spec+"/back", func(t *testing.T) { spaceTakesABlockBack(t, path, spec) })
				// synth-hf-ergo's blocks are 60 KB a base beside the card's
				// slack (Stats.Slack): a page-in's room is never made by
				// paging the others out, at any budget.
				if name == mixedSpaceModel {
					t.Run(spec+"/page-out", func(t *testing.T) { spaceKeepsAPagedBlock(t, path, spec) })
				}
			}
		})
	}
}

func cardPagesShareOneSpace(t *testing.T, path, spec string, mixed bool) {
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
	io := []Option{WithKVF16(false), WithSplitSelection(false)}
	cpu := func() [][]float32 {
		s := testInstance(t, m, len(ids)+8, io...)
		defer s.Close()
		out := make([][]float32, len(ids))
		for i, id := range ids {
			l, err := s.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = append([]float32(nil), l...)
		}
		return out
	}()
	plain, _ := oneSpaceRun(t, m, spec, len(ids)+8, ids, streamedSpace(-1), io...)
	got, st := oneSpaceRun(t, m, spec, len(ids)+8, ids, streamedSpace(2*k-1), io...)
	checkOneSpace(t, st, k, true)
	if mixed && st.SpaceFormats < 2 {
		t.Fatalf("one space holding %d bank format(s): the mixed model's blocks were not all in it", st.SpaceFormats)
	}
	if st.CacheBytes == 0 {
		t.Fatalf("a %d-sheet space holding no bytes on the card", st.StreamCacheSize)
	}
	for p := range ids {
		for i := range plain[p] {
			if plain[p][i] != got[p][i] {
				t.Fatalf("pos %d logit %d: %v in one space, %v on the plain bank", p, i, got[p][i], plain[p][i])
			}
		}
		// A real checkpoint's teacher-forced tokens can tie within the
		// card's band of the CPU, on the plain bank as in the space (bit
		// equal above): there the card is held to the band, not the id.
		if g, c := Greedy(got[p]), Greedy(cpu[p]); g != c && !mixed {
			t.Fatalf("pos %d: the card's greedy id %d, the CPU's %d", p, g, c)
		}
		if e := logitNMSE(got[p], cpu[p]); !(e <= cardBand) {
			t.Fatalf("pos %d: the card's logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
		}
	}
}

// checkOneSpace fails a card that did not run its streamed blocks out of one
// space of 2k-1 sheets, misses taking other blocks' pages. live says the
// instance is still open: the blocks in the space are read off the card
// then, and only the counters, which outlive it, after.
func checkOneSpace(t *testing.T, st gpu.Stats, k int, live bool) {
	t.Helper()
	t.Logf("%d streamed blocks, %d of them in %d space(s) of %d sheets, %d bytes, %d format(s), for a selection of %d: %d hits, %d misses, %d of them taking another block's page",
		st.Streaming, st.SpaceBlocks, st.SpacesMade, st.StreamCacheSize, st.CacheBytes, st.SpaceFormats, k, st.StreamCacheHits, st.StreamCacheMisses, st.CrossBlockEvictions)
	switch {
	case st.StreamBlocks < 2 || live && st.Streaming < 2:
		t.Fatalf("%d streamed blocks (%d now): one space needs two blocks to share it", st.StreamBlocks, st.Streaming)
	case st.SpacesMade != 1 || live && st.SpaceBlocks != st.Streaming:
		t.Fatalf("%d space(s) made, %d of %d streamed blocks in one: not one space every block shares", st.SpacesMade, st.SpaceBlocks, st.Streaming)
	case st.StreamCacheSize != 2*k-1 || st.CachesDropped != 0:
		t.Fatalf("a %d-sheet space, given back %d time(s): the run did not keep one space of %d sheets",
			st.StreamCacheSize, st.CachesDropped, 2*k-1)
	case st.StreamCacheMisses == 0:
		t.Fatal("no miss: the space was never asked for a slot")
	case st.CrossBlockEvictions == 0:
		t.Fatalf("%d misses and none took another block's page: each block caches in a space of its own", st.StreamCacheMisses)
	case st.StreamCacheHits == 0:
		// The order keeps the pages of the blocks the scan reaches next
		// (jlm.EvictsBefore): a space below two selections still hits.
		t.Fatalf("%d misses and no hit: the space gave up the pages the scan needs next", st.StreamCacheMisses)
	}
}

// streamedSpace is a card that streams every mixture block's experts into a
// page space of slots sheets, or none (-1).
func streamedSpace(slots int) []gpu.Option {
	return []gpu.Option{gpu.WithDeviceTune(gpu.TuneOff), gpu.WithConfig(func(c *gpu.Config) {
		c.StreamExperts, c.SpacePages = true, slots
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

// spaceTakesABlockBack moves the last block of a model whose every block
// streams into one space off the card and back: it joins the space the
// other blocks kept rather than one of its own.
func spaceTakesABlockBack(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k, n := m.Cfg.NExpertUsed, m.Cfg.NLayer
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, streamedSpace(2*k-1)...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, 24, WithKVF16(false), WithSplitSelection(false))
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	step := func(ids ...int32) {
		for _, id := range ids {
			l, err := s.Forward(id)
			if err != nil {
				t.Fatalf("Forward: %v (%s)", err, g.Err())
			}
			finite(t, "Forward", l)
		}
	}
	step(1, 5, 9, 13)
	before := g.Stats()
	if s.SetGPULayers(n-1) != n-1 {
		t.Fatalf("block %d did not leave the card (%s)", n-1, g.Err())
	}
	if gone := g.Stats(); gone.SpaceBlocks != before.SpaceBlocks-1 || gone.SpacesMade != 1 {
		t.Fatalf("block %d left the card: %d of %d blocks in the space, %d space(s) made, want %d and 1",
			n-1, gone.SpaceBlocks, before.SpaceBlocks, gone.SpacesMade, before.SpaceBlocks-1)
	}
	if s.SetGPULayers(n) != n {
		t.Fatalf("block %d did not come back to the card (%s)", n-1, g.Err())
	}
	step(17, 21, 25)
	st := g.Stats()
	t.Logf("after block %d left and came back: %d of %d streamed blocks in the space, %d space(s) made, %d hits, %d misses",
		n-1, st.SpaceBlocks, st.Streaming, st.SpacesMade, st.StreamCacheHits, st.StreamCacheMisses)
	if st.SpacesMade != 1 || st.SpaceBlocks != st.Streaming || st.SpaceBlocks != before.SpaceBlocks {
		t.Fatalf("%d space(s) made, %d of %d streamed blocks in one (%d before the move): the block that came back did not join the space",
			st.SpacesMade, st.SpaceBlocks, st.Streaming, before.SpaceBlocks)
	}
}

// spaceKeepsAPagedBlock runs a model whose every block streams into one
// space under a budget that pages blocks out at every step: each block paged
// out and in reads the space again at its page-in, the logits the space's
// without a budget bit for bit. Every miss uploads (uploadMisses): a miss
// the host ran would compute that expert on the CPU, and which pages miss
// differs between the two runs.
func spaceKeepsAPagedBlock(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k := m.Cfg.NExpertUsed
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45}
	io := []Option{WithKVF16(false)}
	opts := append([]gpu.Option{uploadMisses()}, streamedSpace(2*k-1)...)
	want, ws := oneSpaceRun(t, m, spec, len(ids)+8, ids, opts, io...)
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, opts...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, len(ids)+8, io...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if s.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
	}
	got := make([][]float32, len(ids))
	for i := range got {
		got[i] = make([]float32, len(want[i]))
	}
	step := func(i int) {
		l, err := s.Forward(ids[i])
		if err != nil {
			t.Fatalf("Forward: %v (%s)", err, g.Err())
		}
		copy(got[i], l)
	}
	step(0)
	step(1)
	full := g.Stats()
	if _, err := g.SetBudget(full.BudgetUsed - 1); err != nil {
		t.Fatal(err)
	}
	mid := g.Stats()
	for i := 2; i < 6; i++ {
		step(i)
	}
	warm := g.Stats()
	w := countAllocs(func() {
		for i := 6; i < len(ids); i++ {
			step(i)
		}
	})
	st := g.Stats()
	t.Logf("%d warm steps, %d page-ins: %d engine allocations", len(ids)-6, st.PageIns-warm.PageIns, w.engine)
	t.Logf("slack %d; budget %d: %d page-outs of streamed blocks, %d page-ins reading the space again; %d of %d streamed blocks in %d space(s), %d dropped; hits %d -> %d",
		full.Slack, full.BudgetUsed-1, st.StreamPageOuts, st.SpaceRejoins, st.SpaceBlocks, st.Streaming, st.SpacesMade, st.CachesDropped, mid.StreamCacheHits, st.StreamCacheHits)
	switch {
	case ws.SplitMisses != 0 || st.SplitMisses != 0:
		t.Fatalf("%d and %d misses ran on the host: the rates did not send every miss to the card", ws.SplitMisses, st.SplitMisses)
	case st.StreamPageOuts-mid.StreamPageOuts < len(ids)-2:
		t.Fatalf("%d page-outs of streamed blocks over %d steps: the budget paged no streamed block at a step", st.StreamPageOuts-mid.StreamPageOuts, len(ids)-2)
	case st.SpaceRejoins == 0:
		t.Fatalf("%d page-outs and no page-in read the space again", st.StreamPageOuts)
	case st.SpacesMade != 1 || st.CachesDropped != 0 || st.Streaming < 2 || st.SpaceBlocks != st.Streaming:
		t.Fatalf("%d of %d streamed blocks in the space, %d space(s) made, %d dropped: a paged block left the space",
			st.SpaceBlocks, st.Streaming, st.SpacesMade, st.CachesDropped)
	case st.StreamCacheHits == mid.StreamCacheHits:
		t.Fatalf("no hit after the budget: the paged blocks did not read the space")
	}
	for p := range ids {
		for i := range want[p] {
			if want[p][i] != got[p][i] {
				t.Fatalf("pos %d logit %d: %v paged, %v in the space unpaged", p, i, got[p][i], want[p][i])
			}
		}
	}
}
