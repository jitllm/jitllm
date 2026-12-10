package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAPromptTakesOnlyTheSlotsItsHistoryNeeds: a card whose expert page
// space takes the room placement left, under a budget that holds fewer
// pages than the model's experts, runs a prompt whose history grows past
// the room the space left beside it (spaceRoom): the history takes back
// the slots it needs (shrinkSpace) and the blocks keep running out of the
// smaller space, through the forms placed over the space as first made.
// The logits, the prompt's and each decoded token's after it, are within
// the card's band of a space that holds every expert and never shrinks,
// and the space keeps pages: its blocks still hit.
//
// The space is sized beside the history the context is placed for
// (maxSeq), whose whole would not leave it room: it is made all the same.
//
// VIOLATION SIGNATURE. A space given back whole for the history's first
// growth (CachesDropped above 0, no space left); a space kept out by the
// whole context's history (no space made); a smaller space whose blocks
// ask for forms at its own slots (the step composes, UnformedAtStep).
func TestAPromptTakesOnlyTheSlotsItsHistoryNeeds(t *testing.T) {
	path := jlmOf(t, testmodels.Path(mixedSpaceModel))
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const maxSeq = 1 << 15
	prompt := make([]int32, 1100)
	for i := range prompt {
		prompt[i] = int32(10 + i*7%3000)
	}
	decode := []int32{11, 23, 37, 41}
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			run := func(opts []gpu.Option) ([][]float32, gpu.Stats, gpu.Stats) {
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, opts...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				s := testInstance(t, m, maxSeq, WithSplitSelection(false))
				defer s.Close()
				if err := s.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if s.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
				}
				placed := g.Stats()
				var out [][]float32
				for _, part := range [][]int32{prompt[:400], prompt[400:]} {
					l, err := s.Prefill(part)
					if err != nil {
						t.Fatalf("Prefill: %v (%s)", err, g.Err())
					}
					out = append(out, append([]float32(nil), l...))
					t.Logf("after %d positions: %d shrink(s), %d dropped, %d bytes in the space", s.Pos(), g.Stats().SpaceShrinks, g.Stats().CachesDropped, g.Stats().CacheBytes)
				}
				for _, id := range decode {
					l, err := s.Forward(id)
					if err != nil {
						t.Fatalf("Forward: %v (%s)", err, g.Err())
					}
					out = append(out, append([]float32(nil), l...))
				}
				st := g.Stats()
				t.Logf("arm: reserved prompt %d step %d, scratch %d -> %d bytes, budget used %d -> %d, cache %d -> %d bytes, misses up %v host %v, split steps %d, hits %d misses %d, unformed %d",
					placed.ReservedPrompt, placed.ReservedStep, placed.ScratchBytes, st.ScratchBytes, placed.BudgetUsed, st.BudgetUsed, placed.CacheBytes, st.CacheBytes,
					st.MissUploads, st.MissHosted, st.SplitSteps, st.StreamCacheHits, st.StreamCacheMisses, st.UnformedAtStep)
				return out, placed, st
			}
			want, whole, _ := run(streamedSpace(0))
			// The room the blocks leave, and as many pages as a third of the
			// experts take: the spaces are the room's, not the experts'. The
			// mixed model's pages come in more than one size, so a page is
			// their mean.
			k := m.Cfg.NExpertUsed
			stride := whole.CacheBytes / uint64(max(whole.SpaceSlots, 1))
			pages := uint64(m.Cfg.NExpert*m.Cfg.NLayer) / 3
			if whole.SpaceSlots != m.Cfg.NExpert*m.Cfg.NLayer || whole.SpaceShrinks != 0 {
				t.Fatalf("the unbudgeted spaces hold %d of %d pages, shrunk %d time(s): not a reference", whole.SpaceSlots, m.Cfg.NExpert*m.Cfg.NLayer, whole.SpaceShrinks)
			}
			budget := whole.BudgetUsed - whole.CacheBytes + pages*stride
			got, placed, st := run(append(streamedSpace(0), gpu.WithBudget(budget)))
			t.Logf("budget %d: placed with a space of %d of %d pages (%d-byte slots); after %d positions %d bytes held in the space, %d shrink(s), %d block(s) dropped, %d of %d streamed blocks in it; hits %d -> %d, %d forms asked at a step",
				budget, placed.SpaceSlots, m.Cfg.NExpert*m.Cfg.NLayer, stride, len(prompt)+len(decode), st.CacheBytes, st.SpaceShrinks, st.CachesDropped,
				st.SpaceBlocks, st.Streaming, placed.StreamCacheHits, st.StreamCacheHits, st.UnformedAtStep)
			switch {
			case placed.SpacesMade == 0 || placed.SpaceSlots <= 2*k:
				t.Fatalf("placement made spaces %d time(s), of %d pages: the context's history kept them out", placed.SpacesMade, placed.SpaceSlots)
			case st.SpaceShrinks == 0:
				t.Fatalf("a %d-position prompt beside a %d-page space took no slot back: the gate never charged the space", len(prompt), placed.SpaceSlots)
			case st.CachesDropped != 0 || st.SpaceBlocks != st.Streaming || st.CacheBytes == 0:
				t.Fatalf("%d block(s) dropped, %d of %d streamed blocks in the space, %d bytes held: the history's growth gave the space back whole",
					st.CachesDropped, st.SpaceBlocks, st.Streaming, st.CacheBytes)
			case st.UnformedAtStep != 0:
				t.Fatalf("%d forms asked at a step: the smaller space's blocks did not read the forms placement made", st.UnformedAtStep)
			case st.StreamCacheHits == placed.StreamCacheHits:
				t.Fatal("no hit after the space shrank: its blocks did not read it")
			}
			// A prompt whose pages miss the space runs its steps otherwise
			// than one whose pages it holds (a stated space of 24 pages, never
			// shrunk, is 2.7e-3 NMSE from the whole one at the prompt's end),
			// so the bar is the card's band, which a read of another slot's
			// expert leaves far behind.
			for p := range want {
				e := logitNMSE(got[p], want[p])
				t.Logf("row %d: NMSE %.3e from the whole space, greedy %d / %d", p, e, Greedy(got[p]), Greedy(want[p]))
				if !(e <= cardBand) {
					t.Fatalf("row %d: the shrunk space's logits %.3e NMSE from the whole one's (bound %.0e)", p, e, cardBand)
				}
			}
		})
	}
}
