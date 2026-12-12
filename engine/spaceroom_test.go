package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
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
	prompt := make([]int32, 2200)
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
			// The room the blocks leave, and as many pages as half the experts
			// take: the space is the room's, not the experts', and the
			// history's growth past 2048 positions takes slots from it without
			// a page of history leaving the card.
			k := m.Cfg.NExpertUsed
			stride := whole.CacheBytes / uint64(max(whole.StreamCacheSize, 1))
			pages := uint64(m.Cfg.NExpert*m.Cfg.NLayer) / 2
			if whole.StreamCacheSize != m.Cfg.NExpert*m.Cfg.NLayer || whole.SpaceShrinks != 0 {
				t.Fatalf("the unbudgeted space holds %d of %d pages, shrunk %d time(s): not a reference", whole.StreamCacheSize, m.Cfg.NExpert*m.Cfg.NLayer, whole.SpaceShrinks)
			}
			budget := whole.BudgetUsed - whole.CacheBytes + pages*stride
			got, placed, st := run(append(streamedSpace(0), gpu.WithBudget(sched.Bytes(budget))))
			t.Logf("budget %d: placed with a space of %d of %d pages (%d-byte slots); after %d positions %d bytes held in the space, %d shrink(s), %d block(s) dropped, %d of %d streamed blocks in it; hits %d -> %d, %d forms asked at a step",
				budget, placed.StreamCacheSize, m.Cfg.NExpert*m.Cfg.NLayer, stride, len(prompt)+len(decode), st.CacheBytes, st.SpaceShrinks, st.CachesDropped,
				st.SpaceBlocks, st.Streaming, placed.StreamCacheHits, st.StreamCacheHits, st.UnformedAtStep)
			switch {
			case placed.SpacesMade == 0 || placed.StreamCacheSize <= 2*k:
				t.Fatalf("placement made %d space(s) of %d pages: the context's history kept the space out", placed.SpacesMade, placed.StreamCacheSize)
			case st.KVEvictions != 0:
				t.Fatalf("%d history pages sent to the host: the space did not give the history its slots", st.KVEvictions)
			case st.SpaceShrinks == 0:
				t.Fatalf("a %d-position prompt beside a %d-page space took no slot back: the gate never charged the space", len(prompt), placed.StreamCacheSize)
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

// TestAStreamedMixtureComposesEachBlockOnce: a mixture whose experts page
// through the card's page space, under a budget the head and the space
// share, composes each block once on the card at placement (Stats.
// BlockForms): its forms are made over the space at its offer, at the
// sheets every space of its slot is formed at, so sizing the space once the
// head has its room, and every shrink after, composes nothing. Blocks moved
// to the CPU and back compose nothing more on the card, which kept their
// code, and a prompt and its decode compose nothing.
//
// Its prompt forms are as many as a card with no space makes (Stats.
// PromptForms): none is made over its plain bank as well.
//
// VIOLATION SIGNATURE. Forming a streamed block over its plain bank at its
// offer and again over the space made when placement closes composes it
// twice (BlockForms 2), and the forms over the plain bank are never read.
// Joining the space after the block's prompt forms are asked makes them
// twice (PromptForms twice the plain card's).
func TestAStreamedMixtureComposesEachBlockOnce(t *testing.T) {
	path := jlmOf(t, testmodels.Path(mixedSpaceModel))
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	nl := m.Cfg.NLayer
	prompt := make([]int32, 300)
	for i := range prompt {
		prompt[i] = int32(10 + i*7%3000)
	}
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			open := func(opts ...gpu.Option) *gpu.GPU {
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, opts...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				return g
			}
			// The prompt forms of each block on a card with no space: as many
			// as a block formed over the space has.
			g := open(streamedSpace(-1)...)
			s := testInstance(t, m, 4096)
			if err := s.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			plain := g.Stats().PromptForms
			s.Close()
			g.Close()
			// The room the blocks and the head leave, measured with a space of
			// every expert, and a third of the experts' pages beside it.
			g = open(streamedSpace(0)...)
			s = testInstance(t, m, 4096)
			if err := s.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			whole, head := g.Stats(), s.HeadOnDevice()
			s.Close()
			g.Close()
			if whole.StreamCacheSize == 0 || !head {
				t.Fatalf("the unbudgeted placement made a space of %d pages, the head on the card %v: not a reference", whole.StreamCacheSize, head)
			}
			stride := whole.CacheBytes / uint64(whole.StreamCacheSize)
			budget := whole.BudgetUsed - whole.CacheBytes + uint64(m.Cfg.NExpert*nl/3)*stride

			g = open(append(streamedSpace(0), gpu.WithBudget(sched.Bytes(budget)))...)
			defer g.Close()
			s = testInstance(t, m, 4096)
			defer s.Close()
			if err := s.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if s.GPULayers() != nl || !s.HeadOnDevice() {
				t.Fatalf("%d of %d blocks on %s, the head on the card %v (%s)", s.GPULayers(), nl, spec, s.HeadOnDevice(), declinesOf(g.Stats()))
			}
			st0 := g.Stats()
			t.Logf("budget %d: a space of %d pages (%d-byte slots), %d made, %d head(s) from the space, %d streamed blocks in it; %d forms composed, block forms %v, prompt forms %v (%v with no space)",
				budget, st0.StreamCacheSize, stride, st0.SpacesMade, st0.SpaceYields, st0.SpaceBlocks, st0.PartsFormed, st0.BlockForms, st0.PromptForms, plain)
			if st0.SpaceBlocks != nl || st0.Streaming != nl {
				t.Fatalf("%d of %d streamed blocks in the space: the gate never formed a block over it", st0.SpaceBlocks, st0.Streaming)
			}
			forms := func(what string, want func(li int) int) {
				t.Helper()
				st := g.Stats()
				bf, pf := st.BlockForms, st.PromptForms
				for li := range nl {
					got, gotP, wantP := 0, 0, 0
					if li < len(bf) {
						got = bf[li]
					}
					if li < len(pf) {
						gotP = pf[li]
					}
					if li < len(plain) {
						wantP = plain[li]
					}
					if w := want(li); got != w || gotP != wantP*w {
						t.Fatalf("%s: block %d composed %d time(s) on the card and %d prompt form(s), want %d and %d (block forms %v, prompt forms %v; with no space %v)",
							what, li, got, gotP, w, wantP*w, bf, pf, plain)
					}
				}
			}
			forms("the placement", func(int) int { return 1 })
			// The upper half to the CPU and back: the card keeps a streamed
			// block's code while it is away (nn.CodeKeeper), so its return
			// composes nothing.
			lo, hi := nl/2, nl
			at, _ := s.DeviceOf(lo)
			if _, err := s.MoveBlocks(lo, hi, "cpu"); err != nil {
				t.Fatal(err)
			}
			for li := lo; li < hi; li++ {
				if on, _ := s.DeviceOf(li); on != "" && !onCPU(on) {
					t.Fatalf("block %d is on %q after a move to the CPU", li, on)
				}
			}
			if _, err := s.MoveBlocks(lo, hi, at); err != nil {
				t.Fatal(err)
			}
			for li := lo; li < hi; li++ {
				if on, _ := s.DeviceOf(li); on != at {
					t.Fatalf("block %d is on %q after a move back to %s", li, on, at)
				}
			}
			moved := func(int) int { return 1 }
			forms("the relocation", moved)
			if st := g.Stats(); st.SpaceBlocks != nl {
				t.Fatalf("%d of %d streamed blocks in the space after the relocation", st.SpaceBlocks, nl)
			}
			st1 := g.Stats()
			l, err := s.Prefill(prompt)
			if err != nil {
				t.Fatalf("Prefill: %v (%s)", err, g.Err())
			}
			for range 4 {
				if l, err = s.Forward(argmaxID(l)); err != nil {
					t.Fatalf("Forward: %v (%s)", err, g.Err())
				}
			}
			st := g.Stats()
			if f, u := st.PartsFormed-st1.PartsFormed, st.UnformedAtStep-st1.UnformedAtStep; f != 0 || u != 0 {
				t.Fatalf("a prompt and its decode composed %d form(s) and asked %d unformed: %s", f, u, g.Err())
			}
			forms("the prompt and its decode", moved)
			t.Logf("after the prompt: %d shrink(s), %d block(s) dropped, %d pages", st.SpaceShrinks, st.CachesDropped, st.StreamCacheSize)
		})
	}
}
