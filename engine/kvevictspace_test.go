package engine

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// historyBesideAStreamedMixture is the paging principle for a card's history
// beside a mixture whose experts page through the card's page space: a
// prompt in chunks of 400, 700, 400 and 700 rows and four steps after it,
// every block on the card streaming its experts through a space of a
// selection and a slot, squeezed after the second chunk to what the card
// holds and what the unsqueezed arm allocated besides its history from
// there, so the history grows only by sending its oldest pages home. The
// rows after the first page went home are within the eviction band of the
// unsqueezed arm's, which runs the same space and sends nothing home, and
// pick the same token where its margin is past the difference.
//
// Every block's form is cut where the host fills its experts (cutRun), and
// over a history with pages at home it reads that history in passes
// (streamRun): the gate asserts both, every block streaming and passes
// taken.
//
// VIOLATION SIGNATURE. A cut form that runs its passes' codes once, over
// the whole history, reads the dummy page where the evicted pages were and
// folds no pass (Stats.KVStreamPasses 0 with pages at home): the rows after
// the eviction read far outside the band, their tokens others.
func historyBesideAStreamedMixture(t *testing.T) {
	path := jlmOf(t, testmodels.Path(mixedSpaceModel))
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int32, 2200)
	for i := range prompt {
		prompt[i] = int32(10 + i*7%3000)
	}
	chunks := [][]int32{prompt[:400], prompt[400:1100], prompt[1100:1500], prompt[1500:]}
	decode := []int32{11, 23, 37, 41}
	slots := m.Cfg.NExpertUsed + 1
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			// run is an arm's logits after each chunk and step, and the pages
			// sent home by then.
			run := func(sq *evictSqueeze) ([][]float32, []int, gpu.Stats, evictSqueeze) {
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, streamedSpace(slots)...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				s := testInstance(t, m, len(prompt)+len(decode)+1, WithSplitSelection(false))
				defer s.Close()
				if err := s.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if s.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
				}
				var out [][]float32
				var home []int
				var got evictSqueeze
				var s0 gpu.Stats
				step := func(i int, f func() ([]float32, error)) {
					if i == 2 {
						s0 = g.Stats()
						got.mid = s0.KVBytes
						if sq != nil {
							if _, err := g.SetBudget(s0.BudgetUsed); err != nil {
								t.Fatal(err)
							}
							b := g.Stats()
							// The rows' walks (Stats.OptionalBytes) are left out: a
							// squeezed card gives them back before it sends a page home.
							if _, err := g.SetBudget(b.BudgetUsed - b.OptionalBytes + b.Slack + sq.rest); err != nil {
								t.Fatal(err)
							}
						}
					}
					l, err := f()
					if err != nil {
						t.Fatalf("row %d: %v (%s)", i, err, g.Err())
					}
					home = append(home, g.Stats().KVEvictions)
					out = append(out, append([]float32(nil), l...))
					if i >= 2 {
						st := g.Stats()
						got.rest = max(got.rest, evictRest(st)-min(evictRest(st), evictRest(s0)))
					}
				}
				for i, c := range chunks {
					step(i, func() ([]float32, error) { return s.Prefill(c) })
				}
				for i, id := range decode {
					step(len(chunks)+i, func() ([]float32, error) { return s.Forward(id) })
				}
				if s.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("%d of %d blocks on the card after the run: eviction must not move blocks home (%s)", s.GPULayers(), m.Cfg.NLayer, g.Err())
				}
				st := g.Stats()
				got.end = st.KVBytes
				return out, home, st, got
			}
			want, _, free, sq := run(nil)
			got, home, st, _ := run(&sq)
			t.Logf("a %d-slot space, %d of %d blocks streaming; squeezed after %d positions at %d bytes of history (%d at the end unsqueezed) and %d besides it: %d layer page(s) sent home, %d streamed passes (%d composed), %d misses",
				st.StreamCacheSize, st.Streaming, m.Cfg.NLayer, len(chunks[0])+len(chunks[1]), sq.mid, sq.end, sq.rest, st.KVEvictions, st.KVStreamPasses, st.ComposedStreamPasses, st.StreamCacheMisses)
			past := 0
			for r := range want {
				// A token may differ only where the unsqueezed arm's two best
				// are closer than the rows' largest logit difference twice.
				e, d, margin := logitNMSE(got[r], want[r]), 0.0, float64(topTwoMargin(want[r]))
				for i := range want[r] {
					d = max(d, math.Abs(float64(got[r][i]-want[r][i])))
				}
				id, wid := Greedy(got[r]), Greedy(want[r])
				t.Logf("row %d (%d page(s) home by then): NMSE %.3e, token %d / %d, largest difference %.3g, margin %.3g", r, home[r], e, id, wid, d, margin)
				if !(e <= evictNMSE) || id != wid && margin > 2*d {
					t.Errorf("row %d, %d page(s) home by then: NMSE %.3e from the unsqueezed arm (bound %.0e), token %d where it picks %d by a margin of %.3g",
						r, home[r], e, evictNMSE, id, wid, margin)
				}
				if home[r] > 0 {
					past++
				}
			}
			switch {
			case free.KVEvictions != 0:
				t.Fatalf("the unsqueezed arm sent %d page(s) home: not a reference", free.KVEvictions)
			case st.KVEvictions == 0:
				t.Fatal("no page sent home: the squeeze never bound")
			case st.KVStreamPasses == 0 || st.ComposedStreamPasses == 0:
				t.Fatalf("%d page(s) sent home and %d streamed passes (%d composed): the history at home was read without a pass",
					st.KVEvictions, st.KVStreamPasses, st.ComposedStreamPasses)
			case st.Streaming != m.Cfg.NLayer || st.SpaceBlocks != m.Cfg.NLayer:
				t.Fatalf("%d of %d blocks streaming, %d in the space: no form was cut where the host fills its experts", st.Streaming, m.Cfg.NLayer, st.SpaceBlocks)
			}
			if past == 0 {
				t.Fatal("no row ran after a page went home: the gate compared nothing evicted")
			}
		})
	}
}
