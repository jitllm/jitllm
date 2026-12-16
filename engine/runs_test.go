//go:build linux

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestCardsPlaceTheirRunsSideBySide: a model whose plan spreads it over two
// cards is placed with each card's run offered from a goroutine of its own
// (offerRuns), both cards' offers in flight at once, and lands as the same
// placement with the same answer as one offered a block at a time
// (WithRunsSideBySide(false)), logit for logit, the tuner pinned; both are
// held to the host in the card band. Each card's
// budget is three quarters of what the placement used on one card, so the
// plan takes both. A dense model and a mixture.
func TestCardsPlaceTheirRunsSideBySide(t *testing.T) {
	for _, name := range []string{"tinyllama-1.1b-q3_K_M.gguf", mixedSpaceModel} {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			ids := []int32{5, 11, 23, 41, 67, 89}
			opts := []Option{WithKVF16(false)}
			want := teacherForce(t, m, ids, opts...)
			two := testdevices.Take(t, 2, "cuda:0,cuda:1")
			one := func() uint64 {
				g, err := openGPU(t, gpu.WithDevices(two[0]), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || g == nil {
					noDevice(t, two[0], err)
				}
				defer g.Close()
				st := testInstance(t, m, len(ids)+1, opts...)
				defer st.Close()
				st.SetDeviceLayers(g, -1)
				if st.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("one card took %d of %d blocks: %v", st.GPULayers(), m.Cfg.NLayer, declineList(st))
				}
				return g.Budgets()[0].Used
			}()
			cap2 := one * 3 / 4
			arm := func(sideBySide bool) ([]int, [][]float32, int, int) {
				g, err := openGPU(t, gpu.WithDevices(two[0]+","+two[1]), gpu.WithDeviceTune(gpu.TuneOff),
					gpu.WithBudget(sched.Bytes(cap2)))
				if err != nil || g == nil {
					noDevice(t, two[0]+","+two[1], err)
				}
				defer g.Close()
				distinctCards(t, g)
				st := testInstance(t, m, len(ids)+1, append(opts, WithRunsSideBySide(sideBySide))...)
				defer st.Close()
				st.SetDeviceLayers(g, -1)
				placed := g.Placed()
				n, peak := st.RunsPlaced()
				if st.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("side by side %v: %d of %d blocks on the cards (%v): %v",
						sideBySide, st.GPULayers(), m.Cfg.NLayer, placed, declineList(st))
				}
				return placed, runIDs(t, st, ids), n, peak
			}
			placed, got, n, peak := arm(true)
			oPlaced, oGot, oN, _ := arm(false)
			t.Logf("%.1f MiB a card (one card used %.1f); blocks per card %v side by side (%d in runs, %d cards at once), %v one at a time",
				float64(cap2)/(1<<20), float64(one)/(1<<20), placed, n, peak, oPlaced)
			busy := 0
			for _, c := range placed {
				if c > 0 {
					busy++
				}
			}
			switch {
			case busy < 2:
				t.Fatalf("the plan put the blocks on %d card (%v): the configuration under test was not selected", busy, placed)
			case n == 0 || peak < 2:
				t.Fatalf("%d block(s) placed in runs, at most %d card(s) at once: the runs were not side by side", n, peak)
			case oN != 0:
				t.Fatalf("one at a time placed %d block(s) in runs", oN)
			case !sameInts(placed, oPlaced):
				t.Fatalf("side by side placed %v, one at a time %v", placed, oPlaced)
			}
			for _, a := range []struct {
				name string
				got  [][]float32
			}{{"side by side", got}, {"one at a time", oGot}} {
				worst, worstD := worstOf(want, a.got)
				t.Logf("%s vs the host: worst logit NMSE %.3e, worst |dlogit| %.4f", a.name, worst, worstD)
				if !(worst < cardBand) {
					t.Fatalf("%s disagrees with the host: NMSE %.3e, |dlogit| %.3f", a.name, worst, worstD)
				}
			}
			if worst, worstD := worstOf(oGot, got); worst != 0 || worstD != 0 {
				t.Fatalf("side by side and one at a time placed the same blocks on the same cards, and their logits differ: NMSE %.3e, |dlogit| %.4f", worst, worstD)
			}
		})
	}
}
