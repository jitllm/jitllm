package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestRestorePointsGiveWayOnAFullCard: a hybrid session sharing its history
// keeps the prefix cache's restore points on the card, in the room its
// history has not taken yet. The card's budget is what the same prompt and
// answer held without them, so the answer's history needs that room: the
// points give way to it (a point past the room reuses its block's oldest,
// and a shortage drops them, RecPointsDropped), no page of the history goes
// home, every block stays on the card, and the tokens are the solo run's.
// Before, a point took its room by paging out or moving a block, and
// nothing gave one back: here a block left the card, and on a nearly full
// card a streamed block's page-in found nothing to page out and failed the
// request.
func TestRestorePointsGiveWayOnAFullCard(t *testing.T) {
	dev := stepDevices()[0]
	p := testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.jlm")
	m, err := model.Open(p)
	if err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	defer m.Close()
	const ctx, n = 1024, 512
	prompt := make([]int32, 256)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % m.Cfg.NVocab)
	}
	place := func(g *gpu.GPU) *Instance {
		st := testInstance(t, m, ctx, withKVPage(kvKeyTile))
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if st.GPULayers() != m.Cfg.NLayer {
			st.Close()
			t.Skipf("CARD TOO SMALL: placed %d of %d blocks (%s) -- this gate proved nothing here",
				st.GPULayers(), m.Cfg.NLayer, g.Err())
		}
		return st
	}

	probe, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || probe == nil {
		noDevice(t, dev, err)
	}
	solo := place(probe)
	lg, err := solo.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := decodeIDs(t, solo, Greedy(lg), n)
	used := placedBytes(probe)
	solo.Close()
	probe.Close()

	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithBudget(sched.Bytes(used+1<<20)), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	st := place(g)
	defer st.Close()
	if err := st.SetCacheKey("recpoints/full-card"); err != nil {
		t.Fatal(err)
	}
	if err := st.ShareKV(NewSharedStore()); err != nil {
		t.Fatal(err)
	}
	if lg, err = st.PrefillCached(prompt); err != nil {
		t.Fatal(err)
	}
	kept := g.Stats().RecPointsKept
	got, _ := decodeIDs(t, st, Greedy(lg), n)
	s := g.Stats()
	t.Logf("budget %d MiB: %d restore points kept after the prompt, %d in all, %d dropped; %d history pages sent home; %d of %d blocks on the card",
		used>>20, kept, s.RecPointsKept, s.RecPointsDropped, s.KVEvictions, st.GPULayers(), m.Cfg.NLayer)
	switch {
	case kept == 0:
		t.Fatalf("no restore point was kept on the card: the gate exercised nothing (%s)", g.Err())
	case s.RecPointsKept <= kept:
		t.Fatalf("no restore point was kept past the prompt: the answer's history never met them")
	case s.KVEvictions != 0:
		t.Fatalf("%d history pages went home beside %d restore points: the points did not give way", s.KVEvictions, s.RecPointsKept)
	case st.GPULayers() != m.Cfg.NLayer:
		t.Fatalf("%d of %d blocks left on the card", st.GPULayers(), m.Cfg.NLayer)
	case !slices.Equal(got, want):
		t.Fatalf("with the points on the card %v\nsolo %v", got, want)
	}
}
