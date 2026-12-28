package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestAHybridOnACardResumesAtTheLastPoint: a hybrid's next turn, its prompt
// the last one with its newest tokens changed, resumes at the last spaced
// restore point below where the two part, every block on a card as on the
// host. The host's row loop keeps a point every recEvery positions; on a card
// a point is kept only where a chunk ends, so the chunk holding the prompt's
// last point ends at it.
//
// VIOLATION SIGNATURE: without that cut (prefill.go, lastRecPoint) the card
// keeps its last point at the chunk's end below it, and the second turn
// restores a chunk's width short of the host: 512 where the host takes 768.
func TestAHybridOnACardResumesAtTheLastPoint(t *testing.T) {
	p := testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", p)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const L, parts = 900, 880
	first := make([]int32, L)
	for i := range first {
		first[i] = int32(1000 + i*7)
	}
	second := append(append([]int32(nil), first[:parts]...), make([]int32, L-parts)...)
	for i := parts; i < L; i++ {
		second[i] = int32(2000 + i*3)
	}
	turns := func(t *testing.T, g *gpu.GPU) (int, int) {
		st := NewSharedStore()
		cpu := sharedCPU(t)
		var restored, every int
		for turn, prompt := range [][]int32{first, second} {
			s := testInstance(t, m, 4096, cpu)
			if g != nil {
				if err := s.SetDeviceLayers(g, -1); err != nil {
					t.Fatal(err)
				}
				if s.GPULayers() != m.Cfg.NLayer {
					t.Fatalf("PRECONDITION: %d of %d blocks on the card", s.GPULayers(), m.Cfg.NLayer)
				}
			}
			if err := s.SetCacheKey("hybrid-last-point"); err != nil {
				t.Fatal(err)
			}
			if err := s.ShareKV(st); err != nil {
				t.Fatal(err)
			}
			if _, err := s.PrefillCached(prompt); err != nil {
				t.Fatal(err)
			}
			if turn == 1 {
				restored, every = s.KVRestored(), s.recEvery()
			}
			s.Close()
		}
		return restored, every
	}
	check := func(t *testing.T, g *gpu.GPU) {
		restored, every := turns(t, g)
		t.Logf("the second turn restored %d of %d positions; the prompts part at %d, points every %d", restored, L, parts, every)
		if every <= 0 || parts/every*every%nn.MaxDevicePrefillChunk == 0 {
			t.Fatalf("PRECONDITION: points every %d put the last one below %d on a chunk's end: the gate cannot see the cut", every, parts)
		}
		if want := parts / every * every; restored != want {
			t.Fatalf("the second turn restored %d, want %d: the last point below where the prompts part", restored, want)
		}
	}
	t.Run("host", func(t *testing.T) { check(t, nil) })
	for _, spec := range stepDevices() {
		g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
		if err != nil || g == nil {
			t.Logf("%s: not present (%v)", spec, err)
			continue
		}
		t.Run(spec, func(t *testing.T) {
			defer g.Close()
			check(t, g)
		})
	}
}
