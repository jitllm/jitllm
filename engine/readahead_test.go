package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestReadAheadPassesOverTheCardsPages: with every block on the card, the
// host pages the card took are the hottest pages in no host memory -- so a
// read ahead into room the cache gains would spend that room on exactly the
// bytes the card already holds. The cache's residency hook is what stops it,
// and this gate asserts the count it stops by: every candidate passed over
// as a device's (CacheStats.ReadAheadElsewhere), no page read ahead at all.
//
// VIOLATION SIGNATURE. The second arm takes the hook out
// (SetElsewhere(nil), the state every binary was in before it was
// installed) and must read those pages: with no arm that reads them, "the
// guard works" and "there was nothing to read" are the same number
// (RULE 10, RULE 11d).
func TestReadAheadPassesOverTheCardsPages(t *testing.T) {
	path := cacheModel(t)
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			run := func(hook bool) (ahead, elsewhere int64, evicted uint64) {
				pc := NewPageCache(sched.Auto())
				defer pc.Close()
				if !pc.Cache().HasElsewhere() {
					t.Fatal("the cache went out with no residency hook (jlm.PageCache.SetElsewhere): " +
						"a read ahead then reads whatever the cards hold")
				}
				if !hook {
					pc.Cache().SetElsewhere(nil)
				}
				g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				m, err := model.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				st := testInstance(t, m, 64, WithKVF16(false), WithDevices(spec), WithPageCache(pc))
				defer st.Close()
				if err := st.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if st.devCount() != m.Cfg.NLayer {
					t.Fatalf("%d of %d blocks on the card: the pages this gate asks about are not the card's",
						st.devCount(), m.Cfg.NLayer)
				}
				lg, err := st.Prefill(m.Vocab.Encode("The capital of France is a city that", true))
				if err != nil {
					t.Fatal(err)
				}
				for range 4 {
					if lg, err = st.Forward(Greedy(lg)); err != nil {
						t.Fatal(err)
					}
				}
				if pc.Held() == 0 {
					t.Fatal("the cache holds none of the pages the card took: there is nothing for a read ahead to find")
				}
				// Empty the cache, so its pages are hot and in no host
				// memory, then give the room back: that is the state a read
				// ahead reads into (the bench's JITLLM_PC_COLD arm).
				pc.SetSize(sched.Mem{})
				evicted = pc.Held()
				pc.SetReadAhead(true)
				pc.SetSize(sched.Auto())
				pc.Cache().ReadAhead()
				c := pc.Stats().Counts
				return c.ReadAhead, c.ReadAheadElsewhere, evicted
			}
			ahead, elsewhere, evicted := run(true)
			t.Logf("with the hook: %d page(s) read ahead, %d passed over as the card's, %d byte(s) left in the cache after the evict",
				ahead, elsewhere, evicted)
			if evicted != 0 {
				t.Fatalf("the cache still holds %d bytes at size 0: the candidates are still in host memory", evicted)
			}
			blind, blindElse, _ := run(false)
			t.Logf("with no hook: %d page(s) read ahead, %d passed over", blind, blindElse)
			switch {
			case blind == 0:
				t.Fatal("the arm with no hook read no page ahead either: this gate compared two arms that both did nothing")
			case blindElse != 0:
				t.Fatalf("the arm with no hook passed %d page(s) over as a device's with no hook installed", blindElse)
			case elsewhere == 0:
				t.Errorf("the hook is installed and passed no page over, while the arm without it read %d: the guard never fired", blind)
			case ahead != 0:
				t.Errorf("%d page(s) read ahead with every block on the card: host memory was spent on bytes the card holds", ahead)
			}
		})
	}
}
