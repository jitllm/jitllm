package engine

import (
	"math"
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAnExpertSpacePastTheBufferLimitReadsItsPages serves each mixture named
// by JITLLM_BIG_EXPERT_SPACE with every one of its experts asked of the
// card's page space, past what one buffer binds on a device that states a
// limit (backend.BufferLimited: Vulkan's maxStorageBufferRange, Metal's
// maxBufferLength). The space is one buffer and each plane of each block a
// view across its slots, so one past the limit binds short and reads pages
// that are not there; it must be cut to the slots the device binds
// (SpaceBounded, SpaceBound) and give the resident run's logits.
//
// A device that states no limit, or a mixture whose experts all fit in one
// buffer, crosses nothing: that subtest is skipped by name, and a run where
// none crossed fails as a gate that proved nothing.
//
// VIOLATION SIGNATURE. A space sized by the card's budget alone is asked at
// more slots than the device binds: SpaceBounded stays 0 and the logits read
// NaN or far from the resident run's.
func TestAnExpertSpacePastTheBufferLimitReadsItsPages(t *testing.T) {
	var names []string
	for n := range strings.SplitSeq(os.Getenv("JITLLM_BIG_EXPERT_SPACE"), ",") {
		if n != "" {
			names = append(names, n)
		}
	}
	crossed := 0
	for _, file := range names {
		t.Run(file, func(t *testing.T) {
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
			toks, _ := trainedToks(t, m, prompt, 24)
			toks = append(append([]int32(nil), prompt[1:]...), toks...)
			nExp, moe := int(m.Cfg.NExpert), 0
			for li := range m.Cfg.NLayer {
				if m.Cfg.MoEAt(li) {
					moe++
				}
			}
			m.Close()
			if nExp == 0 || moe == 0 {
				t.Fatalf("%s states no routed experts", file)
			}
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					decode := func(opts ...gpu.Option) ([][]float32, gpu.Stats) {
						t.Helper()
						m, err := model.Open(src)
						if err != nil {
							t.Fatal(err)
						}
						defer m.Close()
						got, st, _ := composedDecode(t, m, []Option{WithSplitSelection(false)}, dev, ids, toks, device.ComposedBlock, false, false, opts...)
						return got, st
					}
					want, _ := decode()
					got, st := decode(gpu.WithConfig(func(c *gpu.Config) {
						c.StreamExperts, c.SpacePages, c.NoStreamWarm = true, nExp*moe, true
					}))
					if st.StreamBlocks < moe {
						t.Fatalf("%d blocks placed streamed of the %d mixtures: the configuration under test was not selected", st.StreamBlocks, moe)
					}
					if st.SpaceBound == 0 {
						t.Skipf("%s states no buffer limit: nothing to cross", dev)
					}
					worst := 0.0
					for i := range want {
						worst = max(worst, logitNMSE(want[i], got[i]))
						if math.IsNaN(worst) {
							worst = math.NaN()
							break
						}
					}
					switch {
					case st.SpaceBytes > st.SpaceBound:
						t.Fatalf("a page space of %d bytes was made past the %d the device binds in one buffer: %.3e from the resident run's logits", st.SpaceBytes, st.SpaceBound, worst)
					case st.SpaceBounded == 0:
						t.Skipf("the %d experts of %d blocks fit in one buffer of %d bytes on %s: nothing crossed (widest space %d bytes)",
							nExp, moe, st.SpaceBound, dev, st.SpaceBytes)
					case !(worst <= 1e-10):
						t.Fatalf("the space cut to %d bytes under a %d-byte buffer is %.3e from the resident run's logits", st.SpaceBytes, st.SpaceBound, worst)
					}
					crossed++
					t.Logf("asked %d experts of %d blocks past the %d bytes one buffer binds: %d space(s) cut to %d slots, %d bytes, worst NMSE %.3e against the resident run",
						nExp, moe, st.SpaceBound, st.SpaceBounded, st.StreamCacheSize, st.SpaceBytes, worst)
				})
			}
		})
	}
	if crossed == 0 {
		testmodels.Missing(t, "no expert space crossed a device's buffer limit (JITLLM_BIG_EXPERT_SPACE=%q on %v): this gate proved nothing", names, stepDevices())
	}
}
