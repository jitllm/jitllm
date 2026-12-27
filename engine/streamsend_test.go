package engine

import (
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestStreamedExpertsAreSentFromTheCache: every block of a mixture streamed
// through one card, the CPU not listed, under a host budget that holds the
// model, so the process's page cache holds every page once the prompt has
// read it. Over the tokens after the prompt each expert sheet the card
// uploads is sent from the cache's frame (jlm.Frames.LendFromSource), and no
// expert page is copied into the card's own frames first. On a backend that
// page-locks host memory for a card, the cache's expert frames are locked for
// it, so those sends are one transfer each.
//
// VIOLATION SIGNATURE. A card that copies each page from the cache into its
// staging frames and sends from there copies every expert page of every
// block again on every token: gpt-oss-20b on a V100 copied 92.93 GiB over a
// 2338-token prompt and 4 tokens, with 0.00 GiB of the cache page-locked.
func TestStreamedExpertsAreSentFromTheCache(t *testing.T) {
	for _, tc := range []struct {
		name string
		card uint64
	}{
		{"Qwen3-MOE-4x0.6B-Q4_K_M.gguf", 2},
		{"gpt-oss-20b-MXFP4.gguf", 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(tc.name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { streamedExpertsSentFromTheCache(t, path, spec, tc.card) })
			}
		})
	}
}

func streamedExpertsSentFromTheCache(t *testing.T, path, spec string, part uint64) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	weights, nl := m.WeightBytes(), m.Cfg.NLayer
	if m.Container.FirstExpertPage(0) < 0 && m.Container.FirstExpertPage(nl-1) < 0 {
		t.Fatalf("%s has no expert pages: the gate would prove nothing", path)
	}
	ds := spec + "=" + strconv.FormatUint(weights/part, 10)
	g, err := openGPU(t, gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithArena(weights))
	if err != nil || g == nil {
		noDevice(t, ds, err)
	}
	defer g.Close()
	pc := NewPageCache(sched.Auto())
	pc.ceiling = func(uint64) uint64 { return 2 * weights }
	defer pc.Close()
	st := testInstance(t, m, 256, WithKVF16(false), WithDevices(spec), WithPageCache(pc),
		WithPrefillChunk(16), WithPlacement(Placement{Rest: &Place{On: spec, Stream: true}}))
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if st.devCount() != nl {
		t.Fatalf("streamed %d of %d blocks on %s: %s", st.devCount(), nl, spec, g.Err())
	}
	logits, err := st.Prefill(m.Vocab.Encode(strings.Repeat("The capital of France is a city that many people visit every year. ", 3), true))
	if err != nil {
		t.Fatal(err)
	}
	lent0, copied0 := g.HostLent()
	ins0 := g.Stats().PageIns
	const ntok = 4
	for range ntok {
		if logits, err = st.Forward(Greedy(logits)); err != nil {
			t.Fatal(err)
		}
	}
	lent1, copied1 := g.HostLent()
	ps := g.Stats()
	lent, copied := lent1-lent0, copied1-copied0
	t.Logf("%s: over %d tokens, %d page-ins: %d bytes of expert sheets sent from the cache's frames, %d copied into the card's; "+
		"%d bytes of the cache page-locked in %v; cache %s",
		spec, ntok, ps.PageIns-ins0, lent, copied, ps.HostLocked, ps.HostLockTime, pc.Stats())
	if ps.PageIns-ins0 == 0 {
		t.Fatalf("no page-in over %d tokens: the blocks did not stream", ntok)
	}
	if lent == 0 {
		t.Fatalf("no expert sheet was sent from the cache's frames over %d tokens (%d bytes copied into the card's instead)", ntok, copied)
	}
	if copied != 0 {
		t.Errorf("%d bytes of expert pages the cache holds were copied into the card's frames before a send", copied)
	}
	if strings.HasPrefix(spec, "cuda") && ps.HostLocked == 0 {
		t.Errorf("none of the cache's expert frames is page-locked for %s, which registers host memory", spec)
	}
}
