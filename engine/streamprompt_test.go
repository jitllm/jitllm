package engine

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestStreamedExpertsTakeAPrompt prefills synth-gptoss, whose head is held
// in float on the card, with every block's routed experts streamed and no
// expert cache: a block's pages hold one row's selections, so a prompt's
// call is cut to calls of a row. The prompt runs on the card -- no block is
// declined or moved to the CPU, the streamed sheets were sent -- and agrees
// with the CPU within the card's band.
func TestStreamedExpertsTakeAPrompt(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("synth-gptoss.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	g, err := openGPU(t, gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.StreamExperts = true; c.SpacePages = -1 }))
	if err != nil || g == nil {
		noDevice(t, "cuda:0", err)
	}
	defer g.Close()
	ids := make([]int32, 13)
	for i := range ids {
		ids[i] = int32((1000 + i*7) % m.Cfg.NVocab)
	}
	st := testInstance(t, m, 64, WithExperts("card"))
	defer st.Close()
	if err := st.SetDeviceLayers(g, -1); err != nil {
		t.Fatal(err)
	}
	if n := st.GPULayers(); n != m.Cfg.NLayer {
		t.Fatalf("the card took %d of %d blocks: %v", n, m.Cfg.NLayer, st.DeviceDeclines())
	}
	before := g.Stats()
	got, err := st.Prefill(ids)
	if err != nil {
		t.Fatalf("the prompt on the card: %v (%s)", err, g.Err())
	}
	got = append([]float32(nil), got...)
	after := g.Stats()
	if st.GPULayers() != m.Cfg.NLayer || st.DeviceDemotions() != 0 {
		t.Fatalf("the prompt left %d of %d blocks on the card (%d demotions: %+v): %s", st.GPULayers(), m.Cfg.NLayer,
			st.DeviceDemotions(), st.Evacuations(), g.Err())
	}
	if sent := after.StreamGathered + after.StreamDirect - before.StreamGathered - before.StreamDirect; sent == 0 {
		t.Fatalf("the prompt sent no streamed sheet: the streamed path did not run")
	}
	ref := testInstance(t, m, 64, WithKVF16(false))
	defer ref.Close()
	want, err := ref.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	e, w := nmseOf(got, want)
	t.Logf("a %d-row prompt with streamed experts: %.3e NMSE from the CPU (worst logit %.3g)", len(ids), e, w)
	// The card census's band for a card against the CPU.
	const band = 5e-2
	if math.IsNaN(e) || !(e < band) {
		t.Fatalf("the streamed prompt is %.3e NMSE from the CPU (bound %.0e)", e, band)
	}
}

// TestAWholeSpaceTakesAPromptUncut prefills synth-gptoss with its experts
// streamed through a space of exactly one block's experts: fewer slots than
// the prompt's rows select, every expert a block has. A call fills each
// expert once however many rows select it, so the prompt is one call a
// mixture block -- a fill each -- not a call per slots' worth of
// selections, and it agrees with the CPU within the card's band.
func TestAWholeSpaceTakesAPromptUncut(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("synth-gptoss.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	e, k := int(m.Cfg.NExpert), int(m.Cfg.NExpertUsed)
	g, err := openGPU(t, gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.StreamExperts, c.SpacePages = true, e }))
	if err != nil || g == nil {
		noDevice(t, "cuda:0", err)
	}
	defer g.Close()
	ids := make([]int32, 3*e/k+1)
	for i := range ids {
		ids[i] = int32((1000 + i*7) % m.Cfg.NVocab)
	}
	st := testInstance(t, m, 64, WithExperts("card"))
	defer st.Close()
	if err := st.SetDeviceLayers(g, -1); err != nil {
		t.Fatal(err)
	}
	if n := st.GPULayers(); n != m.Cfg.NLayer {
		t.Fatalf("the card took %d of %d blocks: %v", n, m.Cfg.NLayer, st.DeviceDeclines())
	}
	before := g.Stats()
	if before.StreamCacheSize < e || before.StreamCacheSize >= len(ids)*k {
		t.Fatalf("the space holds %d pages, not between a block's %d experts and the prompt's %d selections: the configuration under test was not selected",
			before.StreamCacheSize, e, len(ids)*k)
	}
	got, err := st.Prefill(ids)
	if err != nil {
		t.Fatalf("the prompt on the card: %v (%s)", err, g.Err())
	}
	got = append([]float32(nil), got...)
	after := g.Stats()
	prompt, rows, blocks := after.StreamFills-before.StreamFills, after.StreamRowFills-before.StreamRowFills, mixtureBlocks(m)
	if rows == 0 {
		t.Fatalf("%d fills, none of several rows: the streamed space did not run", prompt)
	}
	if prompt != blocks {
		t.Fatalf("a %d-row prompt took %d fills (%d of several rows) over %d mixture blocks: its calls were cut below the space's %d pages",
			len(ids), prompt, rows, blocks, before.StreamCacheSize)
	}
	ref := testInstance(t, m, 64, WithKVF16(false))
	defer ref.Close()
	want, err := ref.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	n, w := nmseOf(got, want)
	t.Logf("a %d-row prompt over a space of %d pages, %d experts of %d a row: %d fills over %d mixture blocks; %.3e NMSE from the CPU (worst logit %.3g)",
		len(ids), before.StreamCacheSize, k, e, prompt, blocks, n, w)
	const band = 5e-2
	if math.IsNaN(n) || !(n < band) {
		t.Fatalf("the prompt is %.3e NMSE from the CPU (bound %.0e)", n, band)
	}
}

// TestAWideChunkFillsABlocksExpertsOnce prefills synth-gptoss, its experts
// streamed through a space of exactly one block's experts, with a prompt of
// more than two submissions' rows. The engine hands the card the prompt as
// one chunk, which the card runs a block at a time -- every piece of the
// chunk through a block before the next block -- so a block's experts are
// brought to the space once for the chunk. Run a piece at a time through
// every block, the space is given to the other blocks between a block's
// pieces and each piece fills them again. The prompt agrees with the CPU
// within the card's band either way.
func TestAWideChunkFillsABlocksExpertsOnce(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("synth-gptoss.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	e, k := int(m.Cfg.NExpert), int(m.Cfg.NExpertUsed)
	g, err := openGPU(t, gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.StreamExperts, c.SpacePages = true, e }))
	if err != nil || g == nil {
		noDevice(t, "cuda:0", err)
	}
	defer g.Close()
	rows := 2*device.MaxPrefillChunk + 37
	if rows >= m.Cfg.NCtx {
		t.Skipf("the model's context of %d holds no prompt of %d rows", m.Cfg.NCtx, rows)
	}
	ids := make([]int32, rows)
	for i := range ids {
		ids[i] = int32((1000 + i*7) % m.Cfg.NVocab)
	}
	st := testInstance(t, m, rows+8, WithExperts("card"))
	defer st.Close()
	if err := st.SetDeviceLayers(g, -1); err != nil {
		t.Fatal(err)
	}
	if n := st.GPULayers(); n != m.Cfg.NLayer {
		t.Fatalf("the card took %d of %d blocks: %v", n, m.Cfg.NLayer, st.DeviceDeclines())
	}
	before := g.Stats()
	if before.StreamCacheSize < e {
		t.Fatalf("the space holds %d pages, under a block's %d experts: the configuration under test was not selected",
			before.StreamCacheSize, e)
	}
	got, err := st.Prefill(ids)
	if err != nil {
		t.Fatalf("the prompt on the card: %v (%s)", err, g.Err())
	}
	got = append([]float32(nil), got...)
	after := g.Stats()
	blocks := mixtureBlocks(m)
	pieces := after.BlockPieces - before.BlockPieces
	misses := after.StreamCacheMisses - before.StreamCacheMisses
	if pieces == 0 {
		t.Fatalf("the %d-row prompt ran no piece a block at a time: the wide path did not run", rows)
	}
	if limit := blocks * e; misses > limit {
		t.Fatalf("a %d-row prompt over %d mixture blocks of %d experts missed %d pages, over the %d a block's experts once each make: "+
			"a block's experts were brought to the space again for a later piece", rows, blocks, e, misses, limit)
	}
	ref := testInstance(t, m, rows+8, WithKVF16(false))
	defer ref.Close()
	want, err := ref.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	n, w := nmseOf(got, want)
	t.Logf("a %d-row prompt, %d experts of %d a row: %d pieces a block at a time, %d expert pages missed over %d mixture blocks; %.3e NMSE from the CPU (worst logit %.3g)",
		rows, k, e, pieces, misses, blocks, n, w)
	const band = 5e-2
	if math.IsNaN(n) || !(n < band) {
		t.Fatalf("the prompt is %.3e NMSE from the CPU (bound %.0e)", n, band)
	}
}
