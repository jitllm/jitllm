package engine

import (
	"testing"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestOpenHonoursAPageBudget asserts the budget reaches the reader before the
// first page does, so a model larger than memory can load. It checks the
// budget actually binds before comparing tokens, since a budget that did
// nothing would give two identical fully-resident models.
func TestOpenHonoursAPageBudget(t *testing.T) {
	// Every embedding model's vectors (embedprinciples_test.go).
	eachEmbedModel(t, embedOpenHonoursAPageBudget)
	eachTagModel(t, tagOpenHonoursAPageBudget)
	// And a loop's blocks reading pages other blocks read
	// (jlm.Config.WeightsOf), a mixture's expert bank among them: a budget
	// below the pages evicts a page every pass's block reads. And a mixture
	// read from safetensors, its experts MXFP4 pages.
	for _, name := range []string{"synth-olmo2.gguf" + loopSuffix, "synth-qwen2moe.gguf" + loopSuffix, "synth-hf-ergo"} {
		t.Run(name, func(t *testing.T) { openHonoursAPageBudget(t, jlmOf(t, testmodels.Path(name))) })
	}
	path, ok := models()["stories260K"]
	if !ok {
		t.Skip("no small model in the table")
	}
	openHonoursAPageBudget(t, jlmOf(t, path))
}

// openHonoursAPageBudget is TestOpenHonoursAPageBudget on the container at
// src.
func openHonoursAPageBudget(t *testing.T, src string) {
	full, err := model.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer full.Close()

	// One byte of budget is one frame, which is the tightest configuration the
	// reader has: every block but the resident one faults on every visit.
	tight, err := model.Open(src)
	if err != nil {
		t.Fatalf("Open under a one-page budget: %v", err)
	}
	defer tight.Close()

	nb := int(tight.Container.H.NBlocks)
	if nb < 2 {
		t.Skipf("model has %d blocks; a budget cannot bind", nb)
	}
	// A zero budget is unlimited, not empty. The configuration under test is
	// 0 < budget < every page, which makes a page-in evict.
	var allPages uint64
	for i := 0; i < tight.Container.NPages(); i++ {
		allPages += tight.Container.PageBytes(i)
	}
	// build() reads only the always-resident dense region, so opening faults
	// nothing and placement can happen before any block is read.
	if in := tight.PageFaults(); in != 0 {
		t.Logf("%d page-ins during open (expected 0 now that norms are dense)", in)
	}

	// And the paged model answers identically: residency is a memory decision,
	// never an arithmetic one.
	ids := []int32{1, 7, 3, 11}
	a, b := testInstance(t, full, 16), testInstance(t, tight, 16, WithPageBudget(sched.Bytes(1)))
	defer a.Close()
	defer b.Close()
	// What the instances' quotas made of their frames' budgets.
	if got := b.fr.Budget(); got == 0 || got >= allPages {
		t.Fatalf("budget is %d bytes against %d of pages: it did not bind (0 means "+
			"unlimited), so this test would compare two fully-resident models "+
			"and prove nothing", got, allPages)
	}
	if got := a.fr.Budget(); got != 0 && got < allPages {
		t.Fatalf("the unbudgeted instance has a %d-byte budget against %d of pages: both "+
			"arms are paged and the comparison is not paired", got, allPages)
	}
	for _, id := range ids {
		la, err := a.Forward(id % int32(full.Cfg.NVocab))
		if err != nil {
			t.Fatal(err)
		}
		lb, err := b.Forward(id % int32(tight.Cfg.NVocab))
		if err != nil {
			t.Fatal(err)
		}
		if Greedy(la) != Greedy(lb) {
			t.Fatalf("paged model picked %d, resident picked %d", Greedy(lb), Greedy(la))
		}
		for i := range la {
			if la[i] != lb[i] {
				t.Fatalf("logit %d differs: %v vs %v", i, la[i], lb[i])
			}
		}
	}
	{
		served, declined := b.Account(nn.CPU).Steps.Of(nn.ComposedBlock)
		t.Logf("the composed CPU served %d block steps of the paged model; declined %v", served, declined)
		if served == 0 {
			t.Error("the composed CPU served no block step of the paged model")
		}
		for _, why := range []nn.Decline{nn.DeclineNoRoom} {
			if declined[why] > 0 {
				t.Errorf("the composed CPU declined %d block step(s): %s", declined[why], nn.DeclineName(int(why)))
			}
		}
	}
}

// TestForwardBatchFaultsItsBlocksIn runs the batched forward under a budget
// that cannot hold the model (one frame), and requires it to equal decode.
// A block that is not faulted in reads another block's bytes from a reused
// frame, so the failure is a wrong (often non-finite) answer rather than an
// unbound-tensor error; it is invisible on a model that fits.
//
// Equal, not close: the reference is the same batch on the same model with no
// budget, its forms and their folding order the batched path's, so paging is
// the only variable. A step's rows and a row alone are apart by their forms'
// order (TestBatchMatchesForward judges that), so decode is not the reference.
func TestForwardBatchFaultsItsBlocksIn(t *testing.T) { forwardBatchFaultsGate(t) }

// forwardBatchFaultsGate is TestForwardBatchFaultsItsBlocksIn with opts on every model it opens.
func forwardBatchFaultsGate(t *testing.T, opts ...Option) {
	for name, path := range models() {
		if name == "stories260K" {
			continue // its blocks are smaller than a frame; nothing evicts
		}
		t.Run(name, func(t *testing.T) { forwardBatchFaultsItsBlocksIn(t, path, opts...) })
	}
	// The principle fixtures (paging_test.go), one per architecture beyond
	// the map's.
	for _, name := range append(principleFixtures(), principleMixtures()...) {
		t.Run(name, func(t *testing.T) { forwardBatchFaultsItsBlocksIn(t, testmodels.Path(name), opts...) })
	}
	// An embedding model's batch of inputs, each on a session's lease
	// (embedprinciples_test.go).
	if len(opts) == 0 {
		eachEmbedModel(t, embedLeaseFaultsItsBlocksIn)
		eachTagModel(t, tagLeaseFaultsItsBlocksIn)
	}
}

// forwardBatchFaultsItsBlocksIn is TestForwardBatchFaultsItsBlocksIn on one
// model.
func forwardBatchFaultsItsBlocksIn(t *testing.T, path string, opts ...Option) {
	p, ok := existingModel(path)
	if !ok {
		testmodels.Missing(t, "model not present: %s", path)
	}
	src := jlmOf(t, p)
	instOpts := append([]Option{WithKVF16(false), WithPageBudget(sched.Bytes(1))}, opts...)
	tight, err := model.Open(src)
	if err != nil {
		t.Fatalf("Open under a one-page budget: %v", err)
	}
	defer tight.Close()

	// Assert the budget binds; a zero budget is unlimited.
	nb := int(tight.Container.H.NBlocks)
	var allPages uint64
	for i := 0; i < tight.Container.NPages(); i++ {
		allPages += tight.Container.PageBytes(i)
	}
	if nb < 2 || !budgetEvicts(tight, 1) {
		t.Fatalf("%d block(s) against %d bytes of pages: nothing is "+
			"ever evicted, so this gate proved nothing", nb, allPages)
	}

	const nseq, steps = 2, 4
	streams := make([][]int32, nseq)
	for i := range streams {
		streams[i] = make([]int32, steps)
		for j := range streams[i] {
			streams[i][j] = int32((7 + i*101 + j*13) % tight.Cfg.NVocab)
		}
	}
	run := func(m *model.Model, what string, io []Option) *sessBatch {
		b := newSessBatch(m, nseq, steps+1, io...)
		for j := 0; j < steps; j++ {
			row := make([]int32, nseq)
			for i := range streams {
				row[i] = streams[i][j]
			}
			if _, err := b.ForwardBatch(row); err != nil {
				b.Close()
				t.Fatalf("ForwardBatch %s: %v", what, err)
			}
		}
		return b
	}
	instOpts2 := append([]Option{WithKVF16(false)}, opts...)
	full, err := model.Open(src)
	if err != nil {
		t.Fatalf("Open with no budget: %v", err)
	}
	ref := run(full, "with no budget", instOpts2)
	want := make([][]float32, nseq)
	for i := range want {
		want[i] = append([]float32(nil), ref.BatchLogits(i)...)
	}
	ref.Close()
	full.Close()

	b := run(tight, "under a one-page budget", instOpts)
	defer b.Close()
	if got := b.fr.Budget(); got == 0 || got >= allPages {
		t.Fatalf("the paged arm's frames hold a %d-byte budget against %d of pages: "+
			"its quota did not bind, so this gate proved nothing", got, allPages)
	}
	var sse, sy2 float64
	for i := 0; i < nseq; i++ {
		lg := b.BatchLogits(i)
		if at := firstNonFinite(lg); at >= 0 {
			t.Fatalf("sequence %d is non-finite at logit %d -- the batched "+
				"path read a page it did not fault in", i, at)
		}
		for x, v := range lg {
			d := float64(v - want[i][x])
			sse += d * d
			sy2 += float64(want[i][x]) * float64(want[i][x])
		}
	}
	nmse := 0.0
	if sy2 > 0 {
		nmse = sse / sy2
	}
	t.Logf("%d block(s), budget %d of %d page bytes, against no budget NMSE %.3e",
		nb, b.fr.Budget(), allPages, nmse)
	if nmse != 0 {
		t.Fatalf("ForwardBatch under paging parts from ForwardBatch with no budget: NMSE %.3e", nmse)
	}

}

// TestThePageBudgetHoldsTheDenseRegion is the page quota as a bound on what
// the frames hold, the always-resident dense region among it.
//
// The embedding, the output projection and the norms are read whole at
// NewFrames and never paged (jlm.alwaysResident), and the quota reached only
// jlm.Frames.SetBudget, which bounded page frames: a quota of N held N bytes
// of pages BESIDE the region. On Llama-3.2-1B-Q4_K_M the region is 217.8 MB
// against 38.9 MB pages -- five and a half pages outside every budget -- and
// on a model with a large vocabulary and an f32 head it is 40% of a decode
// token's traffic. The keep-free watch can only move the quota, so a shrink
// under pressure could not touch it either.
//
// Two arms on a container whose region alone is more than three of its pages:
//
//   - a quota above the region and below it plus every page: the frames hold
//     at most the quota, region and pages together.
//   - two quotas below the region, a byte and the region less a byte: the
//     region takes the whole of either, so the pages are at the one-frame
//     floor jlm.Frames.makeRoom keeps under both and the two hold the same.
//     The difference between them was the quota landing on top of the region.
//
// The kernel's count of the process's [anon:jitllm] resident bytes is read
// beside the frames' own ledger (hostMemNow): a ledger agreeing with itself
// is not the claim. Resident rather than mapped, because a mixture's expert
// frames live in a reservation the size of its whole expert array, which is
// address space and not memory.
//
// The process page cache is off here. It is a pool of its own size that keeps
// pages no instance retains, and the quota counts its bytes as available
// (keepQuota), so what it holds is outside this bound by design.
func TestThePageBudgetHoldsTheDenseRegion(t *testing.T) {
	ran := 0
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "Qwen3-MOE-4x0.6B-Q4_K_M.gguf"} {
		p, ok := existingModel(testmodels.Path(name))
		if !ok {
			testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS) -- this gate proved nothing", name)
			continue
		}
		t.Run(name, func(t *testing.T) {
			if denseRegionIsInTheBudget(t, jlmOf(t, p)) {
				ran++
			}
		})
	}
	if ran == 0 {
		t.Fatal("no container's dense region was more than three of its pages: no quota told the two apart and this gate measured nothing")
	}
}

// denseRegionIsInTheBudget is TestThePageBudgetHoldsTheDenseRegion on one
// container, and reports whether its geometry let a quota discriminate.
func denseRegionIsInTheBudget(t *testing.T, src string) bool {
	m, err := model.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	dense := m.Container.H.DenseLen
	var allPages, big uint64
	for i := 0; i < m.Container.NPages(); i++ {
		n := m.Container.PageBytes(i)
		allPages, big = allPages+n, max(big, n)
	}
	t.Logf("dense region %d bytes, %d pages, largest %d, every page %d",
		dense, m.Container.NPages(), big, allPages)
	if dense < 3*big || allPages < 8*big {
		t.Logf("the region is %.2f of the largest page and the pages are %.2f of it: no quota separates them here",
			float64(dense)/float64(big), float64(allPages)/float64(big))
		return false
	}
	// mapRound is what a mapping's rounding adds over the bytes asked
	// (offheap.MapOffHeap), the slack every off-heap ledger gate here allows.
	const mapRound = 1 << 16
	// hostOther is the off-heap memory of this process the quota does not
	// govern: the histories' arenas, the engine's store and the device's own
	// pools at this maxSeq. Each arm logs what it actually was, so a reader
	// sees the margin rather than trusting the figure.
	const hostOther = 32 << 20
	t.Run("above the region", func(t *testing.T) {
		quota := dense + allPages/2
		held, host := peakUnderAQuota(t, m, quota)
		if held > quota+mapRound {
			t.Fatalf("the frames hold %d bytes under a quota of %d: the %d-byte dense region is outside it",
				held, quota, dense)
		}
		if host > quota+hostOther {
			t.Fatalf("the process holds %d resident off-heap bytes more than before the instance, under a quota of %d: at most that and %d of arenas and pools",
				host, quota, uint64(hostOther))
		}
	})
	t.Run("below the region", func(t *testing.T) {
		// A one-byte quota is the tightest the reader has, and the region
		// less a byte the loosest that the region still takes whole.
		tight, wide := uint64(1), dense-1
		a, _ := peakUnderAQuota(t, m, tight)
		b, _ := peakUnderAQuota(t, m, wide)
		if b > a+2*big {
			t.Fatalf("a quota of %d held %d bytes and one of %d held %d: the %d-byte region takes the whole of either, "+
				"so the pages are at their floor under both and the %d-byte difference is the quota landing on top of the region",
				tight, a, wide, b, dense, b-a)
		}
		t.Logf("quotas of %d and %d, both inside the %d-byte region: the frames held %d and %d", tight, wide, dense, a, b)
	})
	return true
}

// peakUnderAQuota decodes m under a page quota and reports the most the
// frames held over the decode and the most the process held past what it
// held before the instance ([anon:jitllm] resident).
func peakUnderAQuota(t *testing.T, m *model.Model, quota uint64) (held, host uint64) {
	t.Helper()
	base := hostSettled(t)
	st := testInstance(t, m, 64,
		WithPageBudget(sched.Bytes(quota)),
		WithPageCache(NewPageCache(sched.Mem{})))
	defer st.Close()
	fr := st.fr
	if fr.MappedBytes() == 0 {
		t.Skip("this platform maps nothing off the heap -- this gate proved nothing")
	}
	lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 8; i++ {
		if lg, err = st.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
		held = max(held, fr.MappedBytes())
		h := hostMemNow(t)
		host = max(host, h.resident-min(h.resident, base.resident))
	}
	if _, in, _ := m.PageStats(fr); in == 0 {
		t.Fatal("no page was read: the quota held every page, so this arm proved nothing")
	}
	if got, all := fr.Budget(), denseBytes(m)+allPageBytes(m); got == 0 || got >= all {
		t.Fatalf("the frames' budget is %d against %d of region and pages: the quota did not bind", got, all)
	}
	t.Logf("quota %d: the frames held at most %d (%d of it the dense region), the process %d resident off-heap bytes more than before the instance",
		quota, held, denseBytes(m), host)
	return held, host
}

// denseBytes and allPageBytes are the container's always-resident region and
// the bytes of every page it has.
func denseBytes(m *model.Model) uint64 { return m.Container.H.DenseLen }

func allPageBytes(m *model.Model) uint64 {
	var n uint64
	for i := 0; i < m.Container.NPages(); i++ {
		n += m.Container.PageBytes(i)
	}
	return n
}
