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
	// And each weight type no fixture packs, read a page at a time.
	for _, name := range append([]string{"synth-olmo2.gguf" + loopSuffix, "synth-qwen2moe.gguf" + loopSuffix, "synth-hf-ergo"}, weightTypeModels()...) {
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
