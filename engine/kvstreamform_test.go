package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// TestStreamedPromptKeepsItsForm runs the eviction gate's second prompt -- a
// chunk over a history whose oldest pages are at home -- squeezed and
// unconstrained, and holds the squeezed arm's passes to two counts: the
// resident history read in passes as wide as the form's keys
// (Config.StagedPassKeys), however few ids the squeeze leaves free for the
// uploads, and the attention form the unconstrained card runs for the chunk
// -- flash on a matrix unit -- in its passes too. Its answer is held as
// TestKVEvictionRunsPastTheBudget holds the squeezed arm's.
func TestStreamedPromptKeepsItsForm(t *testing.T) {
	eg := newEvictGate(t)
	// Eight of the gate's 64-position pages: the whole sequence in one pass.
	const keys = 512
	cfg := func(c *gpu.Config) { c.StagedPassKeys = keys }
	free := eg.run(t, nil, cfg)
	got := eg.run(t, &free.squeeze, cfg)
	p := got.prompt
	if got.st.KVEvictions == 0 || p.calls == 0 || p.uploads == 0 {
		t.Fatalf("%d page(s) sent home, and the second prompt streamed %d block call(s) and %d upload pass(es): the squeeze never reached it",
			got.st.KVEvictions, p.calls, p.uploads)
	}
	if free.prompt.calls != 0 {
		t.Fatalf("the unconstrained arm streamed %d block call(s)", free.prompt.calls)
	}
	// A call's resident passes tile what it reads past the evicted prefix --
	// at most the whole sequence -- keys at a time.
	most := p.calls * ((eg.seq() + keys - 1) / keys)
	t.Logf("the second prompt: %d streamed block call(s), %d pass(es) (%d uploading, %d over the resident history, at most %d), %d flash launch(es); unconstrained %d",
		p.calls, p.passes, p.uploads, p.passes-p.uploads, most, p.flash, free.prompt.flash)
	if res := p.passes - p.uploads; res > most {
		t.Fatalf("%d passes over the resident history in %d call(s): past %d, the passes are as narrow as the ids free for uploads, not the form's %d keys",
			res, p.calls, most, keys)
	}
	if free.prompt.flash > 0 && p.flash == 0 {
		t.Fatalf("the unconstrained card ran the chunk's attention as %d flash launch(es), the squeezed one none: its passes left the flash form",
			free.prompt.flash)
	}
	dev, at := worstStep(got.logits, free.logits)
	all := append(append([][]float32(nil), eg.host...), eg.hostTurn...)
	ctl, _ := worstStep(free.logits, all)
	bound := max(evictNMSE, ctl)
	if p90, _, _ := stepSpread(got.logits, free.logits, eg.mid()); !evictHeld(eg.m, p90, dev, bound) {
		t.Fatalf("logit NMSE %.3e at the 90th percentile of the squeezed steps and %.3e at worst (step %d) against the unconstrained card, past %.3e",
			p90, dev, at, bound)
	}
}
