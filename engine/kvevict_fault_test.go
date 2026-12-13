//go:build jitllmfault

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// TestKVEvictionGateDiscriminates runs the eviction gate's squeezed arms with
// the streamed pass's upload skipped, so each pass reads whatever the free ids
// held, and demands the gate fail: its composed arm's bound against the
// unconstrained card, or its float arms' (evictFloatNMSE). A mixture's
// composed arm can sit inside a bound its near-tie routing widened, which is
// why the gate holds the float arms to the folding order alone.
func TestKVEvictionGateDiscriminates(t *testing.T) {
	for _, name := range []string{evictModels()[0], "Qwen3-MOE-4x0.6B-Q4_K_M.gguf", "synth-cohere2.gguf", "synth-exaone4.gguf", "synth-deepseek4-hca.gguf", "synth-qwen4exp.gguf"} {
		t.Run(name, func(t *testing.T) {
			eg := newEvictGateOf(t, name)
			free := eg.run(t, nil, nil)
			float := func(c *gpu.Config) { c.ComposedFloat = true }
			freeRef := eg.run(t, nil, float)
			var f gpu.Faults
			f.SetPagedFault("stream")
			got := eg.run(t, &free.squeeze, nil, gpu.WithFaults(&f))
			ref := eg.run(t, &freeRef.squeeze, float, gpu.WithFaults(&f))
			if got.st.KVStreamPasses == 0 || ref.st.KVStreamPasses == 0 {
				t.Fatalf("%d and %d streamed passes: the violation was never exercised", got.st.KVStreamPasses, ref.st.KVStreamPasses)
			}
			p90, dev, at := stepSpread(got.logits, free.logits, eg.mid())
			ctl, _ := worstStep(free.logits, append(append([][]float32(nil), eg.host...), eg.hostTurn...))
			fw, fat := worstStep(ref.logits, freeRef.logits)
			t.Logf("violation: composed worst logit NMSE %.3e at step %d, %.3e at the 90th percentile (bound %.3e); float %.3e at step %d (bound %.0e)",
				dev, at, p90, max(evictNMSE, ctl), fw, fat, evictFloatNMSE)
			if evictHeld(eg.m, p90, dev, max(evictNMSE, ctl)) && fw < evictFloatNMSE {
				t.Fatalf("the gate passed a stream that uploaded nothing: composed NMSE %.3e, %.3e at the 90th percentile, against %.3e; float %.3e against %.0e",
					dev, p90, max(evictNMSE, ctl), fw, evictFloatNMSE)
			}
		})
	}
}

// TestComposedSelectionFoldDiscriminates runs the eviction gate's squeezed
// arm on the selecting model with each pass of its selection's sweep folding
// into the least scores, so only the last pass's blocks rank, and demands the
// comparison fail: the attention's folds alone cannot hold a lightning
// indexer to the unconstrained card.
func TestComposedSelectionFoldDiscriminates(t *testing.T) {
	eg := newEvictGateOf(t, "synth-deepseek32.gguf")
	free := eg.run(t, nil, nil)
	var f gpu.Faults
	f.SetPagedFault("selfold")
	got := eg.run(t, &free.squeeze, nil, gpu.WithFaults(&f))
	if got.st.ComposedStreamPasses == 0 {
		t.Fatal("no composed pass ran: the violation was never exercised")
	}
	dev, at := worstStep(got.logits, free.logits)
	t.Logf("violation: worst logit NMSE %.3e at step %d", dev, at)
	if dev < evictNMSE {
		t.Fatalf("the gate passed a selection whose passes were never folded (NMSE %.3e)", dev)
	}
}

// TestComposedPassFoldDiscriminates runs the eviction gate's squeezed arm
// with each composed pass folding into the empty partial, so only the last
// pass's keys count, and demands the comparison fail.
func TestComposedPassFoldDiscriminates(t *testing.T) {
	eg := newEvictGate(t)
	free := eg.run(t, nil, nil)
	var f gpu.Faults
	f.SetPagedFault("passfold")
	got := eg.run(t, &free.squeeze, nil, gpu.WithFaults(&f))
	if got.st.ComposedStreamPasses == 0 {
		t.Fatal("no composed pass ran: the violation was never exercised")
	}
	dev, at := worstStep(got.logits, free.logits)
	t.Logf("violation: worst logit NMSE %.3e at step %d", dev, at)
	if dev < evictNMSE {
		t.Fatalf("the gate passed composed passes that were never folded (NMSE %.3e)", dev)
	}
}

// TestKVEvictionPassesShareDiscriminates is TestKVEvictionPassesShareTheirBuffers
// with no buffer written again, so a pass reads the descriptors another pass
// left there, and demands the comparison fail.
func TestKVEvictionPassesShareDiscriminates(t *testing.T) {
	eg := newEvictGate(t)
	free := eg.run(t, nil, nil)
	var f gpu.Faults
	f.SetPagedFault("descreuse")
	got := eg.run(t, &free.squeeze, func(c *gpu.Config) { c.KVStreamPages = 1 }, gpu.WithFaults(&f))
	if got.st.KVStreamPasses == 0 {
		t.Fatal("no pass streamed: the violation was never exercised")
	}
	dev, at := worstStep(got.logits, free.logits)
	t.Logf("violation: worst logit NMSE %.3e at step %d (%d streamed passes)", dev, at, got.st.KVStreamPasses)
	if dev < evictNMSE {
		t.Fatalf("the gate passed passes that read another pass's descriptors (NMSE %.3e)", dev)
	}
}
