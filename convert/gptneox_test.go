package convert

import (
	"testing"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
)

// TestGPTNeoXReadsItsResidual: GPT-NeoX stores whether attention and the MLP
// run in parallel as the checkpoint's own key, and both forms are the
// architecture -- Pythia and GPT-NeoX-20B are parallel, and a serial one is a
// valid file, not an input to refuse. The container carries which, read off
// the key, and the two block graphs differ: the parallel block's FFN norm
// reads the block's input, the serial one's reads the attention's output. A
// file that states nothing takes the class's default, which is parallel.
//
// That the two graphs then compute different functions is
// engine.TestC6MatchesTransformers over the two fixtures and their
// load-bearing arms: each twin matches its own transformers run, and each
// twin's residual flipped moves its logits far outside the band.
func TestGPTNeoXReadsItsResidual(t *testing.T) {
	file := func(parallel *bool) *meta.File {
		kv := baseKeys(2)
		kv["attention.layer_norm_epsilon"] = meta.MakeFloat(1e-5)
		kv["rope.dimension_count"] = meta.MakeUint(4)
		if parallel != nil {
			kv["use_parallel_residual"] = meta.MakeBool(*parallel)
		}
		return headerOnly("gptneox", kv)
	}
	yes, no := true, false
	for _, tc := range []struct {
		what     string
		key      *bool
		parallel bool
	}{{"stated true", &yes, true}, {"unstated", nil, true}, {"stated false", &no, false}} {
		c, err := configOf(file(tc.key))
		if err != nil {
			t.Fatalf("%s: %v", tc.what, err)
		}
		if c.Flags.Has(jlm.FlagParallel) != tc.parallel {
			t.Errorf("%s: the container carries parallel %v, and the file states %v",
				tc.what, c.Flags.Has(jlm.FlagParallel), tc.parallel)
		}
	}
}
