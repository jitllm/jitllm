package convert

import (
	"errors"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
)

// TestGPTNeoXRefusesASerialResidual holds the GGUF side of
// convert/models/gptneox.json to what its graph computes. The writer of a
// GPT-NeoX GGUF stores use_parallel_residual as the checkpoint's own key, and
// the graph this file states adds attention and the MLP in parallel: a file
// saying the residual is serial is refused by name rather than read into a
// container that loads, runs and answers wrongly. A file that states nothing
// takes the class's default, which is the parallel block.
func TestGPTNeoXRefusesASerialResidual(t *testing.T) {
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
		what string
		key  *bool
	}{{"stated true", &yes}, {"unstated", nil}} {
		c, err := configOf(file(tc.key))
		if err != nil {
			t.Fatalf("%s: %v", tc.what, err)
		}
		if !c.Flags.Has(jlm.FlagParallel) {
			t.Errorf("%s: the container does not carry the parallel residual: %v", tc.what, c.Flags)
		}
	}
	_, err := configOf(file(&no))
	if err == nil || !errors.Is(err, ErrNotImplemented) || !strings.Contains(err.Error(), "use_parallel_residual") {
		t.Fatalf("a serial GPT-NeoX converted, or not as an unimplemented graph naming the key: %v", err)
	}
}
