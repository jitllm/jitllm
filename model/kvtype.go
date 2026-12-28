package model

import (
	"fmt"

	"github.com/jitllm/jitllm/graph"
)

// ParseKVType reads a format's name as graph.KVType.String spells it.
func ParseKVType(s string) (graph.KVType, error) {
	for _, t := range []graph.KVType{graph.KVF32, graph.KVF16, graph.KVBF16, graph.KVQ8_0, graph.KVQ4_0, graph.KVQ4_1, graph.KVIQ4_NL, graph.KVQ5_0, graph.KVQ5_1} {
		if t.String() == s {
			return t, nil
		}
	}
	return 0, fmt.Errorf("model: KV type %q is not one of f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1", s)
}
