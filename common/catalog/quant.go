package catalog

import (
	"regexp"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
)

// quantTag() is a publisher's quantization label in a file name: Q4_K_M, Q8_0,
// IQ3_XS, F16, BF16, int4.
func quantTag() *regexp.Regexp {
	return regexp.MustCompile(`(?i)(?:^|[-_.])((?:IQ|Q)\d(?:_[A-Z0-9]+)*|BF16|F16|F32|INT[48])(?:[-_.]|$)`)
}

// QuantFromName is the quantization a file's name says, or "".
//
// The name first: "Q4_K_M" is a recipe (Q4_K for most weights, Q6_K for a
// few), and the container keeps only each tensor's own type.
func QuantFromName(name string) string {
	m := quantTag().FindStringSubmatch(strings.TrimSuffix(name, ".jlm"))
	if m == nil {
		return ""
	}
	return strings.ToUpper(m[1])
}

// QuantFromTensors is the container's dominant weight type by element count,
// naming a second when it holds a fifth or more: "Q4_K" or "Q4_K + Q6_K".
func QuantFromTensors(es []jlm.Entry) string { return jlm.QuantName(es) }
