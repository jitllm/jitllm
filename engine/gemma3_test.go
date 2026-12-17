package engine

import (
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// Gemma 3's text block (gemma3) is gated by the classic-transformer (C6)
// harness as the dense llama family is (densearch_test.go): transformers' own
// Gemma3ForCausalLM written to GGUF by convert_hf_to_gguf.py (scripts/c6gold.py
// synth-gemma3), on decode, prefill at every length and the batch, against the
// host and every device, and through the five principles' gates. The same
// weights reach the container from safetensors too (hf/synth-gemma3), where the
// two formats are compared byte for byte
// (convert.TestDenseSafetensorsMatchesItsGGUF) and the safetensors arm against
// the class itself (TestSafetensorsMatchTransformers/synth-gemma3-hf). Its
// image side is gated with the tower families (gemma-3-4b, towercard_test.go).
//
// The fixture is SIX layers, so the class's 5:1 pattern puts one global layer
// among five sliding ones: four would be all sliding, and neither the pattern
// nor the sliding layers' own rope base would bite.
func gemma3Fixtures() []struct {
	name string
	sel  func(m *model.Model) bool
} {
	return []struct {
		name string
		sel  func(m *model.Model) bool
	}{{"synth-gemma3", func(m *model.Model) bool {
		c, l := m.Cfg, &m.Layers[0]
		ok := c.RopeNeox && c.QKNorm && !c.QKNormWide && c.NKVHead < c.NHead && c.TiedEmbd &&
			c.FinalSoftcap == 30 && windowOf(m) == 4 && m.Container.Config().SWAPeriod == 6 &&
			len(m.Ropes) == 1 && m.Rope.Base != m.Ropes[0].Base &&
			slides(m, 0) && slides(m, 4) && !slides(m, 5) &&
			len(l.Vector(jlm.RoleAttnQNorm)) == c.HeadDim && len(l.Vector(jlm.RoleAttnKNorm)) == c.HeadDim
		for i := range m.Layers {
			l := &m.Layers[i]
			ok = ok && l.Vector(jlm.RolePostAttnNorm) != nil && l.Vector(jlm.RolePostFFNNorm) != nil &&
				l.Vector(jlm.RoleFFNNorm) != nil && l.Gate.E != nil && l.Vector(jlm.RoleAttnQBias) == nil
		}
		return ok
	}}}
}

// gemma3Violations are the features Gemma 3 adds, taken out one at a time on
// the host; each must move the logits far past c6NMSE at a position past 0.
func gemma3Violations() []c6Violation {
	return []c6Violation{
		{"no q/k head norms", noQKNorm},
		{"no post-attention norm", noPostAttnNorm},
		{"no post-FFN norm", noPostFFNNorm},
		{"the sliding rotary on the global layer", globalRopeIsLocal},
		// A window no prompt reaches: the sliding layers attend to everything.
		{"no sliding window", func(m *model.Model) func() {
			return jlmMut(m, func(c *jlm.Config) { c.SWAWindow = 1 << 20 })
		}},
		{"no final softcap", func(m *model.Model) func() {
			return cfgMut(m, func(c *model.Config) { c.FinalSoftcap = 0 })
		}},
		{"NORM rotary for NEOX", hostNormRotary},
	}
}

func gemma3DevViolations() []c6Violation {
	return []c6Violation{
		{"no q/k head norms", noQKNorm},
		{"no post-FFN norm", noPostFFNNorm},
		{"the sliding rotary on the global layer", globalRopeIsLocal},
	}
}
