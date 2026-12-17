package engine

import (
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// Gemma 2's block (gemma2) is gated by the classic-transformer (C6) harness as
// the dense llama family is (densearch_test.go): transformers' own
// Gemma2ForCausalLM written to GGUF by convert_hf_to_gguf.py (scripts/c6gold.py
// synth-gemma2), on decode, prefill at every length and the batch, against the
// host and every device, and through the five principles' gates. The same
// weights reach the container from safetensors too (hf/synth-gemma2), where the
// two formats are compared byte for byte
// (convert.TestDenseSafetensorsMatchesItsGGUF) and the safetensors arm against
// the class itself (TestSafetensorsMatchTransformers/synth-gemma2-hf).
//
// Four layers, so the class's alternating pattern slides every other one; the
// attention logit softcap is a device kernel, and the window is short enough
// that a sliding layer forgets inside the golden's twelve positions.
func gemma2Fixtures() []struct {
	name string
	sel  func(m *model.Model) bool
} {
	return []struct {
		name string
		sel  func(m *model.Model) bool
	}{{"synth-gemma2", func(m *model.Model) bool {
		c, l := m.Cfg, &m.Layers[0]
		ok := c.RopeNeox && !c.QKNorm && c.NKVHead < c.NHead && c.TiedEmbd &&
			c.FinalSoftcap == 30 && c.AttnSoftcap == 5 && windowOf(m) == 4 &&
			m.Container.Config().SWAPeriod == 2 && slides(m, 0) && !slides(m, 1) &&
			l.Vector(jlm.RoleAttnQNorm) == nil
		for i := range m.Layers {
			l := &m.Layers[i]
			ok = ok && l.Vector(jlm.RolePostAttnNorm) != nil && l.Vector(jlm.RolePostFFNNorm) != nil &&
				l.Vector(jlm.RoleFFNNorm) != nil && l.Gate.E != nil && l.Vector(jlm.RoleAttnQBias) == nil
		}
		return ok
	}}}
}

// gemma2Violations are the features Gemma 2 adds, taken out one at a time on
// the host; each must move the logits far past c6NMSE at a position past 0.
func gemma2Violations() []c6Violation {
	return []c6Violation{
		{"no post-attention norm", noPostAttnNorm},
		{"no post-FFN norm", noPostFFNNorm},
		{"no attention softcap", func(m *model.Model) func() {
			return cfgMut(m, func(c *model.Config) { c.AttnSoftcap = 0 })
		}},
		{"no final softcap", func(m *model.Model) func() {
			return cfgMut(m, func(c *model.Config) { c.FinalSoftcap = 0 })
		}},
		// A window no prompt reaches: every layer attends to everything.
		{"no sliding window", func(m *model.Model) func() {
			return jlmMut(m, func(c *jlm.Config) { c.SWAWindow = 1 << 20 })
		}},
		{"NORM rotary for NEOX", hostNormRotary},
	}
}

func gemma2DevViolations() []c6Violation {
	return []c6Violation{
		{"no post-FFN norm", noPostFFNNorm},
		{"no attention softcap", func(m *model.Model) func() {
			return cfgMut(m, func(c *model.Config) { c.AttnSoftcap = 0 })
		}},
	}
}
