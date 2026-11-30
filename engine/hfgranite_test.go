package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// TestSafetensorsGraniteSelected opens each Granite class's fixture as
// TestSafetensorsMatchTransformers does and asserts its container carries
// what the fixture exists to gate (scripts/hfgold.py): the four constants,
// the mixture, the hybrid's block kinds and rotary, and the shared MLP as the
// shared expert of a mixture and as the feed-forward of a dense model.
func TestSafetensorsGraniteSelected(t *testing.T) {
	scales := func(c *jlm.Config) bool {
		return c.AttnScale == 0.1 && c.EmbdScale == 6 && c.ResidualScale == 0.3 && c.LogitScale == 4
	}
	ssd, full := jlm.LayerSSD, jlm.LayerFullAttn
	for name, sel := range map[string]func(m *model.Model, c *jlm.Config) bool{
		"synth-hf-granite": func(m *model.Model, c *jlm.Config) bool {
			return scales(c) && c.NExpert == 0 && !m.Cfg.NoPosEnc
		},
		"synth-hf-granitemoe": func(m *model.Model, c *jlm.Config) bool {
			return scales(c) && c.NExpert == 4 && c.NExpertUsed == 2 && c.NFFNShExp == 0
		},
		"synth-hf-granitehybrid": func(m *model.Model, c *jlm.Config) bool {
			return scales(c) && c.NExpert == 4 && c.NExpertUsed == 2 && c.NFFNShExp == 48 && m.Cfg.NoPosEnc &&
				c.SSM.Groups == 1 && c.SSM.NHeadV == 8 && slices.Equal(c.LayerKinds, []jlm.LayerKind{ssd, full, ssd, ssd})
		},
		"synth-hf-granitehybrid-dense": func(m *model.Model, c *jlm.Config) bool {
			return scales(c) && c.NExpert == 0 && c.NFFNShExp == 0 && c.NFFN == 96 && !m.Cfg.NoPosEnc &&
				slices.Equal(c.LayerKinds, []jlm.LayerKind{full, ssd, full})
		},
	} {
		t.Run(name, func(t *testing.T) {
			m, err := model.Open(hfContainer(t, name))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			c := m.Container.Config()
			if !sel(m, c) {
				t.Fatalf("the fixture's container lost what it gates: scales %g %g %g %g, experts %d/%d, shared %d, "+
					"ffn %d, no rotary %v, groups %d, kinds %v", c.AttnScale, c.EmbdScale, c.ResidualScale, c.LogitScale,
					c.NExpert, c.NExpertUsed, c.NFFNShExp, c.NFFN, m.Cfg.NoPosEnc, c.SSM.Groups, c.LayerKinds)
			}
		})
	}
}
