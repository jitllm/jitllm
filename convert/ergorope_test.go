package convert

import (
	"strings"
	"testing"
)

// TestErgoReadsTheRotaryTheClassReads holds ErgoForCausalLM's statement to
// its config's reading of the rotary: a legacy rope_scaling stands for
// rope_parameters, a flat dict (rope_type or the legacy type) is the sliding
// layers', the full layers rotate by none, and a theta stated two ways that
// disagree is refused.
func TestErgoReadsTheRotaryTheClassReads(t *testing.T) {
	lib, err := modelLibrary()
	if err != nil {
		t.Fatal(err)
	}
	mj := lib["ErgoForCausalLM"]
	if mj == nil {
		t.Fatal("no ErgoForCausalLM in the library")
	}
	ergo := func(rope string) (*Config, error) {
		hc := hfConfigOf(t, `{"architectures": ["ErgoForCausalLM"], "vocab_size": 100, "hidden_size": 64,
		  "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "num_experts": 4,
		  "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_intermediate_size": 64,
		  "first_dense_intermediate_size": 96`+rope+`}`)
		sh := "layers.1.feed_forward.shared_up_proj"
		hc.shapes = map[string][]uint64{sh: {64, 64}}
		return mj.config(hc, []string{"output.weight", sh})
	}
	for _, c := range []struct {
		name, rope string
		base       float32
	}{
		{"no theta", ``, 1000000},
		{"rope_theta alone", `, "rope_theta": 3000`, 3000},
		{"a flat rope_parameters", `, "rope_parameters": {"rope_type": "default", "rope_theta": 10000}`, 10000},
		{"a flat rope_parameters and rope_theta that agree", `, "rope_theta": 10000, "rope_parameters": {"rope_type": "default", "rope_theta": 10000}`, 10000},
		{"the sliding layers' dict", `, "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 20000}, "full_attention": null}`, 20000},
		{"rope_scaling alone", `, "rope_scaling": {"rope_type": "default", "rope_theta": 5000}`, 5000},
		{"rope_scaling with no theta", `, "rope_theta": 7000, "rope_scaling": {"type": "default"}`, 7000},
	} {
		cfg, err := ergo(c.rope)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if cfg.RopeBase != c.base {
			t.Errorf("%s: rope base %g, want %g", c.name, cfg.RopeBase, c.base)
		}
	}
	for _, c := range []struct{ name, rope, err string }{
		{"a scaled rope_scaling", `, "rope_scaling": {"rope_type": "linear", "factor": 4}`, "rotary is scaled"},
		{"a scaled rope_scaling by its legacy type", `, "rope_scaling": {"type": "linear", "factor": 4}`, "rotary is scaled"},
		{"a scaled rope_parameters by its legacy type", `, "rope_parameters": {"type": "linear", "factor": 4}`, "rotary is scaled"},
		{"a scaled sliding dict in rope_scaling", `, "rope_scaling": {"sliding_attention": {"rope_type": "yarn", "factor": 4}, "full_attention": null}`, "rotary is scaled"},
		{"a flat rope_parameters and rope_theta that disagree", `, "rope_theta": 1000000, "rope_parameters": {"rope_type": "default", "rope_theta": 10000}`, "spelled two ways"},
		{"the sliding layers' dict and rope_theta that disagree", `, "rope_theta": 1000000, "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 20000}, "full_attention": null}`, "spelled two ways"},
		{"rope_scaling and rope_theta that disagree", `, "rope_theta": 1000000, "rope_scaling": {"rope_type": "default", "rope_theta": 5000}`, "spelled two ways"},
		{"rope_scaling and rope_parameters that disagree", `, "rope_parameters": {"rope_type": "default", "rope_theta": 10000}, "rope_scaling": {"rope_type": "default", "rope_theta": 5000}`, "spelled two ways"},
		{"a rotating full layer in rope_scaling", `, "rope_scaling": {"sliding_attention": {"rope_type": "default"}, "full_attention": {"rope_type": "default"}}`, "full layers rotate"},
	} {
		if _, err := ergo(c.rope); err == nil || !strings.Contains(err.Error(), c.err) {
			t.Errorf("%s: %v, want an error saying %q", c.name, err, c.err)
		}
	}
}
