package convert

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestTokClassClassDefaults holds the token classifiers' statements to their
// classes: an absent key takes the class's default, the two spellings of a
// ModernBERT base or layer pattern convert alike where they agree and are
// refused where they do not, and a rotary scaling, which the class does not
// apply, is refused.
func TestTokClassClassDefaults(t *testing.T) {
	lib, err := modelLibrary()
	if err != nil {
		t.Fatal(err)
	}
	const base = `"hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4, "num_attention_heads": 4,
		"vocab_size": 100, "id2label": {"0": "O", "1": "B-PER", "2": "I-PER"}`
	conv := func(class, extra string) (*Config, error) {
		c := hfConfigOf(t, fmt.Sprintf(`{"architectures": [%q], %s%s}`, class, base, extra))
		a, err := lib[class].hfArch()
		if err != nil {
			t.Fatal(err)
		}
		return a.config(c, nil)
	}
	labels := []string{"O", "B-PER", "I-PER"}
	for _, tc := range []struct {
		class, extra string
		check        func(c *Config) bool
	}{
		{"ModernBertForTokenClassification", ``, func(c *Config) bool {
			return c.RopeBase == 160000 && c.RopeBaseSWA == 10000 && c.SWAWindow == 128 && c.SWAPeriod == 3 &&
				c.Flags2.Has(jlm.Flag2SWAGlobalFirst) && c.NCtx == 8192 &&
				c.Stated.activation == "gelu" && slices.Equal(c.TokenLabels, labels)
		}},
		{"ModernBertForTokenClassification", `, "global_rope_theta": 160000, "local_rope_theta": 10000,
			"global_attn_every_n_layers": 3, "local_attention": 128, "layer_types": ["full_attention",
			"sliding_attention", "sliding_attention", "full_attention"], "rope_parameters": {"full_attention":
			{"rope_type": "default", "rope_theta": 160000}, "sliding_attention": {"rope_type": "default", "rope_theta": 10000}}`,
			func(c *Config) bool {
				return c.RopeBase == 160000 && c.RopeBaseSWA == 10000 && c.SWAWindow == 128 && c.SWAPeriod == 3
			}},
		{"ModernBertForTokenClassification", `, "local_attention": 8, "layer_types": ["full_attention",
			"sliding_attention", "full_attention", "full_attention"], "rope_parameters": {"full_attention":
			{"rope_type": "default", "rope_theta": 40000}, "sliding_attention": {"rope_type": "default", "rope_theta": 2000}}`,
			func(c *Config) bool {
				return c.RopeBase == 40000 && c.RopeBaseSWA == 2000 && slices.Equal(c.Windows, []uint32{0, 8, 0, 0})
			}},
		{"BertForTokenClassification", ``, func(c *Config) bool {
			return c.NCtx == 512 && c.Stated.activation == "gelu" && slices.Equal(c.TokenLabels, labels)
		}},
	} {
		c, err := conv(tc.class, tc.extra)
		if err != nil {
			t.Errorf("%s%s: %v", tc.class, tc.extra, err)
			continue
		}
		if !tc.check(c) {
			t.Errorf("%s%s: %+v", tc.class, tc.extra, *c)
		}
	}
	for _, tc := range []struct{ class, extra, want string }{
		{"ModernBertForTokenClassification", `, "global_rope_theta": 160000, "rope_parameters": {"full_attention":
			{"rope_type": "default", "rope_theta": 40000}}`, "disagree"},
		{"ModernBertForTokenClassification", `, "local_rope_theta": 10000, "rope_parameters": {"sliding_attention":
			{"rope_type": "default", "rope_theta": 2000}}`, "disagree"},
		{"ModernBertForTokenClassification", `, "global_attn_every_n_layers": 3, "layer_types": ["full_attention",
			"sliding_attention", "full_attention", "full_attention"]`, "two layer patterns"},
		{"ModernBertForTokenClassification", `, "rope_parameters": {"full_attention": {"rope_type": "linear",
			"factor": 2, "rope_theta": 160000}}`, "rotary scaling"},
		{"ModernBertForTokenClassification", `, "rope_scaling": {"rope_type": "dynamic", "factor": 2}`, "rotary scaling"},
		{"ModernBertForTokenClassification", `, "sliding_window": 32, "local_attention": 128`, "two windows"},
		{"ModernBertForTokenClassification", `, "mlp_bias": true`, "mlp_bias"},
		{"BertForTokenClassification", `, "position_embedding_type": "relative_key"`, "absolute"},
	} {
		if _, err := conv(tc.class, tc.extra); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s%s: %v, want it refused (%s)", tc.class, tc.extra, err, tc.want)
		}
	}
}

// TestBertProcessingAddsItsSpecials: a WordPiece tokenizer.json whose
// post-processor is a BertProcessing, as the tokenizers library's BERT
// tokenizer saves, puts its cls and sep around a sequence as a
// TemplateProcessing's [CLS] $A [SEP] does.
func TestBertProcessingAddsItsSpecials(t *testing.T) {
	for _, raw := range []string{
		`{"type": "BertProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101]}`,
		`{"type": "Sequence", "processors": [{"type": "BertProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101]}]}`,
		`{"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
			{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
			"special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [101]}, "[SEP]": {"id": "[SEP]", "ids": [102]}}}`,
	} {
		bos, eos := hfTemplateAdds([]byte(raw))
		first, last, ok := hfTemplateIDs([]byte(raw), 200)
		if !bos || !eos || !ok || first != 101 || last != 102 {
			t.Errorf("%s: adds %v %v, ids %d %d (%v)", raw, bos, eos, first, last, ok)
		}
	}
	if _, _, ok := hfTemplateIDs([]byte(`{"type": "BertProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101]}`), 102); ok {
		t.Error("a sep outside the table is read")
	}
}
