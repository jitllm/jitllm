package convert

import (
	"strings"
	"testing"
	"testing/fstest"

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

// TestGPTNeoXReadsEverySpellingOfItsRotary: GPT-NeoX's rotary width and base
// are each spelled three ways across the artefacts -- transformers 5's
// `rope_parameters` object, and 4.x's top-level `partial_rotary_factor` /
// `rotary_pct` and `rope_theta` / `rotary_emb_base`. The statement must READ
// all of them, not merely prefer one.
//
// It did not. The chain was written `nested ?? (top ?? legacy ?? default)`,
// and the parenthesis turns off both halves of what `??` does over two bare
// paths: the two-spellings-disagree check, and the marking of the right-hand
// key as read. So a config carrying the object AND the top-level key -- which
// is what a 4.x checkpoint re-saved by transformers 5 can look like -- was
// refused by the unread-key gate for a key the file had in fact stated.
// Flattened (`a ?? b ?? c ?? d`) each adjacent pair of bare paths is read and
// cross-checked, which is the behaviour this holds.
func TestGPTNeoXReadsEverySpellingOfItsRotary(t *testing.T) {
	const base = `"hidden_size": 64, "intermediate_size": 256, "num_hidden_layers": 2,
		"num_attention_heads": 4, "vocab_size": 100`
	for _, tc := range []struct {
		what, extra string
		rot         uint32
		base        float32
		refuse      string
	}{
		{what: "the object alone", rot: 4, base: 1e4,
			extra: `, "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000.0}`},
		{what: "4.x's own spelling", rot: 4, base: 1e4, extra: `, "rotary_pct": 0.25, "rotary_emb_base": 10000.0`},
		{what: "4.x's other spelling", rot: 8, base: 2e4,
			extra: `, "partial_rotary_factor": 0.5, "rope_theta": 20000.0`},
		// The shape that was refused: both, agreeing. The object wins and the
		// top-level key is still read.
		{what: "the object beside the top-level key", rot: 8, base: 2e4,
			extra: `, "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 20000.0},
				"partial_rotary_factor": 0.5, "rope_theta": 20000.0`},
		// Two spellings that disagree are a file nobody can read: refused.
		{what: "two widths that disagree", refuse: "partial_rotary_factor",
			extra: `, "rope_parameters": {"partial_rotary_factor": 0.5}, "partial_rotary_factor": 0.25`},
		{what: "two bases that disagree", refuse: "rope_theta",
			extra: `, "rope_parameters": {"rope_theta": 20000.0}, "rope_theta": 10000.0`},
	} {
		t.Run(tc.what, func(t *testing.T) {
			c := hfConfigOf(t, `{"architectures": ["GPTNeoXForCausalLM"], `+base+tc.extra+`}`)
			ha, err := hfArchFor(hfDir{fstest.MapFS{}, "test"}, c, "")
			if err != nil {
				t.Fatal(err)
			}
			cfg, err := ha.config(c, []string{"embed_out.weight"})
			if tc.refuse != "" {
				if err == nil || !strings.Contains(err.Error(), tc.refuse) {
					t.Fatalf("%v, want a refusal naming %q", err, tc.refuse)
				}
				return
			}
			if err != nil {
				t.Fatalf("a spelling the artefacts carry is refused: %v", err)
			}
			if cfg.NRot != tc.rot || cfg.RopeBase != tc.base {
				t.Errorf("rotary over %d of the head at base %v, want %d at %v",
					cfg.NRot, cfg.RopeBase, tc.rot, tc.base)
			}
		})
	}
}
