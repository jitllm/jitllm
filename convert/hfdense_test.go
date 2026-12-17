package convert

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// c6HFDir is where scripts/c6gold.py keeps the HuggingFace directories it
// writes its GGUFs from (its CV_HF, by default $JITLLM_MODELS/hf), so one set of weights reaches the
// container through both converters.
func c6HFDir() string {
	if d := os.Getenv("JITLLM_C6_HF"); d != "" {
		return d
	}
	return testmodels.Path("hf")
}

// TestDenseSafetensorsMatchesItsGGUF converts each fixture whose class and
// GGUF architecture are both stated
// twice -- the HuggingFace directory directly, and the GGUF
// convert_hf_to_gguf.py wrote from the same directory -- and demands the same
// container: every Config field, and every tensor byte for byte (both are F32,
// so a permutation, a role or a dropped tensor is an inequality, not a
// tolerance). The GGUF path is gated against transformers on the host and every
// device; this is what makes the safetensors path the same answer rather than a
// second reading of the same config.json.
func TestDenseSafetensorsMatchesItsGGUF(t *testing.T) {
	compared := 0
	for _, name := range []string{"synth-smollm3", "synth-arcee", "synth-seedoss", "synth-olmo2",
		"synth-exaone4", "synth-mistral3", "synth-olmo2-gqa", "synth-olmo3", "synth-apertus", "synth-olmo",
		"synth-gptneox", "synth-gptneox-ser", "synth-gemma4", "synth-gemma4-kv", "synth-gemma4-moe",
		"synth-gemma4-e", "synth-gemma4-e-ragged", "synth-gemma4-wide", "synth-gemma3", "synth-gemma2", "synth-glm4"} {
		t.Run(name, func(t *testing.T) {
			dir := filepath.Join(c6HFDir(), name)
			gp := testmodels.Path(name + ".gguf")
			for _, p := range []string{filepath.Join(dir, "config.json"), gp} {
				if _, err := os.Stat(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v (scripts/c6gold.py %s writes both; JITLLM_C6_HF names "+
						"its HuggingFace directory) -- this gate proved nothing", err, name)
				}
			}
			a, b := hfSource(t, dir), ggufSource(t, gp)
			ca, cb := reflect.ValueOf(*a.Config), reflect.ValueOf(*b.Config)
			// Where one side states no block graphs (its class or
			// architecture states none yet), the other's are held by its
			// own gates against its reference, and so are the parts it
			// states beside them.
			oneStates := len(a.Config.Blocks.Of) == 0 || len(b.Config.Blocks.Of) == 0
			for i := 0; i < ca.NumField(); i++ {
				n := ca.Type().Field(i).Name
				if !ca.Type().Field(i).IsExported() || (n == "Blocks" || n == "Front") && oneStates {
					continue
				}
				x, y := ca.Field(i).Interface(), cb.Field(i).Interface()
				if !reflect.DeepEqual(x, y) {
					t.Errorf("Config.%s: safetensors %v, gguf %v", ca.Type().Field(i).Name, x, y)
				}
			}
			type key struct {
				role         jlm.Role
				block, index int32
			}
			ta := map[key]*jlm.Tensor{}
			for i := range a.Tensors {
				ta[key{a.Tensors[i].Role, a.Tensors[i].Block, a.Tensors[i].Index}] = &a.Tensors[i]
			}
			same := 0
			for i := range b.Tensors {
				e := &b.Tensors[i]
				k := key{e.Role, e.Block, e.Index}
				x, ok := ta[k]
				if !ok {
					t.Errorf("the gguf has %v block %d and safetensors does not", e.Role, e.Block)
					continue
				}
				delete(ta, k)
				switch {
				case x.Type != e.Type || x.NDim != e.NDim || x.Dims != e.Dims:
					t.Errorf("%v block %d: safetensors %v %v, gguf %v %v",
						e.Role, e.Block, x.Type, x.Dims[:x.NDim], e.Type, e.Dims[:e.NDim])
				case !bytes.Equal(x.Data, e.Data):
					t.Errorf("%v block %d: the bytes differ", e.Role, e.Block)
				default:
					same++
				}
			}
			for k := range ta {
				t.Errorf("safetensors has %v block %d and the gguf does not", k.role, k.block)
			}
			if same == 0 {
				t.Fatal("no tensor compared -- this gate proved nothing")
			}
			compared++
			if !t.Failed() {
				t.Logf("every Config field and %d tensors identical", same)
			}
		})
	}
	if compared == 0 {
		t.Skip("no pair on this box -- this gate proved nothing")
	}
}

// hfConfigOf is readHFConfig over config.json text.
func hfConfigOf(t *testing.T, js string) *hfConfig {
	t.Helper()
	c, err := readHFConfig(hfDir{fstest.MapFS{"config.json": {Data: []byte(js)}}, "test"})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// TestDenseHFClassDefaults gates the class defaults, which no fixture can:
// save_pretrained writes every key, so a fixture never has one absent. Each
// case is a config.json missing the keys whose default differs from llama's,
// against what transformers' own config class resolves them to (checked with
// <Class>Config.from_dict in the reference venv). A converter that took
// llama's default reads a different number in every row.
func TestDenseHFClassDefaults(t *testing.T) {
	const base = `"hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4,
		"num_attention_heads": 4, "vocab_size": 100`
	head := []string{"lm_head.weight"}
	for _, tc := range []struct {
		class string
		extra string
		names []string
		check func(c *Config) string
	}{
		{"SmolLM3ForCausalLM", ``, nil, func(c *Config) string {
			// kv 4, base 2e6, eps 1e-6, tied, NoPE every 4th layer.
			return denseOK(c.NKVHead == 4 && c.RopeBase == 2e6 && c.RMSEps == 1e-6 &&
				c.Flags.Has(jlm.FlagTiedEmbd) && c.NCtx == 32768 &&
				c.Flags.Has(jlm.FlagNoPEGlobal) && c.SWAPeriod == 4 && c.SWAWindow == 0)
		}},
		{"SmolLM3ForCausalLM", `, "no_rope_layer_interval": 2, "sliding_window": 4096`, nil, func(c *Config) string {
			// use_sliding_window defaults to false, so the window is unread.
			return denseOK(c.SWAPeriod == 2 && c.SWAWindow == 0)
		}},
		{"ArceeForCausalLM", ``, head, func(c *Config) string {
			return denseOK(c.NKVHead == 4 && c.HeadDim == 16 && c.Flags.Has(jlm.FlagReLU2) && c.NCtx == 4096 &&
				c.RMSEps == 1e-5 && !c.Flags.Has(jlm.FlagTiedEmbd))
		}},
		{"ArceeForCausalLM", `, "hidden_act": "silu"`, head, func(c *Config) string {
			// ArceeMLP applies whatever hidden_act names, ungated: SiLU is
			// no activation flag, and no gate tensor makes it ungated.
			return denseOK(!c.Flags.Has(jlm.FlagReLU2) && !c.Flags.Has(jlm.FlagGELU))
		}},
		{"SeedOssForCausalLM", ``, head, func(c *Config) string {
			return denseOK(c.NKVHead == 8 && c.HeadDim == 128 && c.NRot == 128 && c.RMSEps == 1e-6 &&
				c.NCtx == 524288 && c.Flags.Has(jlm.FlagRopeNeox))
		}},
		{"Olmo2ForCausalLM", ``, head, func(c *Config) string {
			return denseOK(c.NKVHead == 4 && c.HeadDim == 16 && c.RopeBase == 1e4 && c.SWAWindow == 0 &&
				c.Flags.Has(jlm.FlagQKNormWide))
		}},
		{"Olmo3ForCausalLM", ``, head, func(c *Config) string {
			// Window 4096 on three layers in four, base 5e5 for both kinds.
			return denseOK(c.Stated.ropeScaleSWA == 1 && c.SWAWindow == 4096 && c.SWAPeriod == 4 &&
				c.RopeBase == 5e5 && c.RopeBaseSWA == 5e5 && !c.Flags.Has(jlm.FlagNoPEGlobal))
		}},
		{"Olmo3ForCausalLM", `, "rope_theta": 10000.0`, head, func(c *Config) string {
			// The class pops rope_theta for the full layers alone: the
			// sliding ones keep 5e5.
			return denseOK(c.Stated.ropeScaleSWA == 1 && c.RopeBase == 1e4 && c.RopeBaseSWA == 5e5)
		}},
		{"Olmo3ForCausalLM", `, "num_key_value_heads": 2, "rope_scaling": {"rope_type": "yarn", "factor": 8.0,
			"original_max_position_embeddings": 8192}`, head, func(c *Config) string {
			// YaRN on the full layers, with its magnitude; the sliding
			// layers' plain rotary is the arch's (SWARopePlain).
			return denseOK(c.Stated.ropeScaleSWA == 1 && c.NKVHead == 2 && c.YarnFactor == 8 &&
				c.YarnOrigCtx == 8192 && c.AttnFactor > 1.2 && c.AttnFactor < 1.21 && c.RopeBaseSWA == 5e5)
		}},
		{"Olmo2ForCausalLM", `, "num_key_value_heads": 2`, head, func(c *Config) string {
			return denseOK(c.Name == "olmo2" && c.NKVHead == 2 && c.Flags.Has(jlm.FlagQKNormWide))
		}},
		{"Olmo3ForCausalLM", `, "sliding_window": null`, head, func(c *Config) string {
			return denseOK(c.SWAWindow == 0 && c.SWAPeriod == 0)
		}},
		{"Exaone4ForCausalLM", `, "num_key_value_heads": 2`, head, func(c *Config) string {
			// Window 4096 on three layers in four, NoPE on the fourth.
			return denseOK(c.SWAWindow == 4096 && c.SWAPeriod == 4 && c.Flags.Has(jlm.FlagNoPEGlobal) &&
				!c.Flags.Has(jlm.FlagQKNormWide) && c.NCtx == 2048)
		}},
		{"Exaone4ForCausalLM", `, "num_key_value_heads": 2, "sliding_window": null,
			"layer_types": ["full_attention", "full_attention", "full_attention", "full_attention"]`, head,
			func(c *Config) string {
				return denseOK(c.SWAWindow == 0 && !c.Flags.Has(jlm.FlagNoPEGlobal))
			}},
		{"Exaone4ForCausalLM", `, "num_key_value_heads": 2, "layer_types": ["sliding_attention",
			"full_attention", "full_attention", "sliding_attention"]`, head, func(c *Config) string {
			// Sliding layers no period describes: each block's own window,
			// and the full layers' NoPE read off them.
			return denseOK(c.SWAPeriod == 0 && c.SWAWindow == 4096 && slices.Equal(c.Windows, []uint32{4096, 0, 0, 4096}) &&
				c.Sliding(0) && !c.Sliding(1) && !c.Sliding(2) && c.Sliding(3) && c.Flags.Has(jlm.FlagNoPEGlobal))
		}},
		{"Ministral3ForCausalLM", `, "num_key_value_heads": 2, "rope_theta": 5.0`, head, func(c *Config) string {
			// No rope_parameters: the class's own YaRN dict, whose base is
			// 1e6 whatever rope_theta says; head_dim 128.
			return denseOK(c.HeadDim == 128 && c.RopeBase == 1e6 && c.YarnFactor == 16 &&
				c.YarnOrigCtx == 16384 && c.AttnTempScale == float32(0.1) && c.AttnTempFloor == 16384 &&
				c.AttnFactor == 1 && c.YarnLogMul == 0 && c.NCtx == 262144)
		}},
		{"Ministral3ForCausalLM", `, "num_key_value_heads": 2, "rope_theta": 7.0, "rope_parameters": {"rope_type": "default",
			"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 16384}`, head, func(c *Config) string {
			// A rope_parameters object that states no base leaves the
			// top-level rope_theta, which the class's own default dict never
			// reaches.
			return denseOK(c.RopeBase == 7 && c.YarnFactor == 0)
		}},
		{"Ministral3ForCausalLM", `, "num_key_value_heads": 2, "rope_parameters": {"rope_type": "default",
			"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 16384}`, head, func(c *Config) string {
			return denseOK(c.RopeBase == 1e4 && c.YarnFactor == 0)
		}},
		{"Gemma2ForCausalLM", `, "num_attention_heads": 8`, nil, func(c *Config) string {
			// The class alternates, sliding first, so four layers slide every
			// other one; head_dim 256, kv a FLAT 4 (not the head count, which
			// is 8 here), window 4096, base 1e4, both softcaps the class's
			// own, tied.
			return denseOK(c.NKVHead == 4 && c.NHead == 8 && c.HeadDim == 256 && c.NRot == 256 && c.RopeBase == 1e4 &&
				c.SWAWindow == 4096 && c.SWAPeriod == 2 && c.AttnSoftcap == 50 && c.FinalSoftcap == 30 &&
				c.Flags.Has(jlm.FlagTiedEmbd) && !c.Flags.Has(jlm.FlagQKNorm) && c.NCtx == 8192 &&
				c.RMSEps == 1e-6 && c.AttnScale == 0)
		}},
		{"Gemma2ForCausalLM", `, "query_pre_attn_scalar": 64, "attn_logit_softcapping": null,
			"final_logit_softcapping": null`, nil, func(c *Config) string {
			// A softcap stated null is none, and query_pre_attn_scalar is the
			// softmax scale the reference drops.
			return denseOK(c.AttnSoftcap == 0 && c.FinalSoftcap == 0 &&
				c.AttnScale > 0.1249 && c.AttnScale < 0.1251)
		}},
		{"Gemma2ForCausalLM", `, "head_dim": 128`, nil, func(c *Config) string {
			// An absent query_pre_attn_scalar is the class's 256, NOT the head
			// width: a narrower head leaves the scale at 1/sqrt(256).
			return denseOK(c.HeadDim == 128 && c.AttnScale > 0.0624 && c.AttnScale < 0.0626)
		}},
		{"Glm4ForCausalLM", ``, head, func(c *Config) string {
			// kv 2 whatever the head count is, head_dim 128, HALF of each head
			// rotated, base 1e4, eps 1.5625e-07, the head untied.
			return denseOK(c.NKVHead == 2 && c.HeadDim == 128 && c.NRot == 64 &&
				c.RopeBase == 1e4 && c.RMSEps == float32(1.5625e-07) &&
				!c.Flags.Has(jlm.FlagTiedEmbd) && c.NCtx == 131072 && c.SWAWindow == 0)
		}},
		{"Glm4ForCausalLM", `, "head_dim": 64, "partial_rotary_factor": 0.25`, head, func(c *Config) string {
			// The legacy top-level spelling, which the class mirrors into
			// rope_parameters only where that dict does not state it.
			return denseOK(c.HeadDim == 64 && c.NRot == 16)
		}},
		{"Gemma3ForCausalLM", ``, nil, func(c *Config) string {
			// No layer_types: the class's 5:1 pattern, which over four layers
			// slides every one -- Gemma 3 does NOT force its last layer full,
			// as Gemma 4 does. head_dim 256, kv 4, base 1e6 for the global
			// layers and 1e4 for the sliding ones, window 4096, tied, no
			// final softcap (the releases state none).
			return denseOK(c.NKVHead == 4 && c.HeadDim == 256 && c.NRot == 256 &&
				c.RopeBase == 1e6 && c.RopeBaseSWA == 1e4 && c.SWAWindow == 4096 &&
				c.SWAPeriod == allLocal(4) && c.Flags.Has(jlm.FlagTiedEmbd) &&
				c.Flags.Has(jlm.FlagQKNorm) && c.NCtx == 131072 && c.RMSEps == 1e-6 &&
				c.FinalSoftcap == 0 && c.AttnScale == 0 && !c.Flags.Has(jlm.FlagNonCausal))
		}},
		{"Gemma3ForCausalLM", `, "layer_types": ["sliding_attention", "sliding_attention",
			"sliding_attention", "full_attention"], "final_logit_softcapping": 30.0`, nil, func(c *Config) string {
			// The pattern is READ from layer_types, which the GGUF cannot
			// carry for this architecture: a global layer every fourth, not
			// the architecture's sixth.
			return denseOK(c.SWAPeriod == 4 && c.SWAWindow == 4096 && c.FinalSoftcap == 30)
		}},
		{"Gemma3ForCausalLM", `, "rope_theta": 8000000.0, "rope_local_base_freq": 20000.0`, nil,
			func(c *Config) string {
				// The spelling every RELEASE carries: a top-level rope_theta
				// and a top-level local base, with no rope_parameters object
				// at all. transformers 5 migrates both, so no fixture saved by
				// it can reach them -- and a statement that reads only the
				// object converts every fixture and refuses every release.
				// The releases' third legacy key, a top-level rope_scaling, is
				// read by TestGemma3RealConfigMatchesItsGGUF, where gemma-3-1b
				// carries it as null.
				return denseOK(c.RopeBase == 8e6 && c.RopeBaseSWA == 2e4)
			}},
		{"Gemma3ForCausalLM", `, "head_dim": 128`, nil, func(c *Config) string {
			// An absent query_pre_attn_scalar is the class's 256, NOT the head
			// width.
			return denseOK(c.HeadDim == 128 && c.AttnScale > 0.0624 && c.AttnScale < 0.0626)
		}},
		{"Gemma3ForCausalLM", `, "query_pre_attn_scalar": 64, "use_bidirectional_attention": true`, nil,
			func(c *Config) string {
				// query_pre_attn_scalar is the softmax scale, which the
				// reference drops and hardcodes n_embd/n_head for the 27B;
				// a bidirectional Gemma 3 is not causal.
				return denseOK(c.AttnScale > 0.1249 && c.AttnScale < 0.1251 && c.Flags.Has(jlm.FlagNonCausal))
			}},
		{"Gemma4ForCausalLM", `, "global_head_dim": 32, "hidden_size_per_layer_input": 0`, nil, func(c *Config) string {
			// No layer_types: the class's own 5:1 pattern, which over four
			// layers slides every one -- and then forces the last to attend
			// to the whole context. head_dim 256 on the sliding layers and
			// the stated 32 on the global one, kv 4, base 1e6 for the global
			// layers and 1e4 for the sliding ones, window 512, tied.
			return denseOK(c.NKVHead == 4 && c.HeadDim == 32 && c.HeadDimV == 0 &&
				c.Stated.sliding != nil && c.Stated.sliding.HeadDim == 256 &&
				c.RopeBase == 1e6 && c.RopeBaseSWA == 1e4 && c.SWAWindow == 512 && c.SWAPeriod == 4 &&
				c.Flags.Has(jlm.FlagTiedEmbd) && c.Flags.Has(jlm.FlagQKNorm) &&
				c.Flags2.Has(jlm.Flag2VNorm) && c.NCtx == 131072 && c.RMSEps == 1e-6 &&
				c.NRot == 32 && c.Stated.sliding.NRot == 256 && c.PLEDim == 0)
		}},
		{"Gemma4ForCausalLM", `, "global_head_dim": 32, "hidden_size_per_layer_input": 0,
			"layer_types": ["sliding_attention", "sliding_attention",
			"sliding_attention", "sliding_attention"]`, nil, func(c *Config) string {
			// The last layer is forced to full attention whatever the config
			// states, as the class forces it: three sliding layers and a
			// global one, not four sliding ones.
			return denseOK(c.SWAPeriod == 4 && c.SWAWindow == 512)
		}},
		{"Gemma4ForCausalLM", `, "hidden_size_per_layer_input": 0,
			"per_layer_config": {"3": {"head_dim": 32, "num_key_value_heads": 1}},
			"attention_k_eq_v": true`, nil, func(c *Config) string {
			// The global layers' geometry read off per_layer_config, which is
			// where a transformers-saved config states it: one kv head on the
			// last layer and four on the sliding ones.
			return denseOK(c.HeadDim == 32 && c.NKVHeadAt(3) == 1 && c.NKVHeadAt(0) == 4)
		}},
	} {
		t.Run(tc.class, func(t *testing.T) {
			c := hfConfigOf(t, fmt.Sprintf(`{"architectures": [%q], %s%s}`, tc.class, base, tc.extra))
			ha, err := hfArchFor(hfDir{fstest.MapFS{}, "test"}, c, "")
			if err != nil {
				t.Fatal(err)
			}
			cfg, err := ha.config(c, tc.names)
			if err != nil {
				t.Fatal(err)
			}
			if why := tc.check(cfg); why != "" {
				t.Errorf("%s%s: %+v", tc.class, tc.extra, *cfg)
			}
		})
	}
}

// TestGemma4PerLayerInputDefaultsToTheClasss: an absent
// hidden_size_per_layer_input is the class's 256 and not the reference
// converter's zero (which reads the key as `.get(...) or 0`), so a config that
// omits it states per-layer embeddings -- and a checkpoint without the table
// is refused by its width rather than read as a model with no per-layer
// inputs. The recorded difference is .notes/divergences.md's.
func TestGemma4PerLayerInputDefaultsToTheClasss(t *testing.T) {
	const base = `"hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4,
		"num_attention_heads": 4, "vocab_size": 100, "global_head_dim": 32`
	for _, tc := range []struct{ extra, want string }{
		{``, "per-layer inputs 256 wide"},
		{`, "hidden_size_per_layer_input": 0`, ""},
	} {
		c := hfConfigOf(t, fmt.Sprintf(`{"architectures": ["Gemma4ForCausalLM"], %s%s}`, base, tc.extra))
		a, err := hfArchFor(hfDir{fstest.MapFS{}, "test"}, c, "")
		if err != nil {
			t.Fatal(err)
		}
		switch _, err := a.config(c, nil); {
		case tc.want == "" && err != nil:
			t.Errorf("the control is refused: %v", err)
		case tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)):
			t.Errorf("%s: %v, want a refusal naming %q", tc.extra, err, tc.want)
		}
	}
}

// TestDenseLibraryRefusesWhatItDoesNotName: an MLP bias (mlp_bias) and a gate
// on Arcee's ungated FFN are tensors no file names, refused by name where the
// checkpoint carries them.
func TestDenseLibraryRefusesWhatItDoesNotName(t *testing.T) {
	lib, err := modelLibrary()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ class, name string }{
		{"SeedOssForCausalLM", "model.layers.0.mlp.up_proj.bias"},
		{"Olmo2ForCausalLM", "model.layers.0.mlp.down_proj.bias"},
		{"ArceeForCausalLM", "model.layers.0.mlp.up_proj.bias"},
		{"ArceeForCausalLM", "model.layers.0.mlp.gate_proj.weight"},
	} {
		mj := lib[tc.class]
		if mj == nil {
			t.Fatalf("no %s in the library", tc.class)
		}
		a, err := mj.hfArch()
		if err != nil {
			t.Fatal(err)
		}
		if _, _, _, ignored, err := a.identify(tc.name, nil); err == nil || ignored {
			t.Errorf("%s: %s is not refused (ignored %v)", tc.class, tc.name, ignored)
		}
		// The control: the same block's names the file states are read.
		if _, _, _, _, err := a.identify("model.layers.0.mlp.up_proj.weight", nil); err != nil {
			t.Errorf("%s: the control is refused: %v", tc.class, err)
		}
	}
}

// TestDenseRotaryOrderNeedsTheWholeHead: the files that reorder q and k into
// adjacent rotary pairs reorder the whole head, as their classes rotate all of
// it; a partial_rotary_factor, which those classes do not read, is refused at
// the config (mjGraphKeys), never reordered part-way.
func TestDenseRotaryOrderNeedsTheWholeHead(t *testing.T) {
	lib, err := modelLibrary()
	if err != nil {
		t.Fatal(err)
	}
	for _, class := range []string{"ArceeForCausalLM", "SmolLM3ForCausalLM"} {
		for _, partial := range []string{"", `, "partial_rotary_factor": 0.5`} {
			c := hfConfigOf(t, fmt.Sprintf(`{"architectures": [%q], "vocab_size": 100, "hidden_size": 64,
			  "intermediate_size": 96, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
			  "head_dim": 16, "tie_word_embeddings": false%s}`, class, partial))
			a, err := lib[class].hfArch()
			if err != nil {
				t.Fatal(err)
			}
			_, err = a.config(c, []string{"lm_head.weight"})
			if partial != "" {
				if err == nil || !strings.Contains(err.Error(), "does not read it") {
					t.Errorf("%s%s: %v, want the unread factor refused", class, partial, err)
				}
				continue
			}
			if err != nil {
				t.Fatalf("%s: %v", class, err)
			}
			e := jlm.Tensor{Name: "model.layers.0.self_attn.q_proj.weight", NDim: 2, Type: jlm.TypeF32}
			e.Dims[0], e.Dims[1] = 64, 64
			if err := a.shape(&e); err != nil {
				t.Errorf("%s: the whole head's reorder is refused: %v", class, err)
			}
		}
	}
}

func denseOK(ok bool) string {
	if ok {
		return ""
	}
	return "wrong"
}

// TestDenseHFRefusals: what the GGUF path refuses by name, the safetensors
// path refuses by name too.
func TestDenseHFRefusals(t *testing.T) {
	const base = `"hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4,
		"num_attention_heads": 4, "vocab_size": 100`
	head := []string{"lm_head.weight"}
	for _, tc := range []struct{ class, extra, want string }{
		{"Olmo3ForCausalLM", `, "num_key_value_heads": 4, "rope_parameters": {"full_attention":
			{"rope_type": "default", "rope_theta": 5e5}, "sliding_attention": {"rope_type": "yarn", "factor": 8.0,
			"original_max_position_embeddings": 8192, "rope_theta": 5e5}}`, "rotary scaling on its sliding_attention"},
		{"Olmo3ForCausalLM", `, "num_key_value_heads": 4, "rope_scaling": {"rope_type": "linear", "factor": 8.0}`,
			"rotary scaling on its full_attention"},
		{"Olmo3ForCausalLM", `, "num_key_value_heads": 4, "rope_parameters": {"full_attention":
			{"rope_type": "default", "rope_theta": 5e5, "partial_rotary_factor": 0.5},
			"sliding_attention": {"rope_type": "default", "rope_theta": 5e5}}`, "partial_rotary_factor is 0.5"},
		{"Olmo3ForCausalLM", `, "num_key_value_heads": 4, "rope_parameters": {"full_attention":
			{"rope_type": "default", "rope_theta": 5e5},
			"sliding_attention": {"rope_type": "default", "rope_theta": 5e5, "partial_rotary_factor": 0.5}}`,
			"partial_rotary_factor is 0.5"},
		{"Olmo3ForCausalLM", `, "num_key_value_heads": 4, "rope_scaling": {"rope_type": "yarn", "factor": 8.0,
			"original_max_position_embeddings": 8192, "partial_rotary_factor": 0.5}`, "partial_rotary_factor is 0.5"},
		{"Olmo3ForCausalLM", `, "num_key_value_heads": 4, "layer_types": ["sliding_attention", "chunked_attention",
			"sliding_attention", "full_attention"]`, "chunked_attention"},
		{"Exaone4ForCausalLM", `, "num_key_value_heads": 2, "layer_types": ["sliding_attention", "chunked_attention",
			"sliding_attention", "full_attention"]`, "chunked_attention"},
		{"Ministral3ForCausalLM", `, "num_key_value_heads": 2, "rope_parameters": {"rope_type": "default",
			"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 16384, "partial_rotary_factor": 0.5}`,
			"partial_rotary_factor is 0.5"},
		{"Ministral3ForCausalLM", `, "num_key_value_heads": 2, "rope_scaling": {"rope_type": "default",
			"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 16384, "partial_rotary_factor": 0.5}`,
			"partial_rotary_factor is 0.5"},
		{"SmolLM3ForCausalLM", `, "no_rope_layers": [1, 0, 1, 1], "tie_word_embeddings": false`, "not every"},
		{"Ministral3ForCausalLM", `, "num_key_value_heads": 2, "rope_parameters": {"rope_type": "default"}`,
			"llama_4_scaling_beta"},
		{"ArceeForCausalLM", `, "hidden_act": "gelu"`, "activation gelu"},
		{"SeedOssForCausalLM", `, "rope_parameters": {"rope_type": "dynamic", "factor": 4.0}`, "dynamic"},
	} {
		c := hfConfigOf(t, fmt.Sprintf(`{"architectures": [%q], %s%s}`, tc.class, base, tc.extra))
		ha, err := hfArchFor(hfDir{fstest.MapFS{}, "test"}, c, "")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ha.config(c, head); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s%s: %v, want a refusal naming %q", tc.class, tc.extra, err, tc.want)
		}
	}
}
