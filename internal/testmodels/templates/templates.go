// Package templates is where a test finds a publisher's chat template
// without a repository file: each is read where its publisher serves it --
// a file, a tokenizer_config.json's chat_template, or a GGUF's
// tokenizer.chat_template read by range from its header -- pinned to a commit
// and held to the sha256 of the template's bytes, and kept in
// testmodels.FetchedDir.
//
// Tests only, like testmodels.
package templates

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/hf"
	"github.com/jitllm/jitllm/internal/testmodels"
)

type from int

const (
	fromConfig from = iota // a tokenizer_config.json's chat_template
	fromGGUF               // a GGUF's tokenizer.chat_template
)

// extracted is a template read out of a larger file: name is the file name a
// test asks for, named the entry of a chat_template list (Cohere's
// default/rag/tool_use), sha256 the template's.
type extracted struct {
	name   string
	from   from
	ref    hf.Ref
	named  string
	sha256 string
}

func extractedTemplates() []extracted {
	return []extracted{
		{"qwen2.5.jinja", fromGGUF, hf.Ref{Repo: "Qwen/Qwen2.5-1.5B-Instruct-GGUF", Rev: "91cad51170dc346986eccefdc2dd33a9da36ead9", File: "qwen2.5-1.5b-instruct-q4_k_m.gguf"}, "", "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4"},
		{"qwen3.jinja", fromGGUF, hf.Ref{Repo: "Qwen/Qwen3-0.6B-GGUF", Rev: "23749fefcc72300e3a2ad315e1317431b06b590a", File: "Qwen3-0.6B-Q8_0.gguf"}, "", "57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361"},
		{"qwen3-next.jinja", fromGGUF, hf.Ref{Repo: "unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF", Rev: "6688872b7a4e5eb8a121ceea08009530a024ba1d", File: "Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf"}, "", "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326"},
		{"internvl3.jinja", fromGGUF, hf.Ref{Repo: "ggml-org/InternVL3-1B-Instruct-GGUF", Rev: "c622c04f3b46dc8ef733ca64ffb25a800c4041cc", File: "InternVL3-1B-Instruct-Q8_0.gguf"}, "", "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"},
		{"jamba.jinja", fromGGUF, hf.Ref{Repo: "ai21labs/AI21-Jamba-Reasoning-3B-GGUF", Rev: "462e08a43c3c32f6b8b85f79ff0796e484d7b65a", File: "jamba-reasoning-3b-Q4_K_M.gguf"}, "", "6e3792152925b6b4d5d701ec224d3bb3f20d560f8b80d992bd5be179cf0b2010"},
		{"granite4.jinja", fromGGUF, hf.Ref{Repo: "ibm-granite/granite-4.0-micro-GGUF", Rev: "55cded3dcb8ab9f0fdd5373f4e960ffb7fda1c61", File: "granite-4.0-micro-Q4_K_M.gguf"}, "", "9524df67b77a7b25a2dfee898f75b316a157eb9d855b51e32aeac79d7c8a83ce"},
		{"exaone4.jinja", fromGGUF, hf.Ref{Repo: "LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF", Rev: "162446400ea4596377a3ce1d3ddffa32971af0a6", File: "EXAONE-4.0-1.2B-Q4_K_M.gguf"}, "", "de64119ec8394ec3619221283a05fc8019c9a319cbdf2a471fe1ee8c36119616"},
		{"smollm3.jinja", fromGGUF, hf.Ref{Repo: "unsloth/SmolLM3-3B-GGUF", Rev: "a7bc17204c8a326d6bd6e466e076959eddae2025", File: "SmolLM3-3B-Q4_K_M.gguf"}, "", "68a3faf7ce81c5483069595f9d37bbcbd1d55c9a969e7a00dc5f7675c84b9222"},
		{"falcon-h1.jinja", fromGGUF, hf.Ref{Repo: "tiiuae/Falcon-H1-0.5B-Instruct-GGUF", Rev: "9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2", File: "Falcon-H1-0.5B-Instruct-Q4_K_M.gguf"}, "", "b4bb2b3167994b1bfae42fb74d7166f94340bbea2d9dba3f2591e3261adcfb4e"},
		{"qwen3.5.jinja", fromGGUF, hf.Ref{Repo: "unsloth/Qwen3.5-4B-GGUF", Rev: "e87f176479d0855a907a41277aca2f8ee7a09523", File: "Qwen3.5-4B-Q4_K_M.gguf"}, "", "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67"},
		{"deepseek-v3.2.jinja", fromConfig, hf.Ref{Repo: "deepseek-ai/DeepSeek-V3.2-Exp", Rev: "194c67e12b1b0d6df0ef373ddcf215bc84027409", File: "tokenizer_config.json"}, "", "6e50812c1ed791d81930e675021f2524b075f5f23558305b7eef5c030b4c61f2"},
		{"gpt-oss.jinja", fromGGUF, hf.Ref{Repo: "ggml-org/gpt-oss-20b-GGUF", Rev: "41e8a94d15d62070b36cf4553a0250717ecf46b8", File: "gpt-oss-20b-MXFP4.gguf"}, "", "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146"},
		{"mistral-v0.3.jinja", fromGGUF, hf.Ref{Repo: "bartowski/Mistral-7B-Instruct-v0.3-GGUF", Rev: "61fd4167fff3ab01ee1cfe0da183fa27a944db48", File: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"}, "", "26a59556925c987317ce5291811ba3b7f32ec4c647c400c6cc7e3a9993007ba7"},
		{"ministral3.jinja", fromGGUF, hf.Ref{Repo: "mistralai/Ministral-3-3B-Instruct-2512-GGUF", Rev: "eb599d408350ea2bb60452cb86be7c7b2fc28227", File: "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"}, "", "d28d7df94f0fd7e8d0075a22c473333d6e7dd2bc4c36c83e8b975300a0fb94bc"},
		{"granite3.3.jinja", fromGGUF, hf.Ref{Repo: "ibm-granite/granite-3.3-2b-instruct-GGUF", Rev: "7cdf86ccd1f1bb3491c9b7017b033f2e51367397", File: "granite-3.3-2b-instruct-Q4_K_M.gguf"}, "", "8a58e18acd9ca00a43a285fe6ba3760efbda06b5ab7fb57875bfacd72957ed5e"},
		{"nemotron-h.jinja", fromGGUF, hf.Ref{Repo: "bartowski/nvidia_NVIDIA-Nemotron-Nano-9B-v2-GGUF", Rev: "b2daccafb3d123ea94653720a0db1f5db9c698ff", File: "nvidia_NVIDIA-Nemotron-Nano-9B-v2-Q4_K_M.gguf"}, "", "b7a3a520a4bc1beae6a25d615f9215580df8eea926f488256c2bef74039433c0"},
		{"command-r7b.tool_use.jinja", fromConfig, hf.Ref{Repo: "mlx-community/c4ai-command-r7b-12-2024-bf16", Rev: "f111eceb4c3dba69b2a4f5dc9f57f293fb416b8a", File: "tokenizer_config.json"}, "tool_use", "6129eb16f7904019b1375cedc7bd9a9cb533615767ed8dfbd6fb87af3a6bcaaf"},
		{"command-r.tool_use.jinja", fromConfig, hf.Ref{Repo: "mlx-community/aya-expanse-8b-4bit", Rev: "3a7cee37dd4ab4ed76642f61f6253da4748e63ba", File: "tokenizer_config.json"}, "tool_use", "3a06dd2315c5fad58fb45ffe6bf91e012519104eb1817cb97b9924a6d9767702"},
		{"phi4-mini.jinja", fromConfig, hf.Ref{Repo: "microsoft/Phi-4-mini-instruct", Rev: "cfbefacb99257ffa30c83adab238a50856ac3083", File: "tokenizer_config.json"}, "", "febf589225c9728ab791f52e8897d7607a823d45368f0a4c92fa68997b40cce9"},
		{"llama3.jinja", fromGGUF, hf.Ref{Repo: "bartowski/Llama-3.2-1B-Instruct-GGUF", Rev: "067b946cf014b7c697f3654f621d577a3e3afd1c", File: "Llama-3.2-1B-Instruct-Q4_K_M.gguf"}, "", "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4"},
		{"lfm2-moe.jinja", fromGGUF, hf.Ref{Repo: "LiquidAI/LFM2-8B-A1B-GGUF", Rev: "145e98524a2ed11d35a45e0080febcee063749b6", File: "LFM2-8B-A1B-Q4_K_M.gguf"}, "", "89e790f027916b5a2bca145a6a8454e06ffc7a5043bf3b6d97829aff86bb543f"},
		{"hunyuan.jinja", fromGGUF, hf.Ref{Repo: "bartowski/tencent_Hunyuan-0.5B-Instruct-GGUF", Rev: "13f644b4c489c577f186b77f268e5e598a3ad4c7", File: "tencent_Hunyuan-0.5B-Instruct-Q4_K_M.gguf"}, "", "751a70cee1051a921a7592530b5d75766faae8a6ad9d61d72daff0e31246bc3c"},
	}
}

// Read is the chat template a test names by file: an extracted one from this
// package's table, any other the whole file testmodels' artifacts table pins
// under templates/.
func Read(t testing.TB, file string) string {
	t.Helper()
	for _, e := range extractedTemplates() {
		if e.name == file {
			p := testmodels.Kept(t, "templates/"+file, e.sha256, e.ref.String(), func() ([]byte, error) { return extract(e) })
			b, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			return string(b)
		}
	}
	return string(testmodels.ReadFetched(t, "templates/"+file))
}

// maxConfig bounds a tokenizer_config.json read (RULE 9): a few hundred KB.
const maxConfig = 16 << 20

func extract(e extracted) ([]byte, error) {
	var c hf.Client
	rm, err := c.OpenRemote(e.ref)
	if err != nil {
		return nil, err
	}
	if e.from == fromGGUF {
		f, err := gguf.OpenAt(rm.Name(), rm, rm.Size())
		if err != nil {
			return nil, err
		}
		defer f.Close()
		s, ok := f.KV["tokenizer.chat_template"].String()
		if !ok {
			return nil, fmt.Errorf("%s states no tokenizer.chat_template", e.ref)
		}
		return []byte(s), nil
	}
	if rm.Size() > maxConfig {
		return nil, fmt.Errorf("%s is %d bytes, over %d", e.ref, rm.Size(), maxConfig)
	}
	b := make([]byte, rm.Size())
	if _, err := rm.ReadAt(b, 0); err != nil {
		return nil, err
	}
	var cfg tokenizerConfig
	if err := json.Unmarshal(b, &cfg); err != nil {
		return nil, fmt.Errorf("%s: %w", e.ref, err)
	}
	var one string
	if err := json.Unmarshal(cfg.ChatTemplate, &one); err == nil && e.named == "" {
		return []byte(one), nil
	}
	var list []namedTemplate
	if err := json.Unmarshal(cfg.ChatTemplate, &list); err != nil {
		return nil, fmt.Errorf("%s: chat_template is neither a template nor a list of named ones", e.ref)
	}
	for _, l := range list {
		if l.Name == e.named {
			return []byte(l.Template), nil
		}
	}
	return nil, fmt.Errorf("%s holds no chat_template named %q", e.ref, e.named)
}

type tokenizerConfig struct {
	ChatTemplate json.RawMessage `json:"chat_template"`
}

type namedTemplate struct {
	Name     string `json:"name"`
	Template string `json:"template"`
}
