package engine

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestEnableThinkingWritesQwen3sBlockClosed: Qwen3's own template, given
// enable_thinking false, writes its reasoning block closed after the
// generation prompt, and given true or nothing writes none; the prompts
// differ there and nowhere else.
func TestEnableThinkingWritesQwen3sBlockClosed(t *testing.T) {
	src := testmodels.Path("Qwen3-0.6B-Q8_0.gguf")
	if _, err := os.Stat(src); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	m, err := model.Open(jlmOf(t, src))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	msgs := []model.ChatMessage{{Role: "user", Content: "Why is the sky blue?"}}
	render := func(vars model.TemplateVars) string {
		t.Helper()
		out, err := m.ChatPrompt(msgs, model.ChatOptions{Vars: vars, AddGenerationPrompt: true})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	none := render(nil)
	on := render(model.TemplateVars{"enable_thinking": true})
	off := render(model.TemplateVars{"enable_thinking": false})
	if on != none {
		t.Errorf("enable_thinking true rendered %q, without it %q", on, none)
	}
	const block = "<think>\n\n</think>\n\n"
	if !strings.HasSuffix(on, "<|im_start|>assistant\n") || off != on+block {
		t.Errorf("enable_thinking false rendered %q; true %q, want it followed by %q alone", off, on, block)
	}
	ids, err := m.ChatIDs(msgs, model.ChatOptions{Vars: model.TemplateVars{"enable_thinking": false},
		AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	if want := m.Vocab.EncodeSpecial(off, false); !slices.Equal(ids, want) {
		t.Errorf("ChatIDs with enable_thinking false is %v, the prompt's ids %v", ids, want)
	}
}
