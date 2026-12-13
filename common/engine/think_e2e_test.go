//go:build linux

package engine

import (
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/common/session"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
)

// Qwen3's template reads enable_thinking: the loaded model publishes on and
// off, and the setting reaches the template. Off renders the template's
// empty reasoning block, so the reply carries none; on leaves the model to
// reason, as its default does.
func TestTheThinkingSettingReachesTheTemplate(t *testing.T) {
	p := testmodels.Path("Qwen3-0.6B-Q8_0.jlm")
	fresh.Must(t, p)
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	sh := newTestShell()
	st := sh.Store
	e := New(sh, sh.state())
	defer e.Close()
	e.Load(p)
	pump(t, sh, 120*time.Second, "the model to load", func() bool { return st.Loaded.Get() })
	if got := st.Thinks.Get(); !slices.Equal(got, []string{"on", "off"}) {
		t.Fatalf("published thinking settings %v, want [on off]", got)
	}

	reply := func(think string) session.Turn {
		r := st.AppendTurn(session.Turn{Role: session.RoleAssistant})
		q := "What is 17 times 23?"
		e.Send(session.ChatRequest{Chat: true, Messages: session.ChatMessages("", nil, q), Prompt: q, Reply: r,
			MaxTokens: 48, Sampling: session.Sampling{Temp: 0, Seed: 1}, Think: think})
		pump(t, sh, 120*time.Second, "the reply", func() bool { return !st.Busy.Get() && st.Turn(r).Tokens > 0 })
		return st.Turn(r)
	}
	if off := reply("off"); off.Think != "" || off.Text == "" {
		t.Errorf("thinking off: reasoning %q, answer %q; want no reasoning and an answer", off.Think, off.Text)
	}
	if on := reply("on"); on.Think == "" {
		t.Errorf("thinking on: no reasoning, answer %q", on.Text)
	}
}
