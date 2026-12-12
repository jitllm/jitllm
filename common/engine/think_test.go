package engine

import (
	"os"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/common/session"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// A request's thinking setting is the template variable it names, set over
// an entry of that name, on the local engine; the service, which sets the
// variable itself from think, gets the typed think and not the entry.
func TestAThinkingSettingIsTheVariableItSets(t *testing.T) {
	req := session.ChatRequest{Think: "off", TemplateVars: map[string]any{"enable_thinking": true, "x": 1}}
	if got := chatOptions(req).Vars; !reflect.DeepEqual(map[string]any(got), map[string]any{"enable_thinking": false, "x": 1}) {
		t.Errorf("local vars %v", got)
	}
	vars, think, err := varsOf(req)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := vars["enable_thinking"]; ok || vars["x"] == nil || think != v1.Think_THINK_OFF {
		t.Errorf("service vars %v, think %v", vars, think)
	}
	if req.TemplateVars["enable_thinking"] != true {
		t.Error("the request's own variables were changed")
	}
	for s, want := range map[string]v1.Think{"": v1.Think_THINK_UNSPECIFIED, "on": v1.Think_THINK_ON,
		"low": v1.Think_THINK_LOW, "medium": v1.Think_THINK_MEDIUM, "high": v1.Think_THINK_HIGH} {
		if got := thinkOf(s); got != want {
			t.Errorf("thinkOf(%q) = %v, want %v", s, got, want)
		}
	}
	if got := chatOptions(session.ChatRequest{TemplateVars: map[string]any{"x": 1}}).Vars; !reflect.DeepEqual(map[string]any(got), map[string]any{"x": 1}) {
		t.Errorf("no setting changed the variables: %v", got)
	}
}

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
