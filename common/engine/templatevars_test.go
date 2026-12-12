package engine

import (
	"maps"
	"testing"

	"github.com/jitllm/jitllm/common/session"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestATurnCarriesItsTemplateVars: a chat turn's template variables reach the
// render on both paths -- the local engine's options and the remote's
// ChatPrompt -- and a turn without any carries none.
func TestATurnCarriesItsTemplateVars(t *testing.T) {
	vars := map[string]any{"enable_thinking": false, "reasoning_effort": "low", "n": 3}
	req := session.ChatRequest{Chat: true, Messages: []session.ChatMessage{{Role: "user", Content: "hi"}},
		TemplateVars: vars}
	if o := chatOptions(req); !maps.Equal(o.Vars, vars) || !o.AddGenerationPrompt {
		t.Errorf("the local render's options %+v, want the turn's variables", o)
	}
	p, err := promptOf(req)
	if err != nil {
		t.Fatal(err)
	}
	got := p.GetChat().GetTemplateVars()
	if _, ok := got["enable_thinking"].GetKind().(*v1.TemplateValue_BoolValue); !ok || got["enable_thinking"].GetBoolValue() {
		t.Errorf("the remote's enable_thinking is %v, want false", got["enable_thinking"])
	}
	if v := got["reasoning_effort"]; v.GetStringValue() != "low" {
		t.Errorf("the remote's reasoning_effort is %v, want low", v)
	}
	if v, ok := got["n"].GetKind().(*v1.TemplateValue_IntValue); !ok || v.IntValue != 3 || len(got) != len(vars) {
		t.Errorf("the remote's ChatPrompt carries %v, want %v, n the integer 3", got, vars)
	}
	req.TemplateVars = nil
	if p, err = promptOf(req); err != nil || p.GetChat().GetTemplateVars() != nil {
		t.Errorf("a turn without variables sent %v (%v)", p.GetChat().GetTemplateVars(), err)
	}
	if o := chatOptions(req); o.Vars != nil {
		t.Errorf("a turn without variables renders with %v", o.Vars)
	}
}
