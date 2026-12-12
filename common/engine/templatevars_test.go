package engine

import (
	"maps"
	"testing"

	"github.com/jitllm/jitllm/common/session"
)

// TestATurnCarriesItsTemplateVars: a chat turn's template variables reach the
// render on both paths -- the local engine's options and the remote's
// ChatPrompt -- and a turn without any carries none.
func TestATurnCarriesItsTemplateVars(t *testing.T) {
	vars := map[string]any{"enable_thinking": false, "reasoning_effort": "low"}
	req := session.ChatRequest{Chat: true, Messages: []session.ChatMessage{{Role: "user", Content: "hi"}},
		TemplateVars: vars}
	if o := chatOptions(req); !maps.Equal(o.Vars, vars) || !o.AddGenerationPrompt {
		t.Errorf("the local render's options %+v, want the turn's variables", o)
	}
	p, err := promptOf(req)
	if err != nil {
		t.Fatal(err)
	}
	if got := p.GetChat().GetTemplateVars().AsMap(); !maps.Equal(got, vars) {
		t.Errorf("the remote's ChatPrompt carries %v, want %v", got, vars)
	}
	req.TemplateVars = nil
	if p, err = promptOf(req); err != nil || p.GetChat().GetTemplateVars() != nil {
		t.Errorf("a turn without variables sent %v (%v)", p.GetChat().GetTemplateVars(), err)
	}
	if o := chatOptions(req); o.Vars != nil {
		t.Errorf("a turn without variables renders with %v", o.Vars)
	}
}
