package engine

import (
	"reflect"
	"testing"

	"github.com/jitllm/jitllm/common/session"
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
