package model

import (
	"encoding/json"
	"errors"
	"testing"
	"time"
)

// varsTemplate writes what each variable a request may set renders as.
const varsTemplate = `{% for m in messages %}{{ m.role }}:{{ m.content }}
{% endfor %}{% if add_generation_prompt %}assistant:` +
	`{% if enable_thinking is defined and not enable_thinking %}<think></think>{% else %}<think>{% endif %}` +
	`{% endif %}{% if reasoning_effort is defined %}|{{ reasoning_effort }}|{{ n }}|{{ x }}|{{ obj.k[1] }}|` +
	`{{ obj.none is none }}{% endif %}`

// TestTemplateVarsReachTheTemplate: a request's variables are bound as the
// values they are -- a bool, a string, a number decoded as written or as a
// float, a nested object and list -- and a template renders as without them
// when none are given.
func TestTemplateVarsReachTheTemplate(t *testing.T) {
	msgs := []ChatMessage{{Role: "user", Content: "hi"}}
	render := func(vars TemplateVars) string {
		t.Helper()
		out, err := RenderChatTemplate(varsTemplate, "<s>", "</s>", nil, msgs,
			ChatOptions{Vars: vars, AddGenerationPrompt: true})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	if got, want := render(nil), "user:hi\nassistant:<think>"; got != want {
		t.Errorf("no variables: %q, want %q", got, want)
	}
	vars := TemplateVars{
		"enable_thinking":  false,
		"reasoning_effort": "low",
		"n":                json.Number("3"),
		"x":                1.5,
		"obj":              map[string]any{"k": []any{"a", "b"}, "none": nil},
	}
	if got, want := render(vars), "user:hi\nassistant:<think></think>|low|3|1.5|b|True"; got != want {
		t.Errorf("variables: %q, want %q", got, want)
	}
	if got, want := render(TemplateVars{"enable_thinking": true}), "user:hi\nassistant:<think>"; got != want {
		t.Errorf("enable_thinking true: %q, want %q", got, want)
	}
}

// TestTemplateVarsRefuseWhatTheRenderBinds: a name the render binds itself
// -- its messages, tool_choice, each key of its context -- is refused with a
// TemplateVarError naming it, and so is a value that is no template value,
// at the top or nested.
func TestTemplateVarsRefuseWhatTheRenderBinds(t *testing.T) {
	msgs := []ChatMessage{{Role: "user", Content: "hi"}}
	clock := func() time.Time { return time.Unix(0, 0) }
	for _, c := range []struct {
		name  string
		vars  TemplateVars
		tools []byte
	}{
		{"messages", TemplateVars{"messages": []any{}}, nil},
		{"tool_choice", TemplateVars{"tool_choice": "auto"}, nil},
		{"tools", TemplateVars{"tools": []any{}}, nil},
		{"tools", TemplateVars{"tools": []any{}}, []byte(`[{"type":"function","function":{"name":"f"}}]`)},
		{"documents", TemplateVars{"documents": nil}, nil},
		{"add_generation_prompt", TemplateVars{"add_generation_prompt": false}, nil},
		{"bos_token", TemplateVars{"bos_token": "<x>"}, nil},
		{"eos_token", TemplateVars{"eos_token": "<x>"}, nil},
		{"strftime_now", TemplateVars{"strftime_now": "x"}, nil},
		{"x", TemplateVars{"x": struct{}{}}, nil},
		{"x", TemplateVars{"x": []any{"a", int32(1)}}, nil},
		{"x", TemplateVars{"x": map[string]any{"k": map[string]any{"j": complex(1, 0)}}}, nil},
	} {
		src := `{{ messages[0].content }}{% if tools %}{{ tools | length }}{% endif %}`
		_, err := RenderChatTemplate(src, "<s>", "</s>", clock, msgs, ChatOptions{Tools: c.tools, Vars: c.vars})
		var tv *TemplateVarError
		if !errors.As(err, &tv) || tv.Name != c.name {
			t.Errorf("%v: %v, want a TemplateVarError naming %s", c.vars, err, c.name)
		}
	}
}
