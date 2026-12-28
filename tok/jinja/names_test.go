package jinja

import (
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// Each statement and expression a variable can be read from, with the read
// in it alone: Names must find it in every one.
func TestTemplateNamesFindsEveryRead(t *testing.T) {
	for _, src := range []string{
		`{{ x }}`,
		`{% if x %}a{% endif %}`,
		`{% if a %}{% elif x %}b{% endif %}`,
		`{% if a %}{% else %}{{ x }}{% endif %}`,
		`{% for i in x %}{% endfor %}`,
		`{% for i in a if x %}{% endfor %}`,
		`{% for i in a %}{% else %}{{ x }}{% endfor %}`,
		`{% set y = x %}`,
		`{% set y %}{{ x }}{% endset %}`,
		`{% macro m(p=x) %}{% endmacro %}`,
		`{% macro m() %}{{ x }}{% endmacro %}`,
		`{% macro m() %}{% endmacro %}{% call m(x) %}{% endcall %}`,
		`{% filter upper %}{{ x }}{% endfilter %}`,
		`{{ a if b else x }}`,
		`{{ a.b[x] }}`,
		`{{ a[1:x] }}`,
		`{{ not x }}`,
		`{{ a ~ x }}`,
		`{{ f(k=x) }}`,
		`{{ a | default(x) }}`,
		`{{ a is sameas(x) }}`,
		`{{ [x] }}`,
		`{{ {"k": x} }}`,
	} {
		tpl, err := Compile(src)
		if err != nil {
			t.Fatalf("%s: %v", src, err)
		}
		if !slices.Contains(tpl.Names(), "x") {
			t.Errorf("%s: Names %v misses x", src, tpl.Names())
		}
	}
}

// The real templates: Qwen3.5's reads enable_thinking, gpt-oss's
// reasoning_effort, Gemma 3's neither.
func TestTemplateNamesReadTheThinkingVariables(t *testing.T) {
	for _, c := range []struct {
		file             string
		thinking, effort bool
	}{
		{"qwen3.5.jinja", true, false},
		{"gpt-oss.jinja", false, true},
		{"gemma3.jinja", false, false},
	} {
		src, err := os.ReadFile(testmodels.Ref(t, "tok/jinja/testdata/templates/"+c.file))
		if err != nil {
			t.Fatal(err)
		}
		tpl, err := Compile(string(src))
		if err != nil {
			t.Fatalf("%s: %v", c.file, err)
		}
		n := tpl.Names()
		if slices.Contains(n, "enable_thinking") != c.thinking || slices.Contains(n, "reasoning_effort") != c.effort {
			t.Errorf("%s: Names %v, want enable_thinking %v, reasoning_effort %v", c.file, n, c.thinking, c.effort)
		}
	}
}
