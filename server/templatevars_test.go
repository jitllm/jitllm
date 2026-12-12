package server

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/jitllm/jitllm/model"
)

// TestTemplateVarsDecodeTheRequestOnce: a request's template variables are
// decoded once, where they arrive as JSON, numbers kept as written, and a
// field that sets one sets its entry: templateVars allocates what one decode
// of the kwargs and the entry beside it do, and apiThink what its one-entry
// map does. A marshal-and-decode round trip on the path is the violation.
func TestTemplateVarsDecodeTheRequestOnce(t *testing.T) {
	kwargs := json.RawMessage(`{"enable_thinking": false, "probe": 3, "obj": {"k": [1, "a", null]}}`)
	effort := templateVar{"reasoning_effort", "low"}
	vars, err := templateVars(kwargs, "chat_template_kwargs", effort)
	if err != nil {
		t.Fatal(err)
	}
	if vars["probe"] != json.Number("3") || vars["enable_thinking"] != false || vars["reasoning_effort"] != "low" {
		t.Errorf("the variables %#v, want probe the number as written beside the rest", vars)
	}
	var sink model.TemplateVars
	once := testing.AllocsPerRun(200, func() {
		var v model.TemplateVars
		d := json.NewDecoder(bytes.NewReader(kwargs))
		d.UseNumber()
		if d.Decode(&v) == nil {
			v[effort.name] = effort.value
		}
		sink = v
	})
	got := testing.AllocsPerRun(200, func() {
		sink, err = templateVars(kwargs, "chat_template_kwargs", effort)
	})
	if err != nil || got > once {
		t.Errorf("templateVars: %v allocations, one decode and an entry %v (%v)", got, once, err)
	}
	var on any = false
	entry := testing.AllocsPerRun(200, func() { sink = model.TemplateVars{"enable_thinking": on} })
	think := testing.AllocsPerRun(200, func() { sink, err = apiThink(on) })
	if err != nil || think > entry {
		t.Errorf("apiThink: %v allocations, its entry's %v (%v)", think, entry, err)
	}
	t.Logf("templateVars %v allocations (one decode %v), apiThink %v (its entry %v)", got, once, think, entry)
	if len(sink) == 0 {
		t.Fatal("the variables went nowhere")
	}
}
