package server

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/server/client"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestTemplateVarsDecodeTheRequestOnce: a request's template variables are
// decoded once, where they arrive as JSON, numbers kept as written, and a
// field that sets one sets its entry: templateVars allocates what one decode
// of the kwargs and the entry beside it do, and apiThink what its one-entry
// map does. A marshal-and-decode round trip on the path is the violation.
func TestTemplateVarsDecodeTheRequestOnce(t *testing.T) {
	kwargs := json.RawMessage(`{"enable_thinking": false, "probe": 3, "obj": {"k": [1, "a", null]}}`)
	effort := templateVar{"reasoning_effort", "reasoning_effort", "low"}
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
	if err != nil || got > once && !raceEnabled {
		t.Errorf("templateVars: %v allocations, one decode and an entry %v (%v)", got, once, err)
	}
	var on any = false
	entry := testing.AllocsPerRun(200, func() { sink = model.TemplateVars{"enable_thinking": on} })
	think := testing.AllocsPerRun(200, func() { sink, err = apiThink(on) })
	if err != nil || think > entry && !raceEnabled {
		t.Errorf("apiThink: %v allocations, its entry's %v (%v)", think, entry, err)
	}
	t.Logf("templateVars %v allocations (one decode %v), apiThink %v (its entry %v)", got, once, think, entry)
	if len(sink) == 0 {
		t.Fatal("the variables went nowhere")
	}
}

// TestTemplateValuesRoundTrip: template variables sent as TemplateValues and
// read back on the wire are the values sent, whole numbers int64, lists and
// maps nested; a value of no kind is refused naming where it sits, and a Go
// value no template binds is refused before it is sent.
func TestTemplateValuesRoundTrip(t *testing.T) {
	sent := map[string]any{
		"n":   3,
		"obj": map[string]any{"k": []any{int64(1), 2.5, "a", nil, true, map[string]any{}}, "big": json.Number("9007199254740993")},
		"f":   json.Number("3.0"),
	}
	want := model.TemplateVars{
		"n":   int64(3),
		"obj": map[string]any{"k": []any{int64(1), 2.5, "a", nil, true, map[string]any{}}, "big": int64(9007199254740993)},
		"f":   3.0,
	}
	m, err := client.TemplateVars(sent)
	if err != nil {
		t.Fatal(err)
	}
	b, err := proto.Marshal(&v1.ChatPrompt{TemplateVars: m})
	if err != nil {
		t.Fatal(err)
	}
	var back v1.ChatPrompt
	if err := proto.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	got, err := wireVars(back.GetTemplateVars(), v1.Think_THINK_UNSPECIFIED)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("read back %#v (%v), want %#v", got, err, want)
	}
	if got, err := wireVars(nil, v1.Think_THINK_UNSPECIFIED); got != nil || err != nil {
		t.Errorf("no variables read back as %#v (%v)", got, err)
	}
	empty := map[string]*v1.TemplateValue{"obj": {Kind: &v1.TemplateValue_ListValue{ListValue: &v1.TemplateList{
		Items: []*v1.TemplateValue{{Kind: &v1.TemplateValue_BoolValue{}}, {}}}}}}
	if _, err := wireVars(empty, v1.Think_THINK_UNSPECIFIED); err == nil ||
		!strings.Contains(err.Error(), "template_vars.obj[1] sets no kind of value") {
		t.Errorf("a value of no kind: %v", err)
	}
	if _, err := client.TemplateVars(map[string]any{"obj": map[string]any{"x": float32(1)}}); err == nil ||
		!strings.Contains(err.Error(), "template variable obj.x is a float32") {
		t.Errorf("a float32: %v", err)
	}
}
