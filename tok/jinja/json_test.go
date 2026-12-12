package jinja

import (
	"bytes"
	"encoding/json"
	"testing"
)

// TestToJSONKeepsKeyOrder: a tool schema decoded with FromJSON renders through
// tojson -- compact and indented -- in the order it was written, exactly as
// Python's json.dumps writes it. Llama-3.x templates use the indented form
// for every tool.
func TestToJSONKeepsKeyOrder(t *testing.T) {
	v, err := FromJSON([]byte(`{"b": 1, "a": [1, 2.5, "x<y"], "c": {}, "d": []}`))
	if err != nil {
		t.Fatal(err)
	}
	for src, want := range map[string]string{
		"{{ x | tojson }}":           `{"b": 1, "a": [1, 2.5, "x<y"], "c": {}, "d": []}`,
		"{{ x | tojson(indent=2) }}": "{\n  \"b\": 1,\n  \"a\": [\n    1,\n    2.5,\n    \"x<y\"\n  ],\n  \"c\": {},\n  \"d\": []\n}",
		"{{ x.a[0] + 1 }}":           "2",
	} {
		tpl, err := Compile(src)
		if err != nil {
			t.Fatal(err)
		}
		got, err := tpl.Render(map[string]any{"x": v})
		if err != nil {
			t.Fatal(err)
		}
		if got != want {
			t.Errorf("%s:\n got  %q\n want %q", src, got, want)
		}
	}
	if _, err := FromJSON([]byte(`{"a": 1} x`)); err == nil {
		t.Error("trailing data was accepted")
	}
}

// TestFromGoValueTakesADecodedJSONValue: every value a decoded JSON document
// holds -- map[string]any, []any, float64 or json.Number, bool, string, nil
// -- converts, none to Undefined; decoded with its numbers kept, it is the value
// FromJSON reads from the same text (keys sorted, as FromGoValue writes a map),
// and decoded plainly its numbers are floats.
func TestFromGoValueTakesADecodedJSONValue(t *testing.T) {
	const doc = `{"a": 1, "b": 2.5, "c": true, "d": "s", "e": null, "f": [1, {"g": false}], "h": {"i": [], "j": {}}}`
	want, err := FromJSON([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}
	var plain, numbered map[string]any
	if err := json.Unmarshal([]byte(doc), &plain); err != nil {
		t.Fatal(err)
	}
	d := json.NewDecoder(bytes.NewReader([]byte(doc)))
	d.UseNumber()
	if err := d.Decode(&numbered); err != nil {
		t.Fatal(err)
	}
	var undefined func(v Value) bool
	undefined = func(v Value) bool {
		switch {
		case v.IsUndefined():
			return true
		case v.IsList():
			for _, x := range v.AsList().Items {
				if undefined(x) {
					return true
				}
			}
		case v.IsDict():
			for _, x := range v.AsDict().Data {
				if undefined(x) {
					return true
				}
			}
		}
		return false
	}
	for name, src := range map[string]map[string]any{"plain": plain, "numbered": numbered} {
		v := FromGoValue(src)
		if !v.IsDict() || undefined(v) {
			t.Errorf("%s: %s, want every value converted", name, v.JSON())
		}
	}
	if got := FromGoValue(numbered).JSON(); got != want.JSON() {
		t.Errorf("numbers kept: %s, FromJSON's %s", got, want.JSON())
	}
	a := FromGoValue(plain).AsDict().Data["a"]
	if !a.IsFloat() || a.AsFloat() != 1 {
		t.Errorf("a plainly decoded 1 is %s %v, want the float", a.typeName(), a)
	}
}
