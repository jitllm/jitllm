package client

import (
	"encoding/json"
	"fmt"
	"strings"

	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TemplateVars is vars as ChatPrompt.template_vars carries them: the Go
// values a chat template binds (nil, bool, int, int64, float64, json.Number,
// string, []any, map[string]any), whole numbers kept whole. nil when there
// are none.
func TemplateVars(vars map[string]any) (map[string]*v1.TemplateValue, error) {
	if len(vars) == 0 {
		return nil, nil
	}
	out := make(map[string]*v1.TemplateValue, len(vars))
	for k, x := range vars {
		v, err := templateValue(x)
		if err != nil {
			return nil, fmt.Errorf("template variable %s%v", k, err)
		}
		out[k] = v
	}
	return out, nil
}

func templateValue(x any) (*v1.TemplateValue, error) {
	switch x := x.(type) {
	case nil:
		return &v1.TemplateValue{Kind: &v1.TemplateValue_NullValue{NullValue: &v1.TemplateNull{}}}, nil
	case bool:
		return &v1.TemplateValue{Kind: &v1.TemplateValue_BoolValue{BoolValue: x}}, nil
	case int:
		return &v1.TemplateValue{Kind: &v1.TemplateValue_IntValue{IntValue: int64(x)}}, nil
	case int64:
		return &v1.TemplateValue{Kind: &v1.TemplateValue_IntValue{IntValue: x}}, nil
	case float64:
		return &v1.TemplateValue{Kind: &v1.TemplateValue_FloatValue{FloatValue: x}}, nil
	case json.Number:
		if !strings.ContainsAny(string(x), ".eE") {
			if i, err := x.Int64(); err == nil {
				return &v1.TemplateValue{Kind: &v1.TemplateValue_IntValue{IntValue: i}}, nil
			}
		}
		f, err := x.Float64()
		if err != nil {
			return nil, fmt.Errorf(" is %q, no number", string(x))
		}
		return &v1.TemplateValue{Kind: &v1.TemplateValue_FloatValue{FloatValue: f}}, nil
	case string:
		return &v1.TemplateValue{Kind: &v1.TemplateValue_StringValue{StringValue: x}}, nil
	case []any:
		l := &v1.TemplateList{Items: make([]*v1.TemplateValue, len(x))}
		for i, y := range x {
			v, err := templateValue(y)
			if err != nil {
				return nil, fmt.Errorf("[%d]%v", i, err)
			}
			l.Items[i] = v
		}
		return &v1.TemplateValue{Kind: &v1.TemplateValue_ListValue{ListValue: l}}, nil
	case map[string]any:
		m := &v1.TemplateMap{Fields: make(map[string]*v1.TemplateValue, len(x))}
		for k, y := range x {
			v, err := templateValue(y)
			if err != nil {
				return nil, fmt.Errorf(".%s%v", k, err)
			}
			m.Fields[k] = v
		}
		return &v1.TemplateValue{Kind: &v1.TemplateValue_MapValue{MapValue: m}}, nil
	}
	return nil, fmt.Errorf(" is a %T, no template value", x)
}
