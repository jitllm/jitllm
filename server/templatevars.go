package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"

	"github.com/jitllm/jitllm/model"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// templateVar is one template variable the request field by sets; an empty
// name or string sets nothing.
type templateVar struct {
	by, name string
	value    any
}

// templateVars is a request's template variables (ChatInput.Vars): the
// object kwargs, the request's field named field, decoded once with its
// numbers kept as written, with each of set beside it. A variable named both
// ways is refused unless the two agree. nil when there are none.
func templateVars(kwargs json.RawMessage, field string, set ...templateVar) (model.TemplateVars, error) {
	var vars model.TemplateVars
	if len(kwargs) > 0 {
		d := json.NewDecoder(bytes.NewReader(kwargs))
		d.UseNumber()
		if err := d.Decode(&vars); err != nil {
			return nil, fmt.Errorf("%w: %s is an object of template variables: %v", ErrInvalid, field, err)
		}
	}
	return setVars(vars, field, set...)
}

// setVars is vars, the request's field named field, with each of set beside
// them. A variable named both ways is refused unless the two agree. nil when
// there are none.
func setVars(vars model.TemplateVars, field string, set ...templateVar) (model.TemplateVars, error) {
	for _, v := range set {
		if v.name == "" || v.value == "" {
			continue
		}
		if old, ok := vars[v.name]; ok && old != v.value {
			return nil, fmt.Errorf("%w: %s is %s and %s.%s is %s; give one", ErrInvalid, v.by, varText(v.value),
				field, v.name, varText(old))
		}
		if vars == nil {
			vars = model.TemplateVars{}
		}
		vars[v.name] = v.value
	}
	if len(vars) == 0 {
		return nil, nil
	}
	return vars, nil
}

// wireVars is the Connect surface's template variables and think as Go
// values, whole numbers int64: nil when there are none.
func wireVars(m map[string]*v1.TemplateValue, think v1.Think) (model.TemplateVars, error) {
	var vars model.TemplateVars
	if len(m) > 0 {
		vars = make(model.TemplateVars, len(m))
	}
	for k, v := range m {
		x, err := wireValue(v)
		if err != nil {
			return nil, fmt.Errorf("%w: template_vars.%s%v", ErrInvalid, k, err)
		}
		vars[k] = x
	}
	t, err := wireThink(think)
	if err != nil {
		return nil, err
	}
	tv, err := thinkVar(t)
	if err != nil {
		return nil, err
	}
	return setVars(vars, "template_vars", tv)
}

// wireValue is v as the Go value the template binds. The error names where
// inside v it went wrong.
func wireValue(v *v1.TemplateValue) (any, error) {
	switch k := v.GetKind().(type) {
	case *v1.TemplateValue_NullValue:
		return nil, nil
	case *v1.TemplateValue_BoolValue:
		return k.BoolValue, nil
	case *v1.TemplateValue_IntValue:
		return k.IntValue, nil
	case *v1.TemplateValue_FloatValue:
		return k.FloatValue, nil
	case *v1.TemplateValue_StringValue:
		return k.StringValue, nil
	case *v1.TemplateValue_ListValue:
		items := k.ListValue.GetItems()
		out := make([]any, len(items))
		for i, x := range items {
			var err error
			if out[i], err = wireValue(x); err != nil {
				return nil, fmt.Errorf("[%d]%v", i, err)
			}
		}
		return out, nil
	case *v1.TemplateValue_MapValue:
		fields := k.MapValue.GetFields()
		out := make(map[string]any, len(fields))
		for f, x := range fields {
			y, err := wireValue(x)
			if err != nil {
				return nil, fmt.Errorf(".%s%v", f, err)
			}
			out[f] = y
		}
		return out, nil
	}
	return nil, errors.New(" sets no kind of value")
}

// wireThink is think as /api/chat's think writes it: true, false, "low",
// "medium" or "high", nil when unspecified.
func wireThink(think v1.Think) (any, error) {
	switch think {
	case v1.Think_THINK_UNSPECIFIED:
		return nil, nil
	case v1.Think_THINK_ON:
		return true, nil
	case v1.Think_THINK_OFF:
		return false, nil
	case v1.Think_THINK_LOW:
		return "low", nil
	case v1.Think_THINK_MEDIUM:
		return "medium", nil
	case v1.Think_THINK_HIGH:
		return "high", nil
	}
	return nil, fmt.Errorf("%w: think %d is no Think", ErrInvalid, think)
}

// varText is a variable's value as a refusal writes it.
func varText(v any) string {
	switch x := v.(type) {
	case nil:
		return "null"
	case string:
		return strconv.Quote(x)
	}
	return fmt.Sprint(v)
}
