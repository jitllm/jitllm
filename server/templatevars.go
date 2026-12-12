package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"

	"google.golang.org/protobuf/types/known/structpb"

	"github.com/jitllm/jitllm/model"
)

// templateVar is one template variable a request field sets; an empty
// string sets nothing.
type templateVar struct {
	name  string
	value any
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
	for _, v := range set {
		if v.value == "" {
			continue
		}
		if old, ok := vars[v.name]; ok && old != v.value {
			return nil, fmt.Errorf("%w: %s is %s and %s.%s is %s; give one", ErrInvalid, v.name, varText(v.value),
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

// structVars is the Connect surface's template variables: the Struct's
// values as Go values, nil when there are none.
func structVars(s *structpb.Struct) model.TemplateVars {
	if len(s.GetFields()) == 0 {
		return nil
	}
	return s.AsMap()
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
