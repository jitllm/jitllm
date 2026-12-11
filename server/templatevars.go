package server

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// templateVar is one template variable a request field sets; an empty
// string sets nothing.
type templateVar struct {
	name  string
	value any
}

// templateVars is a request's template variables (ChatInput.Vars): the
// object kwargs, the request's field named field, with each of set beside
// it. A variable named both ways is refused unless the two agree. nil when
// there are none.
func templateVars(kwargs json.RawMessage, field string, set ...templateVar) ([]byte, error) {
	var vars map[string]json.RawMessage
	if len(kwargs) > 0 && string(kwargs) != "null" {
		if err := json.Unmarshal(kwargs, &vars); err != nil {
			return nil, fmt.Errorf("%w: %s is an object of template variables: %v", ErrInvalid, field, err)
		}
	}
	for _, v := range set {
		if v.value == "" {
			continue
		}
		b, err := json.Marshal(v.value)
		if err != nil {
			return nil, fmt.Errorf("%w: %s: %v", ErrInvalid, v.name, err)
		}
		if old, ok := vars[v.name]; ok {
			var c bytes.Buffer
			if json.Compact(&c, old) != nil || !bytes.Equal(c.Bytes(), b) {
				return nil, fmt.Errorf("%w: %s is %s and %s.%s is %s; give one", ErrInvalid, v.name, b, field, v.name, old)
			}
		}
		if vars == nil {
			vars = map[string]json.RawMessage{}
		}
		vars[v.name] = b
	}
	if len(vars) == 0 {
		return nil, nil
	}
	return json.Marshal(vars)
}
