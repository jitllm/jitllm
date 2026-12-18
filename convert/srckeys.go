package convert

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/tok/jinja"
)

// maxSrcArray is the longest array of a source's keys a recipe reads; a
// vocabulary's arrays are not hyperparameters.
const maxSrcArray = 1 << 16

// ggufKeys is f's architecture keys, the namespace stripped, as a recipe
// reads them (the fact src): scalars, and arrays of numbers.
func ggufKeys(f *meta.File) jinja.Value {
	d := jinja.NewDict()
	pre := f.Arch() + "."
	for k, v := range f.KV {
		name, ok := strings.CutPrefix(k, pre)
		if !ok {
			continue
		}
		if x, ok := ggufValue(v); ok {
			d.AsDict().Set(name, x)
		}
	}
	return d
}

// ggufEnv is f's architecture keys as a model.json expression reads them: a
// path is the key past the architecture's prefix, a number a float64, an
// array a list.
func ggufEnv(f *meta.File) exprEnv {
	pre := f.Arch() + "."
	return func(path string) any {
		v, ok := f.KV[pre+path]
		if !ok {
			return nil
		}
		x, ok := ggufValue(v)
		if !ok {
			return nil
		}
		return ggufAny(x)
	}
}

func ggufAny(x jinja.Value) any {
	switch {
	case x.IsInt():
		return float64(x.AsInt())
	case x.IsFloat():
		return x.AsFloat()
	case x.IsString():
		return x.AsString()
	case x.IsBool():
		return x.AsBool()
	case x.IsList():
		items := x.AsList().Items
		out := make([]any, len(items))
		for i, it := range items {
			out[i] = ggufAny(it)
		}
		return out
	}
	return nil
}

// ggufValue is one key's value, false for one a recipe does not read.
func ggufValue(v meta.Value) (jinja.Value, bool) {
	switch v.Type {
	case meta.String:
		s, ok := v.String()
		return jinja.NewString(s), ok
	case meta.Bool:
		i, ok := v.Int()
		return jinja.NewBool(i != 0), ok
	case meta.Float32, meta.Float64:
		f, ok := v.Float()
		return jinja.NewFloat(f), ok
	case meta.Array:
		if v.N > maxSrcArray {
			return jinja.Value{}, false
		}
		var items []jinja.Value
		switch v.Elem {
		case meta.Float32:
			fs, err := v.Float32s()
			if err != nil {
				return jinja.Value{}, false
			}
			for _, f := range fs {
				items = append(items, jinja.NewFloat(float64(f)))
			}
		default:
			is, err := v.Uint64s()
			if err != nil {
				return jinja.Value{}, false
			}
			for _, i := range is {
				items = append(items, jinja.NewInt(int64(i)))
			}
		}
		return jinja.NewList(items), true
	}
	i, ok := v.Int()
	return jinja.NewInt(i), ok
}

// hfKeys is a safetensors source's own configuration as a recipe reads it
// (the fact src): every scalar and every array of numbers the file states, by
// the dotted path it sits at -- "vision_config.image_size" for the vision
// configuration's picture side, "scale_factor" for a key at the root. It is
// ggufKeys' twin for a source that is not a GGUF, so a statement addresses
// the vocabulary its own publisher wrote rather than one translated into
// another file format's key names.
//
// An object nests, so a path names one scalar; a list of numbers is a list, a
// list of anything else is skipped, as a vocabulary's arrays are not
// hyperparameters (maxSrcArray).
func hfKeys(raw []byte) (jinja.Value, error) {
	var top map[string]any
	if err := json.Unmarshal(raw, &top); err != nil {
		return jinja.Undefined(), fmt.Errorf("convert: the source's configuration: %w", err)
	}
	d := jinja.NewDict()
	var walk func(prefix string, m map[string]any)
	walk = func(prefix string, m map[string]any) {
		for k, v := range m {
			at := k
			if prefix != "" {
				at = prefix + "." + k
			}
			switch x := v.(type) {
			case map[string]any:
				walk(at, x)
			case []any:
				if len(x) > maxSrcArray {
					continue
				}
				out := make([]jinja.Value, 0, len(x))
				for _, e := range x {
					n, ok := e.(float64)
					if !ok {
						out = nil
						break
					}
					out = append(out, jinja.NewFloat(n))
				}
				if out != nil {
					d.AsDict().Set(at, jinja.NewList(out))
				}
			case float64:
				if x == math.Trunc(x) && math.Abs(x) < 1<<53 {
					d.AsDict().Set(at, jinja.NewInt(int64(x)))
				} else {
					d.AsDict().Set(at, jinja.NewFloat(x))
				}
			case string:
				d.AsDict().Set(at, jinja.NewString(x))
			case bool:
				d.AsDict().Set(at, jinja.NewBool(x))
			}
		}
	}
	walk("", top)
	return d, nil
}
