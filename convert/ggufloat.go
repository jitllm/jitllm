package convert

import (
	"fmt"
	"strings"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
)

// floatSidecars is the tensors beside a GGUF's NVFP4 and F8_E4M3 weights:
// each weight's ".scale", by the weight's name, and the names of every
// sidecar, ".input_scale" among them -- an activation's scale, which f32
// activations never read.
func floatSidecars(f *meta.File) (scale map[string]*meta.Tensor, sidecar map[string]bool) {
	scale, sidecar = map[string]*meta.Tensor{}, map[string]bool{}
	for i := range f.Tensors {
		w := &f.Tensors[i]
		base, ok := strings.CutSuffix(w.Name, ".weight")
		if !ok || !gguf.FloatBlocks(w.Type) {
			continue
		}
		for _, suffix := range []string{".scale", ".input_scale"} {
			if s, ok := f.Get(base + suffix); ok {
				sidecar[s.Name] = true
				if suffix == ".scale" {
					scale[w.Name] = s
				}
			}
		}
	}
	return scale, sidecar
}

// floatBlockRows lays GGUF NVFP4 or F8_E4M3 weight t's data out as the
// container's rows: quant.NVFP4's or quant.MXFP8's blocks, each row's global
// the weight's scale s for that row, 1 where it has none.
func floatBlockRows(f *meta.File, t *meta.Tensor, data []byte, s *meta.Tensor) ([]byte, quant.Type, error) {
	if len(t.Dims) < 2 || len(t.Dims) > 3 {
		return nil, 0, fmt.Errorf("convert: %s (%s) is %v, not a matrix or a bank of them", t.Name, t.Type, t.Dims)
	}
	k, rows, experts := int(t.Dims[0]), int(t.Dims[1]), 1
	if len(t.Dims) == 3 {
		experts = int(t.Dims[2])
	}
	global, err := rowGlobals(f, t, s, rows, experts)
	if err != nil {
		return nil, 0, err
	}
	n := uint64(k * rows * experts)
	if t.Type == gguf.NVFP4 {
		codes, scales, err := gguf.FP4Parts(data, n)
		if err != nil {
			return nil, 0, fmt.Errorf("convert: %s: %w", t.Name, err)
		}
		// One sheet a row: each row carries its own global.
		b, err := jlm.NV4Blocks(codes, scales, global, rows*experts, 1, k)
		return b, quant.NVFP4, err
	}
	vals, scales, err := gguf.FP8Parts(data, n)
	if err != nil {
		return nil, 0, fmt.Errorf("convert: %s: %w", t.Name, err)
	}
	b, err := jlm.MX8Blocks(vals, scales, global, rows*experts, k)
	return b, quant.MXFP8, err
}

// rowGlobals is each row's global of a weight of rows rows a matrix and
// experts matrices from its scale s, in the shapes the format states: one
// for every row, one a row (a matrix's), one a matrix (a bank's), or one a
// row of each matrix.
func rowGlobals(f *meta.File, t, s *meta.Tensor, rows, experts int) ([]float32, error) {
	g := make([]float32, rows*experts)
	if s == nil {
		for i := range g {
			g[i] = 1
		}
		return g, nil
	}
	if s.Type != quant.F32 {
		return nil, fmt.Errorf("convert: %s is %s; a weight's scale is F32", s.Name, s.Type)
	}
	e := jlm.Tensor{NDim: uint8(len(s.Dims)), Data: f.Bytes(s), Name: s.Name, Type: jlm.TypeF32}
	copy(e.Dims[:], s.Dims)
	x, err := vecOf(&e)
	if err != nil {
		return nil, err
	}
	shape := s.Dims
	for len(shape) > 0 && shape[len(shape)-1] == 1 {
		shape = shape[:len(shape)-1]
	}
	switch {
	case len(x) == 1:
		for i := range g {
			g[i] = x[0]
		}
	case experts == 1 && len(shape) == 1 && int(shape[0]) == rows:
		copy(g, x)
	case experts > 1 && len(shape) == 1 && int(shape[0]) == experts:
		for i := range g {
			g[i] = x[i/rows]
		}
	case experts > 1 && len(shape) == 2 && int(shape[0]) == rows && int(shape[1]) == experts:
		copy(g, x)
	default:
		return nil, fmt.Errorf("convert: %s is %v for %s %v: a weight's scale is one, one a row, one a matrix or one a row of each matrix",
			s.Name, s.Dims, t.Name, t.Dims)
	}
	return g, nil
}
