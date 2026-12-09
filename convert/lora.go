package convert

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/jitllm/jitllm/convert/safetensors"
)

// WithAdapters merges LoRA adapters into a safetensors model's matrices at
// conversion, so the container holds the merged weights: each a directory
// of PEFT's adapter_config.json and adapter_model.safetensors, every
// adapter's scaled product added to the weight it names in f32, in the
// order given, the sum rounded once to the weight's type.
func WithAdapters(dirs ...string) Option {
	return func(o *options) { o.adapters = append(o.adapters, dirs...) }
}

// loraMerge is the adapters a conversion merges, by the source tensor each
// names.
type loraMerge struct {
	files []*safetensors.File
	by    map[string][]loraPair
}

// loraPair is one adapter's down (A, r rows of the weight's inputs) and up
// (B, the weight's rows of r) halves and its scale.
type loraPair struct {
	// of is the adapter's place in the order they merge.
	of    int
	f     *safetensors.File
	a, b  *safetensors.Tensor
	scale float32
}

// adapterConfig is what an adapter_config.json states that the merge reads.
type adapterConfig struct {
	R            int            `json:"r"`
	Alpha        float64        `json:"lora_alpha"`
	RSLoRA       bool           `json:"use_rslora"`
	DoRA         bool           `json:"use_dora"`
	FanInFanOut  bool           `json:"fan_in_fan_out"`
	Bias         string         `json:"bias"`
	PeftType     string         `json:"peft_type"`
	ModulesSaved []any          `json:"modules_to_save"`
	RankPattern  map[string]any `json:"rank_pattern"`
	AlphaPattern map[string]any `json:"alpha_pattern"`
}

// openAdapters opens dirs' adapters; nil for none.
func openAdapters(dirs []string) (*loraMerge, error) {
	if len(dirs) == 0 {
		return nil, nil
	}
	m := &loraMerge{by: map[string][]loraPair{}}
	for _, d := range dirs {
		if err := m.open(d); err != nil {
			m.Close()
			return nil, err
		}
	}
	return m, nil
}

func (m *loraMerge) open(dir string) error {
	b, err := os.ReadFile(filepath.Join(dir, "adapter_config.json"))
	if err != nil {
		return fmt.Errorf("convert: an adapter: %w", err)
	}
	var c adapterConfig
	if err := json.Unmarshal(b, &c); err != nil {
		return fmt.Errorf("convert: %s: adapter_config.json: %w", dir, err)
	}
	switch {
	case c.PeftType != "" && c.PeftType != "LORA":
		return fmt.Errorf("convert: %s is a %s adapter, and only LoRA merges: %w", dir, c.PeftType, ErrNotImplemented)
	case c.R < 1 || !(c.Alpha > 0):
		return fmt.Errorf("convert: %s: an adapter of rank %d and alpha %g", dir, c.R, c.Alpha)
	case c.DoRA || c.FanInFanOut || c.Bias != "" && c.Bias != "none" || len(c.ModulesSaved) != 0 ||
		len(c.RankPattern) != 0 || len(c.AlphaPattern) != 0:
		return fmt.Errorf("convert: %s: an adapter with DoRA, fan_in_fan_out, a bias, saved modules or per-module ranks: %w",
			dir, ErrNotImplemented)
	}
	scale := c.Alpha / float64(c.R)
	if c.RSLoRA {
		scale = c.Alpha / math.Sqrt(float64(c.R))
	}
	f, err := safetensors.Open(filepath.Join(dir, "adapter_model.safetensors"))
	if err != nil {
		return err
	}
	m.files = append(m.files, f)
	halves := map[string][2]*safetensors.Tensor{}
	for i := range f.Tensors {
		t := &f.Tensors[i]
		rest, ok := strings.CutPrefix(t.Name, "base_model.model.")
		var half int
		switch {
		case ok && strings.HasSuffix(rest, ".lora_A.weight"):
			rest = strings.TrimSuffix(rest, ".lora_A.weight")
		case ok && strings.HasSuffix(rest, ".lora_B.weight"):
			rest, half = strings.TrimSuffix(rest, ".lora_B.weight"), 1
		default:
			return fmt.Errorf("convert: %s: %q is no LoRA half: %w", dir, t.Name, ErrNotImplemented)
		}
		h := halves[rest]
		h[half] = t
		halves[rest] = h
	}
	for rest, h := range halves {
		a, bt := h[0], h[1]
		if a == nil || bt == nil || len(a.Shape) != 2 || len(bt.Shape) != 2 || a.Shape[0] != uint64(c.R) || bt.Shape[1] != uint64(c.R) {
			return fmt.Errorf("convert: %s: %s's LoRA halves are not a rank-%d pair", dir, rest, c.R)
		}
		m.by[rest] = append(m.by[rest], loraPair{of: len(m.files) - 1, f: f, a: a, b: bt, scale: float32(scale)})
	}
	return nil
}

// Close closes the adapters' files.
func (m *loraMerge) Close() {
	if m == nil {
		return
	}
	for _, f := range m.files {
		f.Close()
	}
}

// bind renames each adapter by the source tensor it names: the module's
// weight, under the model's own prefix where the adapter's model is the
// source's inner one. A name neither or both places is refused.
func (m *loraMerge) bind(has func(string) bool) error {
	if m == nil {
		return nil
	}
	by := map[string][]loraPair{}
	for rest, ps := range m.by {
		own, inner := rest+".weight", "model."+rest+".weight"
		switch {
		case has(own) == has(inner):
			return fmt.Errorf("convert: an adapter names %s, which the model holds as neither or both of %s and %s", rest, own, inner)
		case has(own):
			by[own] = append(by[own], ps...)
		default:
			by[inner] = append(by[inner], ps...)
		}
	}
	for _, ps := range by {
		slices.SortStableFunc(ps, func(a, b loraPair) int { return a.of - b.of })
	}
	m.by = by
	return nil
}

// has says an adapter names the source's tensor name.
func (m *loraMerge) has(name string) bool { return m != nil && len(m.by[name]) != 0 }

// apply is data, the weight t of the source names, with every adapter of
// it added.
func (m *loraMerge) apply(name string, t *safetensors.Tensor, data []byte) ([]byte, error) {
	ps := m.by[name]
	if len(ps) == 0 {
		return data, nil
	}
	if len(t.Shape) != 2 {
		return nil, fmt.Errorf("convert: an adapter of %s, which is no matrix", name)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	w, err := loraFloats(t, data)
	if err != nil {
		return nil, fmt.Errorf("convert: %s: %w", name, err)
	}
	type half struct {
		a, b  []float32
		r     int
		scale float32
	}
	var hs []half
	for _, p := range ps {
		r := int(p.a.Shape[0])
		if p.a.Shape[1] != uint64(cols) || p.b.Shape[0] != uint64(rows) {
			return nil, fmt.Errorf("convert: an adapter of %s is %v and %v, the weight %v", name, p.a.Shape, p.b.Shape, t.Shape)
		}
		ab, err := p.f.ReadTensor(p.a)
		if err != nil {
			return nil, err
		}
		bb, err := p.f.ReadTensor(p.b)
		if err != nil {
			return nil, err
		}
		a, err := loraFloats(p.a, ab)
		if err != nil {
			return nil, fmt.Errorf("convert: %s: %w", p.a.Name, err)
		}
		b, err := loraFloats(p.b, bb)
		if err != nil {
			return nil, fmt.Errorf("convert: %s: %w", p.b.Name, err)
		}
		hs = append(hs, half{a, b, r, p.scale})
	}
	var wg sync.WaitGroup
	n := runtime.GOMAXPROCS(0)
	for k := range n {
		wg.Go(func() {
			d := make([]float32, cols)
			for o := k; o < rows; o += n {
				row := w[o*cols : (o+1)*cols]
				for _, h := range hs {
					clear(d)
					for j, bv := range h.b[o*h.r : (o+1)*h.r] {
						for i, av := range h.a[j*cols : (j+1)*cols] {
							d[i] += float32(bv * av)
						}
					}
					for i, v := range d {
						row[i] += float32(h.scale * v)
					}
				}
			}
		})
	}
	wg.Wait()
	return bytesOf(t.DType, w)
}

// loraFloats is a tensor's bytes as f32.
func loraFloats(t *safetensors.Tensor, b []byte) ([]float32, error) {
	ty, err := hfTypeOf(t.DType)
	if err != nil {
		return nil, err
	}
	return floatsOf(ty, b, int(t.Elems()))
}

// bytesOf is w as a tensor's bytes of type d, a bfloat16 rounded to the
// nearest, ties to even.
func bytesOf(d safetensors.DType, w []float32) ([]byte, error) {
	switch d {
	case safetensors.F32:
		out := make([]byte, 4*len(w))
		for i, v := range w {
			binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
		}
		return out, nil
	case safetensors.BF16:
		out := make([]byte, 2*len(w))
		for i, v := range w {
			binary.LittleEndian.PutUint16(out[2*i:], uint16(math.Float32bits(bf16Round(v))>>16))
		}
		return out, nil
	}
	return nil, fmt.Errorf("an adapter merges into %s weights: %w", d, ErrNotImplemented)
}
