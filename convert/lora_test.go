package convert

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/safetensors"
	"github.com/jitllm/jitllm/format/jlm"
)

// writeAdapter lays out a PEFT LoRA adapter of rank r and alpha over the
// modules named, each a's and b's halves drawn from seed.
func writeAdapter(t *testing.T, r int, alpha float64, prefix string, mods map[string][2]uint64, seed uint32) string {
	t.Helper()
	dir := t.TempDir()
	cfg, _ := json.Marshal(map[string]any{"peft_type": "LORA", "r": r, "lora_alpha": alpha, "bias": "none"})
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	ts := map[string]*synthTensor{}
	for m, sh := range mods {
		ts[prefix+m+".lora_A.weight"] = &synthTensor{safetensors.F32, []uint64{uint64(r), sh[1]}, f32Bytes(r*int(sh[1]), seed+uint32(len(m)))}
		ts[prefix+m+".lora_B.weight"] = &synthTensor{safetensors.F32, []uint64{sh[0], uint64(r)}, f32Bytes(int(sh[0])*r, seed*3+uint32(len(m)))}
	}
	writeSafetensorsFile(t, filepath.Join(dir, "adapter_model.safetensors"), ts)
	return dir
}

func writeSafetensorsFile(t *testing.T, path string, ts map[string]*synthTensor) {
	t.Helper()
	var names []string
	for n := range ts {
		names = append(names, n)
	}
	sort.Strings(names)
	hdr := map[string]any{}
	var data []byte
	for _, n := range names {
		tt := ts[n]
		hdr[n] = map[string]any{"dtype": string(tt.dtype), "shape": tt.shape,
			"data_offsets": []uint64{uint64(len(data)), uint64(len(data) + len(tt.data))}}
		data = append(data, tt.data...)
	}
	hb, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	out := append(binary.LittleEndian.AppendUint64(nil, uint64(len(hb))), hb...)
	if err := os.WriteFile(path, append(out, data...), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestAdaptersMergeIntoTheWeights converts a model with two LoRA adapters
// -- one named under the model's own prefix, one under its inner model's,
// as LLM2Vec's encoder names its modules -- and holds every tensor to the
// same model converted from weights merged here: W + s1*B1A1 + s2*B2A2,
// each product summed over the rank in order. q is among them, so the merge
// lands before the rotary's permutation. An adapter scaled otherwise, or
// naming a weight the model does not hold, is told from it.
func TestAdaptersMergeIntoTheWeights(t *testing.T) {
	const r = 3
	q, v, down := "layers.0.self_attn.q_proj", "layers.1.self_attn.v_proj", "layers.0.mlp.down_proj"
	shapes := map[string][2]uint64{q: {sNHead * sHeadD, sNEmbd}, v: {sNKV * sHeadD, sNEmbd}, down: {sNEmbd, sNFFN}}
	own := map[string][2]uint64{"model." + q: shapes[q], "model." + down: shapes[down]}
	inner := map[string][2]uint64{q: shapes[q], v: shapes[v]}
	a1 := writeAdapter(t, r, 6, "base_model.model.", own, 11)
	a2 := writeAdapter(t, r, 1.5, "base_model.model.", inner, 29)

	base := newSynth()
	dir := base.write(t)
	conv := func(t *testing.T, dir string, opts ...Option) *jlm.Source {
		t.Helper()
		var o options
		for _, fn := range opts {
			fn(&o)
		}
		merge, err := openAdapters(o.adapters)
		if err != nil {
			t.Fatal(err)
		}
		defer merge.Close()
		f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		s, err := hfSourceWith(dirFiles(dir), []*safetensors.File{f}, "", nil, nil, merge)
		if err != nil {
			t.Fatal(err)
		}
		for i := range s.Tensors {
			if s.Tensors[i].Data, err = s.Tensors[i].Bytes(); err != nil {
				t.Fatal(err)
			}
			s.Tensors[i].Load = nil
		}
		return s
	}
	got := conv(t, dir, WithAdapters(a1, a2))

	want := newSynth()
	read := func(d, name string) []float32 {
		f, err := safetensors.Open(filepath.Join(d, "adapter_model.safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		tt, ok := f.Get(name)
		if !ok {
			t.Fatalf("no %s", name)
		}
		b, err := f.ReadTensor(tt)
		if err != nil {
			t.Fatal(err)
		}
		return f32s(b)
	}
	merge := func(scale1, scale2 float32) {
		for m, sh := range shapes {
			w := f32s(want.tensors["model."+m+".weight"].data)
			rows, cols := int(sh[0]), int(sh[1])
			for _, ad := range []struct {
				dir, prefix string
				has         bool
				s           float32
			}{{a1, "base_model.model.model.", own["model."+m] != [2]uint64{}, scale1},
				{a2, "base_model.model.", inner[m] != [2]uint64{}, scale2}} {
				if !ad.has {
					continue
				}
				a, b := read(ad.dir, ad.prefix+m+".lora_A.weight"), read(ad.dir, ad.prefix+m+".lora_B.weight")
				for o := range rows {
					for i := range cols {
						var d float32
						for j := range r {
							d += float32(b[o*r+j] * a[j*cols+i])
						}
						w[o*cols+i] += float32(ad.s * d)
					}
				}
			}
			var out []byte
			for _, x := range w {
				out = binary.LittleEndian.AppendUint32(out, math.Float32bits(x))
			}
			want.tensors["model."+m+".weight"].data = out
		}
	}
	merge(2, 0.5)
	ref := conv(t, want.write(t))
	same := func(a, b *jlm.Source) (string, bool) {
		if len(a.Tensors) != len(b.Tensors) {
			return "the tensor count", false
		}
		for i := range a.Tensors {
			if !bytes.Equal(a.Tensors[i].Data, b.Tensors[i].Data) {
				return a.Tensors[i].Name, false
			}
		}
		return "", true
	}
	if n, ok := same(got, ref); !ok {
		t.Fatalf("the merged conversion's %s is not the weights merged by hand", n)
	}
	moved := 0
	plain := conv(t, dir)
	for i := range got.Tensors {
		if !bytes.Equal(got.Tensors[i].Data, plain.Tensors[i].Data) {
			moved++
		}
	}
	if moved != len(shapes) {
		t.Fatalf("the adapters moved %d tensors, not %d", moved, len(shapes))
	}

	want = newSynth()
	merge(2, 1)
	if n, ok := same(got, conv(t, want.write(t))); ok || n == "" {
		t.Fatal("the second adapter at another scale still agrees")
	}
	stray := writeAdapter(t, r, 2, "base_model.model.", map[string][2]uint64{"layers.0.self_attn.x_proj": {4, 8}}, 5)
	m, err := openAdapters([]string{stray})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := hfSourceWith(dirFiles(dir), []*safetensors.File{f}, "", nil, nil, m); err == nil || !strings.Contains(err.Error(), "x_proj") {
		t.Fatalf("an adapter of a weight the model lacks: %v", err)
	}
}
