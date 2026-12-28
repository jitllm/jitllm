package convert

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/internal/oracle"
)

// refFloatBlock is the format's reference decode of a GGUF NVFP4 or
// F8_E4M3 weight times its scale, as its reference states it: an NVFP4
// block of 64 is four unsigned E4M3 scales (the sign bit unread, 0x7F a
// zero, the value halved) over 16 codes each, element j in byte j's low
// nibble and element j+8 in its high, each code the doubled E2M1 value; an
// F8_E4M3 element is its byte. g is row r's scale.
func refFloatBlock(t quant.Type, data []byte, k, rows int, g []float32) []float32 {
	kv := [16]float32{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
	out := make([]float32, k*rows)
	for i := range out {
		r := i / k
		if t == gguf.F8E4M3 {
			out[i] = oracle.E4M3(data[i]) * g[r]
			continue
		}
		blk := data[(i/64)*36:]
		sub, j := i%64/16, i%16
		b := blk[sub] & 0x7F
		s := float32(0)
		if b != 0x7F {
			s = oracle.E4M3(b) * 0.5
		}
		q := blk[4+sub*8+j%8]
		if j >= 8 {
			q >>= 4
		}
		out[i] = kv[q&15] * s * g[r]
	}
	return out
}

// TestGGUFFloatBlocksDecodeAsTheReference holds the converter's rows of a
// GGUF NVFP4 and F8_E4M3 weight, decoded, to the format's reference decode
// times the weight's scale, in every shape the format states a scale in:
// none, one, one a row, one a matrix of a bank and one a row of each
// matrix. Then the violations: the scale dropped moves the weights, and a
// scale of a shape the format does not state is refused.
func TestGGUFFloatBlocksDecodeAsTheReference(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	const k, rows = 128, 3
	for _, typ := range []quant.Type{gguf.NVFP4, gguf.F8E4M3} {
		for _, experts := range []int{1, 2} {
			n := k * rows * experts
			data := make([]byte, n)
			if typ == gguf.NVFP4 {
				data = make([]byte, n/64*36)
			}
			for i := range data {
				data[i] = byte(rng.Uint32())
				if typ == gguf.F8E4M3 && data[i]&0x7F == 0x7F {
					data[i] ^= 1
				}
			}
			dims := []uint64{k, rows}
			if experts > 1 {
				dims = append(dims, uint64(experts))
			}
			shapes := [][]uint64{nil, {1}, {rows}}
			if experts > 1 {
				shapes = [][]uint64{nil, {1}, {uint64(experts)}, {rows, uint64(experts)}}
			}
			for _, sd := range shapes {
				ns := 0
				if sd != nil {
					ns = 1
					for _, d := range sd {
						ns *= int(d)
					}
				}
				vals := make([]float32, ns)
				for i := range vals {
					vals[i] = []float32{0.37109375, 2.0796757, 1.0 / 448, 0.0625, 3}[i%5]
				}
				g := make([]float32, rows*experts)
				for i := range g {
					switch {
					case ns == 0:
						g[i] = 1
					case ns == 1:
						g[i] = vals[0]
					case experts > 1 && len(sd) == 1:
						g[i] = vals[i/rows]
					default:
						g[i] = vals[i]
					}
				}
				f, w, s := floatFile(typ, dims, data, sd, vals)
				blocks, qt, err := floatBlockRows(f, w, f.Bytes(w), s)
				if err != nil {
					t.Fatalf("%v %v scale %v: %v", typ, dims, sd, err)
				}
				got := make([]float32, n)
				if err := quant.Dequant32(qt, blocks, got); err != nil {
					t.Fatal(err)
				}
				want := refFloatBlock(typ, data, k, rows*experts, g)
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("%v %v scale %v: element %d of row %d is %v, the reference %v", typ, dims, sd, i%k, i/k, got[i], want[i])
					}
				}
				if ns == 0 {
					continue
				}
				unit, _, err := floatBlockRows(f, w, f.Bytes(w), nil)
				if err != nil {
					t.Fatal(err)
				}
				if err := quant.Dequant32(qt, unit, got); err != nil {
					t.Fatal(err)
				}
				moved := 0
				for i := range want {
					if got[i] != want[i] {
						moved++
					}
				}
				if moved < n/2 {
					t.Fatalf("%v %v scale %v: %d of %d weights move with the scale dropped", typ, dims, sd, moved, n)
				}
			}
			// A scale one longer than a row's count states no shape.
			f, w, s := floatFile(typ, dims, data, []uint64{rows + 1}, make([]float32, rows+1))
			if _, _, err := floatBlockRows(f, w, f.Bytes(w), s); err == nil || !strings.Contains(err.Error(), "a weight's scale is one") {
				t.Fatalf("%v %v: a scale of %d values gave %v, not its refusal", typ, dims, rows+1, err)
			}
		}
	}
}

// TestGGUFFloatSidecarsEnterWithTheirWeight: a float block weight's .scale
// and .input_scale are its own, and another weight's .scale is not taken.
func TestGGUFFloatSidecarsEnterWithTheirWeight(t *testing.T) {
	f, _, _ := floatFile(gguf.F8E4M3, []uint64{32, 2}, make([]byte, 64), []uint64{1}, []float32{0.5})
	f.Tensors = append(f.Tensors,
		meta.Tensor{Name: "blk.0.attn_q.input_scale", Type: quant.F32, Dims: []uint64{1}},
		meta.Tensor{Name: "blk.0.ffn_up.scale", Type: quant.F32, Dims: []uint64{1}},
		meta.Tensor{Name: "blk.0.ffn_up.weight", Type: quant.Q8_0, Dims: []uint64{32, 2}})
	f.Reindex()
	scale, side := floatSidecars(f)
	if s := scale["blk.0.attn_q.weight"]; s == nil || s.Name != "blk.0.attn_q.scale" {
		t.Fatalf("the F8 weight's scale is %v", s)
	}
	if !side["blk.0.attn_q.scale"] || !side["blk.0.attn_q.input_scale"] || side["blk.0.ffn_up.scale"] || len(side) != 2 {
		t.Fatalf("sidecars %v, want the F8 weight's two alone", side)
	}
}

// floatFile is a GGUF of one weight blk.0.attn_q of type typ and its .scale
// of shape sd (none where sd is nil), holding vals.
func floatFile(typ quant.Type, dims []uint64, data []byte, sd []uint64, vals []float32) (*meta.File, *meta.Tensor, *meta.Tensor) {
	ts := []meta.Tensor{{Name: "blk.0.attn_q.weight", Type: typ, Dims: dims, NBytes: uint64(len(data))}}
	buf := append([]byte(nil), data...)
	if sd != nil {
		off := uint64(len(buf))
		for _, v := range vals {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
		}
		ts = append(ts, meta.Tensor{Name: "blk.0.attn_q.scale", Type: quant.F32, Dims: sd, Off: off, NBytes: uint64(4 * len(vals))})
	}
	f := meta.New("synth-fp8.gguf", nil, ts)
	f.Data = buf
	w := &f.Tensors[0]
	var s *meta.Tensor
	if sd != nil {
		s = &f.Tensors[1]
	}
	return f, w, s
}

// TestGGUFNVFP4WithoutAScaleIsAUnitGlobal: an NVFP4 weight a writer gave no
// .scale (files from before the reference's converter wrote one) reads as
// its blocks alone, a global of 1, as the reference read such files before
// it refused them. Against the publisher's BF16, Qwen3.5-0.8B-Base's file
// read so sits beside the same model's scaled NVFP4 (mean NMSE 5.0e-2 and
// 3.0e-2, top-1 74 of 83 for both). A global of 2 is the violation: it must
// move the weights.
func TestGGUFNVFP4WithoutAScaleIsAUnitGlobal(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	const k, rows = 128, 4
	data := make([]byte, k*rows/64*36)
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	f, w, _ := floatFile(gguf.NVFP4, []uint64{k, rows}, data, nil, nil)
	blocks, qt, err := floatBlockRows(f, w, f.Bytes(w), nil)
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, k*rows)
	if err := quant.Dequant32(qt, blocks, got); err != nil {
		t.Fatal(err)
	}
	unit := make([]float32, rows)
	two := make([]float32, rows)
	for i := range unit {
		unit[i], two[i] = 1, 2
	}
	want := refFloatBlock(gguf.NVFP4, data, k, rows, unit)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d of row %d is %v, the blocks alone %v", i%k, i/k, got[i], want[i])
		}
	}
	moved := 0
	for i, v := range refFloatBlock(gguf.NVFP4, data, k, rows, two) {
		if v != got[i] {
			moved++
		}
	}
	if moved < len(got)/2 {
		t.Fatalf("a global of 2 moves %d of %d weights: the comparison cannot see a stray factor", moved, len(got))
	}
}
