package convert

import (
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/quant"
)

// TestMXFP4ScalesPairsRead holds the codes-and-scale pair reader to
// transformers' own MXFP4 decoding (integrations/mxfp4.py's
// _convert_moe_packed_tensors: FP4_VALUES indexed by the low nibble for
// element 2i and the high one for 2i+1, times ldexp(1, s-127)), transcribed
// here apart from the reader, over ragged shapes of every rank it takes: the
// container's blocks it writes decode (quant.Dequant32's MXFP4) to that value
// everywhere, and a reading with the nibbles swapped or the scale's bias off
// by one is seen.
func TestMXFP4ScalesPairsRead(t *testing.T) {
	e2m1 := [8]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6}
	r := rand.New(rand.NewSource(5))
	readings := []struct {
		name string
		swap bool
		bias int
	}{{"transformers' reading", false, 127}, {"nibbles swapped", true, 127}, {"scale bias 128", false, 128}}
	for _, shape := range [][]uint64{{1, 16}, {3, 16}, {2, 5, 32}, {3, 1, 48}, {2, 2, 3, 16}} {
		rows, cols := mxfp4Rows(shape)
		codes := make([]byte, rows*cols/2)
		scales := make([]byte, rows*cols/32)
		r.Read(codes)
		for i := range scales {
			scales[i] = byte(100 + r.Intn(50))
		}
		sshape := append(slices.Clone(shape[:len(shape)-1]), uint64(cols/32))
		f := stBlob(t, []stTensor{{"w", "U8", shape, codes}, {"w_scale", "U8", sshape, scales},
			{"n.scale", "F32", []uint64{1}, fp8F32s(1)}})
		all := map[string]hfLoc{}
		for i := range f.Tensors {
			all[f.Tensors[i].Name] = hfLoc{f: f, t: &f.Tensors[i]}
		}
		if err := mergeMXFP4Scales(all, false); err != nil || len(all) != 3 || all["w"].mx() {
			t.Fatalf("%v: with no MXFP4 config the pair was merged (%v)", shape, err)
		}
		if err := mergeMXFP4Scales(all, true); err != nil {
			t.Fatalf("%v: %v", shape, err)
		}
		loc, ok := all["w"]
		if _, kept := all["n.scale"]; !ok || !loc.mx() || !kept || len(all) != 2 {
			t.Fatalf("%v: the merge left %d tensors, w an MXFP4 weight %v", shape, len(all), loc.mx())
		}
		if want := append(slices.Clone(shape[:len(shape)-1]), uint64(cols)); !slices.Equal(mxfp4Shape(shape), want) {
			t.Fatalf("%v holds %v values, not %v", shape, mxfp4Shape(shape), want)
		}
		blocks, err := loc.readMXFP4()
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float32, rows*cols)
		if err := quant.Dequant32(quant.MXFP4, blocks, got); err != nil {
			t.Fatal(err)
		}
		for _, rd := range readings {
			diff := 0
			for i := range got {
				row, col := i/cols, i%cols
				b := codes[(row*cols+col)/2]
				code := b & 0xF
				if (col%2 == 1) != rd.swap {
					code = b >> 4
				}
				want := e2m1[code&7] * math.Ldexp(1, int(scales[row*cols/32+col/32])-rd.bias)
				if code&8 != 0 {
					want = -want
				}
				if float64(got[i]) != want {
					diff++
				}
			}
			switch {
			case rd.bias == 127 && !rd.swap && diff != 0:
				t.Errorf("%v: %d of %d values depart from %s", shape, diff, len(got), rd.name)
			case (rd.bias != 127 || rd.swap) && diff == 0:
				t.Errorf("%v: the gate cannot see %s", shape, rd.name)
			}
		}
	}
}

// TestMXFP4ScalesPairsRefusals: under an MXFP4 config a scale that does not
// cover its codes, or a pair that is not two uint8 tensors, is refused, and
// a config key past transformers' few is refused by name.
func TestMXFP4ScalesPairsRefusals(t *testing.T) {
	for _, c := range []struct {
		name   string
		ts     []stTensor
		reason string
	}{
		{"a scale a group short", []stTensor{{"w", "U8", []uint64{2, 3, 32}, make([]byte, 192)},
			{"w_scale", "U8", []uint64{2, 3, 1}, make([]byte, 6)}}, "wants [2 3 2]"},
		{"a scale of another rank", []stTensor{{"w", "U8", []uint64{2, 3, 16}, make([]byte, 96)},
			{"w_scale", "U8", []uint64{6, 1}, make([]byte, 6)}}, "one rank"},
		{"bf16 beside its scale", []stTensor{{"w", "BF16", []uint64{2, 16}, make([]byte, 64)},
			{"w_scale", "U8", []uint64{2, 1}, make([]byte, 2)}}, "one rank"},
		{"a row of 48 values", []stTensor{{"w", "U8", []uint64{2, 24}, make([]byte, 48)},
			{"w_scale", "U8", []uint64{2, 1}, make([]byte, 2)}}, "rows of 48"},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := stBlob(t, c.ts)
			all := map[string]hfLoc{}
			for i := range f.Tensors {
				all[f.Tensors[i].Name] = hfLoc{f: f, t: &f.Tensors[i]}
			}
			if err := mergeMXFP4Scales(all, true); err == nil || !strings.Contains(err.Error(), c.reason) {
				t.Fatalf("got %v, want a refusal naming %q", err, c.reason)
			}
		})
	}
	cfg := func(q string) *hfConfig {
		c := &hfConfig{path: "config.json"}
		if err := jsonUnmarshalKeys([]byte(`{"quantization_config":`+q+`}`), c); err != nil {
			t.Fatal(err)
		}
		return c
	}
	if mx, err := mxfp4PairsOf(cfg(`{"quant_method":"mxfp4"}`)); err != nil || !mx {
		t.Fatalf("the published config: %v, %v", mx, err)
	}
	if mx, err := mxfp4PairsOf(cfg(`{"quant_method":"mxfp4","dequantize":false,"modules_to_not_convert":["lm_head"]}`)); err != nil || !mx {
		t.Fatalf("transformers' own keys: %v, %v", mx, err)
	}
	if mx, err := mxfp4PairsOf(cfg(`{"quant_method":"fp8"}`)); err != nil || mx {
		t.Fatalf("another method read as MXFP4: %v, %v", mx, err)
	}
	if _, err := mxfp4PairsOf(cfg(`{"quant_method":"mxfp4","group_size":16}`)); err == nil ||
		!strings.Contains(err.Error(), "group_size") {
		t.Fatalf("an unread key: %v", err)
	}
}
