package quant

import (
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"
)

// TestGridTypesMatchGGUFPy holds each grid type's decoder to an
// implementation that is not this one: the gguf package's
// dequantize_blocks, written out by scripts/iqgold.py over every grid entry,
// sign field, scale and delta sign of the type, at a sweep of d that reaches
// subnormal halves, the largest finite one and negatives, and real blocks
// of a model the reference quantizer wrote. The reference decoder's own C
// agreed with each golden bit for bit on the same blocks when it was
// written.
//
// Bits, not values: every product is exact in f32, so anything but
// equality is a bug -- an index's high bits misjoined, a sign or its
// parity misread, the grid misordered, a scale's form wrong.
func TestGridTypesMatchGGUFPy(t *testing.T) {
	for _, typ := range []Type{IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M} {
		t.Run(typ.String(), func(t *testing.T) {
			raw, err := os.ReadFile("testdata/" + strings.ToLower(typ.String()) + ".json")
			if err != nil {
				t.Fatal(err)
			}
			var g struct {
				Source string
				Blocks string
				Bits   []uint32
			}
			if err := json.Unmarshal(raw, &g); err != nil {
				t.Fatal(err)
			}
			src, err := hex.DecodeString(g.Blocks)
			if err != nil {
				t.Fatal(err)
			}
			bb := int(typ.BlockBytes())
			if len(src)%bb != 0 || len(g.Bits) != len(src)/bb*256 || len(g.Bits) == 0 {
				t.Fatalf("golden is %d bytes and %d values", len(src), len(g.Bits))
			}
			got32 := make([]float32, len(g.Bits))
			if err := Dequant32(typ, src, got32); err != nil {
				t.Fatal(err)
			}
			got64 := make([]float64, len(g.Bits))
			if err := Dequant(typ, src, got64); err != nil {
				t.Fatal(err)
			}
			nonzero, negative := 0, 0
			for i, want := range g.Bits {
				w := math.Float32frombits(want)
				if math.Float32bits(got32[i]) != want {
					t.Fatalf("element %d (block %d): got %#08x (%g), golden %#08x (%g)",
						i, i/256, math.Float32bits(got32[i]), got32[i], want, w)
				}
				if !math.IsInf(float64(w), 0) && float32(got64[i]) != w {
					t.Fatalf("element %d: f64 %v rounds to %v, want %v", i, got64[i], float32(got64[i]), w)
				}
				if want&0x7fffffff != 0 {
					nonzero++
				}
				if w < 0 {
					negative++
				}
			}
			if nonzero < len(g.Bits)/2 || negative < len(g.Bits)/8 {
				t.Fatalf("%d nonzero and %d negative of %d golden values -- the golden is degenerate",
					nonzero, negative, len(g.Bits))
			}
			if !Dequantable(typ) {
				t.Fatalf("%s decodes and Dequantable says otherwise", typ)
			}
			t.Logf("%d blocks bit-identical to the golden (%s)", len(src)/bb, g.Source)
		})
	}
}
