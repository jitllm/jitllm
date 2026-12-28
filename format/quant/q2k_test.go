package quant

import (
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestQ2KMatchesGGUFPy holds the Q2_K decoder to an implementation that is
// not this one: the gguf package's Q2_K.dequantize_blocks, written out by
// scripts/q2kgold.py over every code in every slot and every four-bit scale
// and minimum in every sub-block, at a sweep of d and dmin that reaches
// subnormal halves, the largest finite one and negatives, and real blocks of
// a model the reference quantizer wrote.
//
// Bits, not values: d times a four-bit scale times a two-bit code needs 17
// bits and dmin times a four-bit minimum 15, both exact in f32, so the one
// rounding is the subtraction and anything but equality is a bug -- the
// nibbles swapped, the shift misread, the sub-blocks misordered.
func TestQ2KMatchesGGUFPy(t *testing.T) {
	raw, err := os.ReadFile(testmodels.Ref(t, "format/quant/testdata/q2_k.json"))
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
	if len(src)%84 != 0 || len(g.Bits) != len(src)/84*256 || len(g.Bits) == 0 {
		t.Fatalf("golden is %d bytes and %d values", len(src), len(g.Bits))
	}
	got32 := make([]float32, len(g.Bits))
	if err := Dequant32(Q2_K, src, got32); err != nil {
		t.Fatal(err)
	}
	got64 := make([]float64, len(g.Bits))
	if err := Dequant(Q2_K, src, got64); err != nil {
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
	if !Dequantable(Q2_K) {
		t.Fatal("Q2_K decodes and Dequantable says otherwise")
	}
	t.Logf("%d blocks bit-identical to the golden (%s)", len(src)/84, g.Source)
}
