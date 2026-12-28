package quant

import (
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestIQ4XSMatchesGGUFPy holds the IQ4_XS decoder to an implementation that
// is not this one: the gguf package's IQ4_XS.dequantize_blocks, written out by
// scripts/iq4xsgold.py over every code in every slot and every six-bit scale
// in every sub-block, at a sweep of d that reaches subnormal halves, the
// largest finite one and negatives, and real blocks of a model the reference
// quantizer wrote. The reference decoder's own C agreed with the golden bit
// for bit on the same blocks when it was written.
//
// Bits, not values: d times the scale times an int8 needs 24 bits, exact in
// f32, so anything but equality is a bug -- the scale's two halves misjoined,
// the table misread, the nibbles interleaved, the sign dropped.
func TestIQ4XSMatchesGGUFPy(t *testing.T) {
	raw, err := os.ReadFile(testmodels.Ref(t, "format/quant/testdata/iq4_xs.json"))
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
	if len(src)%136 != 0 || len(g.Bits) != len(src)/136*256 || len(g.Bits) == 0 {
		t.Fatalf("golden is %d bytes and %d values", len(src), len(g.Bits))
	}
	got32 := make([]float32, len(g.Bits))
	if err := Dequant32(IQ4_XS, src, got32); err != nil {
		t.Fatal(err)
	}
	got64 := make([]float64, len(g.Bits))
	if err := Dequant(IQ4_XS, src, got64); err != nil {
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
	if !Dequantable(IQ4_XS) {
		t.Fatal("IQ4_XS decodes and Dequantable says otherwise")
	}
	t.Logf("%d blocks bit-identical to the golden (%s)", len(src)/136, g.Source)
}
