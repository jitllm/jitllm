package jlm

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/quant"
)

// TestEveryWeightTypeIsStoredPacked holds every blocked type the converter
// takes from a GGUF to a packed container type, the packed types to the list
// the kernel gates sweep (quant.PackedTypes), and a verbatim blocked type to
// row tables. A weight left in its source blocks is decoded an element at a
// time: an IQ4_NL matmul stored verbatim ran 24 times slower than IQ4_XS on
// the same model.
func TestEveryWeightTypeIsStoredPacked(t *testing.T) {
	checked := 0
	for q := quant.Type(0); q < 64; q++ {
		jt, ok := TypeOf(q)
		if !ok || !quant.Dequantable(q) || Verbatim(jt) {
			continue
		}
		checked++
		if !Packed(jt) {
			t.Errorf("%v is stored as %v, which no packer takes", q, jt)
		}
		if !slices.Contains(quant.PackedTypes(), q) {
			t.Errorf("%v is packed and missing from quant.PackedTypes, so no kernel gate sweeps it", q)
		}
		if src, ok := SourceType(jt); !ok || src != q {
			t.Errorf("%v stores as %v, which reads back as %v", q, jt, src)
		}
	}
	for _, q := range quant.PackedTypes() {
		if jt, ok := TypeOf(q); !ok || !Packed(jt) {
			t.Errorf("quant.PackedTypes lists %v, which is stored as %v, not packed", q, jt)
		}
	}
	if checked == 0 {
		t.Fatal("no weight type was checked")
	}
	if src, ok := SourceType(TypeIQ4NL); !ok || src != quant.IQ4_NL || Packed(TypeIQ4NL) {
		t.Errorf("a verbatim IQ4_NL row table reads back as %v, packed %v", src, Packed(TypeIQ4NL))
	}
}
