package jlm

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/quant"
)

// TestEveryWeightTypeIsStoredPacked holds every blocked type code the
// format defines to a packer, and its source type to the list the kernel
// gates sweep (quant.PackedTypes); a float is read as it is, and a row
// table keeps its blocks (RowTableType). A weight left in its source
// blocks is decoded an element at a time in scalar code: an IQ4_NL matmul
// stored verbatim ran 24 times slower than IQ4_XS on the same model.
func TestEveryWeightTypeIsStoredPacked(t *testing.T) {
	checked := 0
	for c := TypeNone + 1; c <= typeMax; c++ {
		if !c.Valid() {
			continue
		}
		src, ok := SourceType(c)
		if !ok || Verbatim(c) || Retired(c) {
			continue
		}
		if w, ok := TypeOf(src); ok && w != c && RowTableType(w) == c {
			continue
		}
		checked++
		if !Packed(c) {
			t.Errorf("%v (%v) is stored in its source blocks, which no packer takes", c, src)
			continue
		}
		if !slices.Contains(quant.PackedTypes(), src) {
			t.Errorf("%v is packed and missing from quant.PackedTypes, so no kernel gate sweeps it", src)
		}
	}
	for _, q := range quant.PackedTypes() {
		if c, ok := TypeOf(q); !ok || !Packed(c) {
			t.Errorf("quant.PackedTypes lists %v, which is stored as %v, not packed", q, c)
		}
	}
	if checked == 0 {
		t.Fatal("no weight type was checked")
	}
	if !VerbatimRows(RowTableType(TypeIQ4)) {
		t.Errorf("an IQ4_NL row table is stored as %v, which DecodeVerbatim does not read", RowTableType(TypeIQ4))
	}
}
