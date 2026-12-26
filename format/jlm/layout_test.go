package jlm

import (
	"testing"

	"github.com/jitllm/jitllm/format/layout"
)

// TestLayoutMatchesThePacker holds Layout -- the on-disk specification a reader
// is promised needs no second document -- to the packer that writes the bytes,
// field by field, for every type code the format defines.
//
// Nothing else reads Layout, so a field that drifts from the packer would
// fail nothing without this.
func TestLayoutMatchesThePacker(t *testing.T) {
	packed := 0
	for c := TypeNone + 1; c.Valid(); c++ {
		src, ok := SourceType(c)
		if !ok {
			t.Errorf("%s: a valid code with no source type", c)
			continue
		}
		if back, ok := TypeOf(src); !ok || back != c {
			t.Errorf("%s: SourceType %s maps back to %s", c, src, back)
		}
		l, hasLayout := Layout(c)
		q, isPacked := packerOf(c)
		if hasLayout != isPacked {
			t.Errorf("%s: Layout says packed=%v and the writer says %v", c, hasLayout, isPacked)
			continue
		}
		if !isPacked {
			continue
		}
		packed++
		sub, bits, biasK, biasArray := layout.Layout(q)
		perSuper, scOff := layout.ScaleLayout(q)
		want := TypeLayout{
			Sub: sub, Planes: [2]int{bits, layout.HiPlane(q)}, SuperSub: perSuper,
			ScaleOff: scOff, HasMin: biasArray, Signed: layout.SignedPayload(q),
			Codes: layout.Codes(q), D32: layout.D32(q), E8M0: layout.E8M0(q),
		}
		if !biasArray {
			want.Bias = biasK
		}
		if _, b := layout.ScaleFields(q); b != 8 {
			want.ScaleBits = b
		}
		if words, _, ok := layout.GridBlock(q); ok {
			// The rule's fields are held by TestDecodeMatchesThePacker.
			if l.Grid == nil || l.Grid.Words != words {
				t.Errorf("%s: a grid of %d words in the packer, %+v on disk", c, words, l.Grid)
			}
			want.Grid = l.Grid
		} else if l.Grid != nil {
			t.Errorf("%s: a grid on disk and none in the packer", c)
		}
		if (l.Codes == nil) != (want.Codes == nil) || (l.Codes != nil && *l.Codes != *want.Codes) {
			t.Errorf("%s: code table %v on disk, %v in the packer", c, l.Codes, want.Codes)
		}
		l.Codes, want.Codes = nil, nil
		if l != want {
			t.Errorf("%s: Layout %+v, the packer %+v", c, l, want)
		}
	}
	if packed == 0 {
		t.Fatal("no packed type was compared -- this gate proved nothing")
	}
	t.Logf("%d packed type codes match the packer", packed)
}
