package layout_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/internal/testmodels"

	"github.com/jitllm/jitllm/convert/gguf"
)

// TestPackAgainstRealWeights reconstructs every packed weight and compares it
// against quant.Dequant, on real model tensors, for every format that has a GPU
// kernel. Synthetic blocks once passed while a model decoded wrong (the bug was
// in subnormal scales); real weights exercise the scale tables, bit layouts and
// exponent ranges models contain, and quant.Dequant is verified bit-exact
// against the reference dequantizer's goldens (TestDequantGoldens).
func TestPackAgainstRealWeights(t *testing.T) {
	models := testmodels.Glob("*.gguf")
	if len(models) == 0 {
		testmodels.Missing(t, "%s", "MODEL MISSING: no *.gguf in "+testmodels.Dir()+" (set JITLLM_MODELS to the model directory) -- this gate proved nothing")
	}
	want := map[quant.Type]layout.Quant{}
	for _, f := range packedRefFormats() {
		want[f.g] = f.k
	}
	seen := map[quant.Type]int{}
	for _, path := range models {
		f, err := gguf.Open(path)
		if err != nil {
			continue
		}
		for i := range f.Tensors {
			ti := &f.Tensors[i]
			q, ok := want[ti.Type]
			// An expert bank is 3-D, and it is the only place gpt-oss keeps
			// MXFP4: read it as its experts' rows stacked, which is how the
			// bytes lie.
			if !ok || len(ti.Dims) < 2 || len(ti.Dims) > 3 || seen[ti.Type] >= 2 {
				continue
			}
			k, all := int(ti.Dims[0]), int(ti.Dims[1])
			if len(ti.Dims) == 3 {
				all *= int(ti.Dims[2])
			}
			if k%q.Elems() != 0 {
				continue
			}
			nrows := 24 // enough rows to catch a stride error
			if nrows > all {
				nrows = all
			}
			w := f.Bytes(ti)
			checkPack(t, q, ti.Type, ti.Name, w, nrows, all, k)
			seen[ti.Type]++
		}
		f.Close()
	}
	for gt, q := range want {
		if seen[gt] == 0 {
			t.Logf("no %s tensor available to check", q)
		} else {
			t.Logf("%-5s checked in %d tensor(s)", q, seen[gt])
		}
	}
}

func checkPack(t *testing.T, q layout.Quant, g quant.Type, name string, w []byte, nrows, allRows, k int) {
	t.Helper()
	qs, dw, scw, err := layout.PackWeights(q, w, nrows, k)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	if words, dAt, ok := layout.GridBlock(q); ok {
		checkGridPack(t, q, g, name, w, qs, dw, nrows, k, words, dAt)
		return
	}
	sub, bits, biasK, biasArr := layout.Layout(q)
	perSuper, scOff := layout.ScaleLayout(q)
	hiW := layout.HiPlane(q)
	nsub := k / sub
	// pw primary words then hw secondary ones. Restated here rather than asked
	// for, as the scale layout below is: this gate is an independent reader,
	// so it has to be edited in step with the packer.
	pw, hw := sub*bits/32, sub*hiW/32
	words := pw + hw
	ref := make([]float64, k)
	rowBytes := len(w) / allRows
	for r := 0; r < nrows; r++ {
		if err := quant.Dequant(g, w[r*rowBytes:(r+1)*rowBytes], ref); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for si := 0; si < nsub; si++ {
			// Rebuild scale and bias exactly as the kernel does.
			// One d word per super-block per row: d low, dmin high (zero where
			// the format has no minimum).
			sup := si / perSuper
			// The index is restated, not called: kernels.DIndex on both sides
			// would agree with itself whatever it computed.
			var dword uint32
			var d, dmin float64
			switch {
			case g == quant.MXFP4:
				// Four rows to a word and no f16: MXFP4's super-scale is an E8M0
				// byte, biased so the byte shifted left 23 is the f32. The plane
				// is a quarter the length, so a narrow index would read past it.
				dword = dw[sup*((nrows+3)/4)+r/4]
				d = float64(math.Float32frombits(uint32(uint8(dword>>(8*uint(r%4)))) << 23))
			case perSuper == 1 && !biasArr:
				// Two rows to a word on the narrow formats, low half first; the
				// plane is half the length, so the wide index would go out of range.
				dword = dw[sup*((nrows+1)/2)+r/2]
				if r&1 == 1 {
					dword >>= 16
				}
				d = float64(layout.F16(uint16(dword)))
			default:
				// A minimum beside the scale (Q5_1's, a k-quant's) takes the
				// whole word: d low, dmin high.
				dword = dw[sup*nrows+r]
				d = float64(layout.F16(uint16(dword)))
				dmin = float64(layout.F16(uint16(dword >> 16)))
			}
			sc, bias := d, 0.0
			if perSuper == 8 && biasArr {
				// Container v27's 96-bit stream, restated bit by bit: field
				// f = 2*sub (+1 for the minimum) is stream bits [6f, 6f+6),
				// the three words low first.
				field := func(f int) int {
					v := 0
					for i := 0; i < 6; i++ {
						pos := 6*f + i
						w := scw[(sup*3+pos/32)*nrows+r]
						v |= int(w>>uint(pos%32)&1) << uint(i)
					}
					return v
				}
				sc = d * float64(field(2*(si%8))+scOff)
				bias = dmin * float64(field(2*(si%8)+1))
			} else if g == quant.Q2_K {
				// Q2_K's scale bytes as the file stores them, four a word:
				// the scale the low nibble, the minimum the high.
				by := scw[(si/4)*nrows+r] >> uint(8*(si%4))
				sc = d * float64(by&0xF)
				bias = dmin * float64(by>>4&0xF)
			} else if perSuper > 1 {
				per, stride := 4, 8
				if biasArr {
					per, stride = 2, 16
				}
				w := scw[(si/per)*nrows+r]
				base := uint(si%per) * uint(stride)
				sci := int((w >> base) & 0xFF)
				sc = d * float64(sci+scOff)
				if biasArr {
					mi := int((w >> (base + 8)) & 0xFF)
					bias = dmin * float64(mi)
				}
			} else if biasArr {
				// Q5_1: the block's minimum, stored negated as dmin, at m one.
				bias = dmin
			}
			if !biasArr {
				bias = float64(biasK) * sc
			}
			for l := 0; l < sub; l++ {
				var qv int32
				byteIdx, hiNib, field := l, false, uint(0)
				switch bits {
				case 2:
					// Four 2-bit fields a byte, a quarter sub-block apart.
					byteIdx, field = l%(sub/4), uint(2*(l/(sub/4)))
				case 4:
					if l >= sub/2 {
						byteIdx, hiNib = l-sub/2, true
					}
				}
				word := qs[(si*words+byteIdx/4)*nrows+r]
				bv := byte(word >> uint(8*(byteIdx%4)))
				switch bits {
				case 2:
					qv = int32(bv >> field & 3)
				case 4:
					if hiNib {
						qv = int32(bv >> 4)
					} else {
						qv = int32(bv & 0xF)
					}
					if g == quant.MXFP4 {
						// An e2m1 code: bit 3 the sign, the low three
						// bits {0, .5, 1, 1.5, 2, 3, 4, 6}, doubled to
						// integers, biased by 12. Restated, not read from
						// kernels.Codes, for the reason the index is.
						mag := [8]int32{0, 1, 2, 3, 4, 6, 8, 12}[qv&7]
						if qv&8 != 0 {
							mag = -mag
						}
						qv = mag + 12
					}
					if g == quant.IQ4_XS {
						// The non-linear table, restated from the GGUF
						// type's definition.
						qv = [16]int32{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}[qv]
					}
				default:
					qv = int32(int8(bv))
				}
				if hw > 0 {
					// Byte l%4 of hi word l/4/lanes, bit hiW*((l/4)%lanes).
					lanes := 8 / hiW
					g := l / 4
					hword := qs[(si*words+pw+g/lanes)*nrows+r]
					code := (hword >> (8*uint(l%4) + uint(hiW*(g%lanes)))) & (1<<uint(hiW) - 1)
					qv |= int32(code) << uint(bits)
				}
				got := sc*float64(qv) - bias
				exp := ref[si*sub+l]
				if math.Abs(got-exp) > 1e-5*math.Abs(exp)+1e-12 {
					t.Fatalf("%s %s row %d sub %d elem %d: packed %g, gguf %g",
						q, name, r, si, l, got, exp)
				}
			}
		}
	}
}

// checkGridPack holds a grid format's planes to the source's bytes: each
// super-block's words but its d, and the d in its slot of the d plane
// (IQ1_M's the top nibbles of its scale words, the first lowest).
func checkGridPack(t *testing.T, q layout.Quant, g quant.Type, name string, w []byte, qs, dw []uint32, nrows, k, words, dAt int) {
	t.Helper()
	bb, nsuper := int(g.BlockBytes()), k/q.Elems()
	for r := 0; r < nrows; r++ {
		for sb := 0; sb < nsuper; sb++ {
			blk := w[(r*nsuper+sb)*bb:][:bb]
			body, h := blk, uint16(0)
			if dAt >= 0 {
				body, h = blk[dAt+2:], binary.LittleEndian.Uint16(blk[dAt:])
			} else {
				for i := range 4 {
					h |= binary.LittleEndian.Uint16(blk[bb-8+2*i:]) >> 12 << (4 * i)
				}
			}
			for j := 0; j < words; j++ {
				if got, want := qs[(sb*words+j)*nrows+r], binary.LittleEndian.Uint32(body[4*j:]); got != want {
					t.Fatalf("%s row %d super-block %d word %d: %#08x, the source %#08x", name, r, sb, j, got, want)
				}
			}
			di, slot := layout.DIndex(q, sb, nrows, r)
			if got := uint16(dw[di] >> (16 * uint(slot))); got != h {
				t.Fatalf("%s row %d super-block %d: d %#04x, the source %#04x", name, r, sb, got, h)
			}
		}
	}
}
