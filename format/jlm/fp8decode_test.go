package jlm

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/internal/oracle"
)

// fp8Scale is a random E4M3 byte that is not the fn variant's NaN.
func fp8Scale(rng *rand.Rand) byte {
	b := byte(rng.Uint32())
	if b&0x7F == 0x7F {
		b ^= 1
	}
	return b
}

// TestDecodeNV4AndMX8MatchTheOracle holds DecodeElement, evaluated in Go,
// to the oracle's dequantizers of the checkpoint's own planes, element by
// element: NV4Blocks' and MX8Blocks' blocks, packed as TypeNV4P and
// TypeMX8P, from random codes, every scale byte but NaN (subnormal E4M3 and
// E8M0 0 among them), sheets of their own globals, and ragged widths -- one
// block, a part of a word, and a checkpoint's 1152. Then the violations:
// one block's scale changed, the codes read high nibble first, or a row's
// global dropped must move the decoded values.
func TestDecodeNV4AndMX8MatchTheOracle(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	const sheets, rows = 2, 3
	for _, k := range []int{16, 32, 48, 80, 1152} {
		codes := make([]byte, sheets*rows*k/2)
		for i := range codes {
			codes[i] = byte(rng.Uint32())
		}
		scales := make([]byte, sheets*rows*k/16)
		for i := range scales {
			scales[i] = fp8Scale(rng)
		}
		scales[0], scales[len(scales)-1] = 0x01, 0x7E
		global := []float32{0.33105251 / 2688, 1.0 / 3}
		want := make([]float32, sheets*rows*k)
		for s := range sheets {
			oracle.DequantNVFP4(want[s*rows*k:], codes[s*rows*k/2:], scales[s*rows*k/16:], global[s], rows, k)
		}
		ln, _ := Layout(TypeNV4P)
		// Each sheet packed alone, as the writer packs a bank.
		packNV4 := func(codes []byte) [sheets]planes {
			blocks, err := NV4Blocks(codes, scales, global, sheets, rows, k)
			if err != nil {
				t.Fatal(err)
			}
			var ps [sheets]planes
			per := len(blocks) / sheets
			for s := range sheets {
				qs, d, sc, err := layout.PackWeights(layout.NVFP4P, blocks[s*per:(s+1)*per], rows, k)
				if err != nil {
					t.Fatal(err)
				}
				ps[s] = planes{qs: wordBytes(qs), d: wordBytes(d), sc: wordBytes(sc)}
			}
			return ps
		}
		dec := func(ps [sheets]planes, r, e int) float32 {
			return DecodeElement[gv](ps[r/rows], ln, rows, gv{u: uint32(r % rows)}, gv{u: uint32(e)}).f
		}
		ps := packNV4(codes)
		nonzero := 0
		for r := range sheets * rows {
			for e := range k {
				got := dec(ps, r, e)
				if got != want[r*k+e] {
					t.Fatalf("nv4 k %d: element %d of row %d decodes to %v, the oracle %v", k, e, r, got, want[r*k+e])
				}
				if got != 0 {
					nonzero++
				}
			}
		}
		if nonzero < len(want)/2 {
			t.Fatalf("nv4 k %d: %d of %d elements nonzero: the comparison is degenerate", k, nonzero, len(want))
		}

		// The violations, past the first row and block.
		r, e := sheets*rows-1, k-1
		mut := append([]byte(nil), scales...)
		scales[(r*k+e)/16] ^= 0x08
		if dec(packNV4(codes), r, e) == want[r*k+e] && want[r*k+e] != 0 {
			t.Fatalf("nv4 k %d: a block's scale changed and its element did not", k)
		}
		scales = mut
		// The codes laid out high nibble first decode as the oracle reads
		// those codes, which are another row's values: a decoder reading the
		// nibbles in the other order would answer as the unswapped codes do.
		swapped := append([]byte(nil), codes...)
		for i := range swapped {
			swapped[i] = swapped[i]<<4 | swapped[i]>>4
		}
		bad := make([]float32, len(want))
		for s := range sheets {
			oracle.DequantNVFP4(bad[s*rows*k:], swapped[s*rows*k/2:], scales[s*rows*k/16:], global[s], rows, k)
		}
		psSw := packNV4(swapped)
		differ := 0
		for r := range sheets * rows {
			for e := range k {
				got := dec(psSw, r, e)
				if got != bad[r*k+e] {
					t.Fatalf("nv4 k %d: swapped element %d of row %d decodes to %v, the oracle %v", k, e, r, got, bad[r*k+e])
				}
				if got != want[r*k+e] {
					differ++
				}
			}
		}
		if differ < len(want)/4 {
			t.Fatalf("nv4 k %d: %d of %d elements move with the nibble order: the decoder does not observe it", k, differ, len(want))
		}

		vals := make([]byte, rows*k)
		for i := range vals {
			vals[i] = fp8Scale(rng)
		}
		mx := make([]byte, rows*k/32)
		for i := range mx {
			mx[i] = byte(100 + rng.IntN(50))
		}
		mx[0] = 0
		mglobal := []float32{0.37109375, 1, 2.0796757 / 448}
		if k%32 != 0 {
			if _, err := MX8Blocks(vals[:rows*(k/32*32)], mx, mglobal, rows, k); err == nil {
				t.Fatalf("mx8 k %d: a row of part of a block was laid out", k)
			}
			continue
		}
		blocks, err := MX8Blocks(vals, mx, mglobal, rows, k)
		if err != nil {
			t.Fatal(err)
		}
		packed := func(blocks []byte) planes {
			qs, d, sc, err := layout.PackWeights(layout.MXFP8P, blocks, rows, k)
			if err != nil {
				t.Fatal(err)
			}
			return planes{qs: wordBytes(qs), d: wordBytes(d), sc: wordBytes(sc)}
		}
		l, _ := Layout(TypeMX8P)
		p := packed(blocks)
		wantM := make([]float32, rows*k)
		oracle.DequantMXFP8(wantM, vals, mx, mglobal, rows, k)
		for r := range rows {
			for e := range k {
				got := DecodeElement[gv](p, l, rows, gv{u: uint32(r)}, gv{u: uint32(e)}).f
				if got != wantM[r*k+e] && !(math.IsNaN(float64(got)) && math.IsNaN(float64(wantM[r*k+e]))) {
					t.Fatalf("mx8 k %d: element %d of row %d decodes to %v, the oracle %v", k, e, r, got, wantM[r*k+e])
				}
			}
		}
		r, e = rows-1, k-1
		mut = append([]byte(nil), blocks...)
		mut[(r*(k/32)+e/32)*37+4] ^= 1
		if got := DecodeElement[gv](packed(mut), l, rows, gv{u: uint32(r)}, gv{u: uint32(e)}).f; got == wantM[r*k+e] && got != 0 {
			t.Fatalf("mx8 k %d: a block's exponent changed and its element did not", k)
		}
		// The row's global dropped: every element of a row whose global is
		// not one moves.
		unit, err := MX8Blocks(vals, mx, []float32{1, 1, 1}, rows, k)
		if err != nil {
			t.Fatal(err)
		}
		pu, moved := packed(unit), 0
		for e := range k {
			got := DecodeElement[gv](pu, l, rows, gv{u: 0}, gv{u: uint32(e)}).f
			if got != wantM[e] {
				moved++
			}
		}
		if moved < k/2 {
			t.Fatalf("mx8 k %d: with row 0's global dropped %d of its %d elements move: the decoder does not observe the global", k, moved, k)
		}
	}
}

// wordBytes is a plane's words as the little-endian bytes a file holds.
func wordBytes(w []uint32) []byte {
	b := make([]byte, 4*len(w))
	for i, v := range w {
		binary.LittleEndian.PutUint32(b[4*i:], v)
	}
	return b
}
