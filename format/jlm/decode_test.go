package jlm

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/internal/oracle"
)

// gv is a value of the Go evaluator: an integer's bits or a float. A
// product keeps its operands (pa, pb), so a sum of it is one expression as
// the packer's reader writes it: Go may fuse x*y - z there (arm64 does), and
// the evaluator rounds as the reader it is held to.
type gv struct {
	u      uint32
	f      float32
	pa, pb float32
	prod   bool
}

// planes evaluates the reading rules over a tensor's three word arrays.
type planes struct{ qs, d, sc []byte }

func (planes) U(x uint32) gv              { return gv{u: x} }
func (planes) Add(a, b gv) gv             { return gv{u: a.u + b.u} }
func (planes) Sub(a, b gv) gv             { return gv{u: a.u - b.u} }
func (planes) Mul(a, b gv) gv             { return gv{u: a.u * b.u} }
func (planes) Div(a, b gv) gv             { return gv{u: a.u / b.u} }
func (planes) Rem(a, b gv) gv             { return gv{u: a.u % b.u} }
func (planes) Min(a, b gv) gv             { return gv{u: min(a.u, b.u)} }
func (planes) Shr(a, b gv) gv             { return gv{u: a.u >> b.u} }
func (planes) Shl(a, b gv) gv             { return gv{u: a.u << b.u} }
func (planes) And(a, b gv) gv             { return gv{u: a.u & b.u} }
func (planes) Xor(a, b gv) gv             { return gv{u: a.u ^ b.u} }
func (planes) Code(t *[16]uint8, q gv) gv { return gv{u: uint32(t[q.u])} }
func (planes) Bytes(t *[16]uint8, q gv) gv {
	var w uint32
	for b := range 4 {
		w |= uint32(t[q.u>>(8*b)&0xff]) << (8 * b)
	}
	return gv{u: w}
}
func (planes) Half(a gv) gv        { return gv{f: float32(quant.DecodeHalf(uint16(a.u)))} }
func (planes) F32(a gv) gv         { return gv{f: math.Float32frombits(a.u)} }
func (planes) Int(a gv) gv         { return gv{f: float32(int32(a.u))} }
func (planes) Float(a gv) gv       { return gv{f: float32(a.u)} }
func (planes) FConst(x float32) gv { return gv{f: x} }
func (planes) FMul(a, b gv) gv     { return gv{f: a.f * b.f, pa: a.f, pb: b.f, prod: true} }

func (planes) FSub(a, b gv) gv {
	if a.prod {
		return gv{f: a.pa*a.pb - b.f}
	}
	return gv{f: a.f - b.f}
}

func (planes) FAdd(a, b gv) gv {
	if a.prod {
		return gv{f: a.pa*a.pb + b.f}
	}
	return gv{f: a.f + b.f}
}

func (p planes) Word(pl Plane, i gv) gv {
	b := [...][]byte{p.qs, p.d, p.sc}[pl]
	return gv{u: binary.LittleEndian.Uint32(b[4*i.u:])}
}

// TestDecodeMatchesThePacker holds DecodeElement, evaluated in Go, to the
// packer's reference reader (oracle.RowPacked) on every element of every row
// of random tensors of every packed type: random payload and scale words,
// super-scales drawn finite, an odd row count so two rows a d word leave a
// half alone.
func TestDecodeMatchesThePacker(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	half := func() uint32 {
		// A binary16 of exponent 8..22: finite, neither tiny nor huge.
		return uint32(rng.IntN(2))<<15 | uint32(8+rng.IntN(15))<<10 | uint32(rng.IntN(1024))
	}
	checked := 0
	for c := TypeNone + 1; c <= typeMax; c++ {
		if !c.Valid() {
			continue
		}
		l, ok := Layout(c)
		q, packed := packerOf(c)
		if !ok || !packed {
			continue
		}
		const rows = 5
		k := 2 * l.Sub * l.SuperSub
		k = max(k, q.Elems())
		k = (k + q.Elems() - 1) / q.Elems() * q.Elems()
		nq, nd, nsc, err := layout.PackedWords(q, rows, k)
		if err != nil {
			t.Fatalf("%s: %v", c, err)
		}
		if a, b, cc := l.Words(rows, k); a != nq || b != nd || cc != nsc {
			t.Fatalf("%s: Words says %d/%d/%d, the packer %d/%d/%d", c, a, b, cc, nq, nd, nsc)
		}
		p := planes{qs: make([]byte, 4*nq), d: make([]byte, 4*nd), sc: make([]byte, 4*nsc)}
		for i := 0; i < nq; i++ {
			binary.LittleEndian.PutUint32(p.qs[4*i:], finiteE4M3(rng.Uint32(), l.E4M3))
		}
		for i := 0; i < nsc; i++ {
			v := rng.Uint32()
			if l.RowScale {
				v = math.Float32bits(float32(0.25 + rng.Float64()))
			}
			binary.LittleEndian.PutUint32(p.sc[4*i:], v)
		}
		for i := 0; i < nd; i++ {
			var w uint32
			switch {
			case l.ScaleE4M3:
				w = finiteE4M3(rng.Uint32(), true)
			case l.E8M0:
				for s := 0; s < 4; s++ {
					w |= uint32(110+rng.IntN(30)) << (8 * s)
				}
			case l.D32:
				w = math.Float32bits(float32(rng.NormFloat64()))
			default:
				w = half() | half()<<16
			}
			binary.LittleEndian.PutUint32(p.d[4*i:], w)
		}
		want := make([]float32, k)
		for r := range rows {
			if err := oracle.RowPacked(want, q, p.qs, p.d, p.sc, r, rows, k); err != nil {
				t.Fatalf("%s: %v", c, err)
			}
			for e := range k {
				got := DecodeElement[gv](p, l, rows, gv{u: uint32(r)}, gv{u: uint32(e)}).f
				if got != want[e] {
					t.Fatalf("%s: row %d element %d decodes to %v, the packer's reader %v", c, r, e, got, want[e])
				}
				checked++
			}
		}
	}
	if checked == 0 {
		t.Fatal("no packed type was decoded -- this gate proved nothing")
	}
	t.Logf("%d elements of every packed type decode as the packer's reader does", checked)
}

// TestDecodeVerbatimMatchesTheDecoders holds DecodeVerbatim to the quant
// package's own decoders of f32, f16 and bf16, element by element.
func TestDecodeVerbatimMatchesTheDecoders(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	const rows, k = 3, 7
	for _, c := range []Type{TypeF32, TypeF16, TypeBF16, TypeIQ4NL} {
		k := k
		if c == TypeIQ4NL {
			// Five blocks a row, 90 bytes: rows and scales off the words.
			k = 160
		}
		words, err := VerbatimWords(c, rows, k)
		if err != nil {
			t.Fatal(err)
		}
		raw := make([]byte, words*4)
		n := len(raw)
		for i := 0; i < rows*k && c != TypeIQ4NL; i++ {
			v := float32(rng.NormFloat64())
			switch c {
			case TypeF32:
				binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
				n = 4 * rows * k
			case TypeF16:
				binary.LittleEndian.PutUint16(raw[2*i:], quant.EncodeHalf(v))
				n = 2 * rows * k
			default:
				binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(v)>>16))
				n = 2 * rows * k
			}
		}
		if c == TypeIQ4NL {
			n = rows * k / 32 * 18
			for i := range raw[:n] {
				raw[i] = byte(rng.Uint32())
			}
			for b := 0; b < n; b += 18 {
				binary.LittleEndian.PutUint16(raw[b:], quant.EncodeHalf(float32(rng.NormFloat64())))
			}
		}
		src, _ := SourceType(c)
		want := make([]float32, rows*k)
		if err := quant.Dequant32(src, raw[:n], want); err != nil {
			t.Fatalf("%s: %v", c, err)
		}
		p := planes{qs: raw}
		for r := range rows {
			for e := range k {
				if got := DecodeVerbatim[gv](p, c, k, gv{u: uint32(r)}, gv{u: uint32(e)}).f; got != want[r*k+e] {
					t.Fatalf("%s: element %d of row %d decodes to %v, the decoder %v", c, e, r, got, want[r*k+e])
				}
			}
		}
	}
}

// TestDecodeWordIsFourCodes holds DecodeWord, for every packed type it
// states, to DecodeParts' codes of the four elements, a byte each: a signed
// code as its two's-complement byte.
func TestDecodeWordIsFourCodes(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	stated := 0
	for c := TypeNone + 1; c <= typeMax; c++ {
		if !c.Valid() {
			continue
		}
		l, ok := Layout(c)
		if !ok {
			continue
		}
		const rows = 3
		k := 2 * l.Sub * l.SuperSub
		nq, nd, nsc := l.Words(rows, k)
		p := planes{qs: make([]byte, 4*nq), d: make([]byte, 4*nd), sc: make([]byte, 4*nsc)}
		for i := range p.qs {
			p.qs[i] = byte(rng.Uint32())
		}
		if _, ok := DecodeWord[gv](p, l, rows, gv{}, gv{}); !ok {
			continue
		}
		stated++
		for r := 0; r < rows; r++ {
			for col := 0; col < k; col += 4 {
				w, _ := DecodeWord[gv](p, l, rows, gv{u: uint32(r)}, gv{u: uint32(col)})
				for j := 0; j < 4; j++ {
					code, _, _ := DecodeParts[gv](p, l, rows, gv{u: uint32(r)}, gv{u: uint32(col + j)})
					if got, want := byte(w.u>>(8*j)), byte(code.u); got != want {
						t.Fatalf("%s row %d element %d: the word's byte %d, the element's code %d", c, r, col+j, got, want)
					}
				}
			}
		}
	}
	if stated < 5 {
		t.Fatalf("DecodeWord states %d types", stated)
	}
}

// finiteE4M3 is w with each byte the FP8-E4M3 fn variant's NaN pattern made
// finite, where its bytes are E4M3 values: the oracle reads the pattern as
// the checkpoint's NaN, the container as 480.
func finiteE4M3(w uint32, e4m3 bool) uint32 {
	if !e4m3 {
		return w
	}
	for s := 0; s < 32; s += 8 {
		if w>>s&0x7F == 0x7F {
			w ^= 1 << s
		}
	}
	return w
}
