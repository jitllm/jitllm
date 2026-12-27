package jlm

import (
	"math/bits"

	"github.com/jitllm/jitllm/format/quant"
)

// Grid is the reading rule of a type whose codes are the values of a
// constant table's entries: element e of a super-block is value e%Width of
// the entry its group of Width elements names (Index, IndexHi's bits above
// it), negated where its bit of the Signs of its eight is set; where the
// type has a Delta, the code is Mul times that value plus one, less two
// where the delta's bit is set. The payload plane holds each super-block's
// source words, its f16 d left out and in the d plane, two rows a word.
type Grid struct {
	Width   int    // values an entry: 8 or 4
	Entries string // the table, each value a signed byte
	Words   int    // a super-block's words in the payload plane
	Index   Field  // by group of Width elements
	IndexHi Field  // by group, Bits 0 where an index has no high bits
	Signs   Field  // by group of eight elements, Bits 0 where the entries are signed
	// Parity: Signs is seven bits a group, the eighth sign the parity of
	// the seven.
	Parity bool
	Delta  Field // by DeltaPer elements, Bits 0 where there is none
	// DeltaPer is the elements one delta bit covers, and Mul the code's
	// multiple of a value where there is a delta.
	DeltaPer, Mul int
	Scale         Field // by sub-block of TypeLayout.Sub elements
	// The scale is d*(ScaleMul*field + ScaleAdd)*ScalePow.
	ScaleMul, ScaleAdd int
	ScalePow           float32
}

// Field is a bit field of a super-block's payload words: instance i at bit
// Bit + A*(i/M) + B*(i%M), Bits wide, inside one word.
type Field struct{ Bit, A, M, B, Bits int }

// gridOf is the reading rule of a grid type, nil for any other. The fields
// are where the reference's block struct puts them, past its d.
func gridOf(t Type) *Grid {
	var g Grid
	switch t {
	case TypeIQ2XXS:
		g = Grid{Width: 8, Words: 16, Index: Field{0, 64, 4, 8, 8}, Signs: Field{32, 64, 4, 7, 7}, Parity: true,
			Scale: Field{60, 64, 1, 0, 4}, ScaleMul: 2, ScaleAdd: 1, ScalePow: 0.125}
	case TypeIQ2XS:
		g = Grid{Width: 8, Words: 18, Index: Field{0, 16, 1, 0, 9}, Signs: Field{9, 16, 1, 0, 7}, Parity: true,
			Scale: Field{512, 4, 1, 0, 4}, ScaleMul: 2, ScaleAdd: 1, ScalePow: 0.125}
	case TypeIQ2S:
		g = Grid{Width: 8, Words: 20, Index: Field{0, 8, 1, 0, 8}, IndexHi: Field{512, 2, 1, 0, 2}, Signs: Field{256, 8, 1, 0, 8},
			Scale: Field{576, 4, 1, 0, 4}, ScaleMul: 2, ScaleAdd: 1, ScalePow: 0.125}
	case TypeIQ3XXS:
		g = Grid{Width: 4, Words: 24, Index: Field{0, 8, 1, 0, 8}, Signs: Field{512, 32, 4, 7, 7}, Parity: true,
			Scale: Field{540, 32, 1, 0, 4}, ScaleMul: 2, ScaleAdd: 1, ScalePow: 0.25}
	case TypeIQ3S:
		g = Grid{Width: 4, Words: 27, Index: Field{0, 8, 1, 0, 8}, IndexHi: Field{512, 1, 1, 0, 1}, Signs: Field{576, 8, 1, 0, 8},
			Scale: Field{832, 4, 1, 0, 4}, ScaleMul: 2, ScaleAdd: 1, ScalePow: 1}
	case TypeIQ1S:
		g = Grid{Width: 8, Words: 12, Index: Field{0, 8, 1, 0, 8}, IndexHi: Field{256, 16, 4, 3, 3},
			Delta: Field{271, 16, 1, 0, 1}, DeltaPer: 32, Mul: 8,
			Scale: Field{268, 16, 1, 0, 3}, ScaleMul: 2, ScaleAdd: 1, ScalePow: 0.125}
	case TypeIQ1M:
		g = Grid{Width: 8, Words: 14, Index: Field{0, 8, 1, 0, 8}, IndexHi: Field{256, 4, 1, 0, 3},
			Delta: Field{259, 4, 1, 0, 1}, DeltaPer: 8, Mul: 8,
			Scale: Field{384, 16, 4, 3, 3}, ScaleMul: 2, ScaleAdd: 1, ScalePow: 0.125}
	default:
		return nil
	}
	src, _ := SourceType(t)
	g.Entries, _, _ = quant.GridTable(src)
	return &g
}

// gridSub is a grid type's elements a scale: its Scale field's group.
func gridSub(t Type) int {
	switch t {
	case TypeIQ2XS, TypeIQ2S, TypeIQ1M:
		return 16
	}
	return 32
}

// gridField is instance i of f in super-block super of row r: its bits of
// the payload word they sit in.
func gridField[V any](a Arith[V], f Field, g *Grid, rows int, super, r, i V) V {
	u := a.U
	at := a.Mul(i, u(uint32(f.A)))
	if f.M > 1 {
		at = a.Add(a.Mul(a.Div(i, u(uint32(f.M))), u(uint32(f.A))), a.Mul(a.Rem(i, u(uint32(f.M))), u(uint32(f.B))))
	}
	bit := a.Add(u(uint32(f.Bit)), at)
	w := a.Add(a.Mul(super, u(uint32(g.Words))), a.Div(bit, u(32)))
	v := a.Word(PlaneQS, a.Add(a.Mul(w, u(uint32(rows))), r))
	return a.And(a.Shr(v, a.Rem(bit, u(32))), u(uint32(1)<<f.Bits-1))
}

// gridParts is DecodeParts for a grid type: the code, a u32 whose bits are
// an int32, the sub-block's scale, and no bias.
func gridParts[V any](a Arith[V], l TypeLayout, rows int, r, c V) (code, scale, bias V) {
	g := l.Grid
	u := a.U
	super, e := a.Div(c, u(QK)), a.Rem(c, u(QK))
	dw := a.Word(PlaneD, a.Add(a.Mul(super, u(uint32((rows+1)/2))), a.Div(r, u(2))))
	d := a.Half(a.Shr(dw, a.Mul(a.Rem(r, u(2)), u(16))))
	sv := gridField(a, g.Scale, g, rows, super, r, a.Div(e, u(uint32(l.Sub))))
	sv = a.Add(a.Mul(sv, u(uint32(g.ScaleMul))), u(uint32(g.ScaleAdd)))
	scale = a.FMul(d, a.Float(sv))
	if g.ScalePow != 1 {
		scale = a.FMul(scale, a.FConst(g.ScalePow))
	}

	grp := a.Div(e, u(uint32(g.Width)))
	idx := gridField(a, g.Index, g, rows, super, r, grp)
	if g.IndexHi.Bits > 0 {
		idx = a.Add(idx, a.Shl(gridField(a, g.IndexHi, g, rows, super, r, grp), u(uint32(g.Index.Bits))))
	}
	j := a.Rem(e, u(uint32(g.Width)))
	word := a.Grid(g, a.Add(a.Mul(idx, u(uint32(g.Width/4))), a.Div(j, u(4))))
	b := a.And(a.Shr(word, a.Mul(a.Rem(j, u(4)), u(8))), u(0xff))
	code = a.Sub(a.Xor(b, u(0x80)), u(0x80))
	if g.Signs.Bits > 0 {
		s := gridField(a, g.Signs, g, rows, super, r, a.Div(e, u(8)))
		if g.Parity {
			p := a.Xor(s, a.Shr(s, u(4)))
			p = a.Xor(p, a.Shr(p, u(2)))
			p = a.Xor(p, a.Shr(p, u(1)))
			s = a.Add(s, a.Shl(a.And(p, u(1)), u(7)))
		}
		// Negated where the element's sign is set: its bits flipped, one
		// added.
		neg := a.And(a.Shr(s, a.Rem(e, u(8))), u(1))
		code = a.Add(a.Xor(code, a.Sub(u(0), neg)), neg)
	}
	if g.Delta.Bits > 0 {
		dl := gridField(a, g.Delta, g, rows, super, r, a.Div(e, u(uint32(g.DeltaPer))))
		code = a.Sub(a.Add(a.Mul(code, u(uint32(g.Mul))), u(1)), a.Shl(dl, u(1)))
	}
	return code, scale, a.FConst(0)
}

// gridWord is DecodeWord for a grid type: the four codes from element c,
// one a byte, a word of the table read once for the four. The signs are a
// byte mask, each code negated as its bits flipped and one added, and IQ1's
// code is Mul times the entry plus one less twice the delta, byte by byte.
func gridWord[V any](a Arith[V], l TypeLayout, rows int, r, c V) V {
	g := l.Grid
	u := a.U
	ones, lows := u(0x01010101), u(0x7f7f7f7f)
	add := func(x, y V) V {
		return a.Xor(a.Add(a.And(x, lows), a.And(y, lows)), a.And(a.Xor(x, y), u(0x80808080)))
	}
	super, e := a.Div(c, u(QK)), a.Rem(c, u(QK))
	grp := a.Div(e, u(uint32(g.Width)))
	idx := gridField(a, g.Index, g, rows, super, r, grp)
	if g.IndexHi.Bits > 0 {
		idx = a.Add(idx, a.Shl(gridField(a, g.IndexHi, g, rows, super, r, grp), u(uint32(g.Index.Bits))))
	}
	j := a.Rem(e, u(uint32(g.Width)))
	w := a.Grid(g, a.Add(a.Mul(idx, u(uint32(g.Width/4))), a.Div(j, u(4))))
	if g.Signs.Bits > 0 {
		s := gridField(a, g.Signs, g, rows, super, r, a.Div(e, u(8)))
		if g.Parity {
			p := a.Xor(s, a.Shr(s, u(4)))
			p = a.Xor(p, a.Shr(p, u(2)))
			p = a.Xor(p, a.Shr(p, u(1)))
			s = a.Add(s, a.Shl(a.And(p, u(1)), u(7)))
		}
		s4 := a.And(a.Shr(s, a.Rem(e, u(8))), u(0xf))
		one := a.And(a.Mul(s4, u(0x00204081)), ones)
		m := a.Mul(one, u(0xff))
		if g.carryFree() {
			w = a.Add(a.Xor(w, m), one)
		} else {
			w = add(a.Xor(w, m), one)
		}
	}
	if g.Delta.Bits > 0 {
		if n := bits.TrailingZeros(uint(g.Mul)); g.Mul == 1<<n {
			// A byte times 2^n is the byte shifted, the bits shifted in
			// from the byte below dropped.
			w = a.And(a.Shl(w, u(uint32(n))), u(0x01010101*uint32(0xff<<n&0xff)))
		} else {
			even := u(0x00ff00ff)
			M := u(uint32(g.Mul))
			w = a.Add(a.And(a.Mul(a.And(w, even), M), even), a.And(a.Shl(a.Mul(a.And(a.Shr(w, u(8)), even), M), u(8)), u(0xff00ff00)))
		}
		// One less twice the delta in every byte: 0x01 or 0xff, from a mask
		// of the delta's complement.
		dl := gridField(a, g.Delta, g, rows, super, r, a.Div(e, u(uint32(g.DeltaPer))))
		w = add(w, a.Xor(a.And(a.Sub(dl, u(1)), u(0xfefefefe)), u(0xffffffff)))
	}
	return w
}

// carryFree reports whether every value of g's table is 1 to 127: a value
// negated as its bits flipped and one added is then 1 to 255, so the four
// bytes of a word take the one added together, no byte carrying into the
// next.
func (g *Grid) carryFree() bool {
	for i := range len(g.Entries) {
		if v := g.Entries[i]; v == 0 || v > 127 {
			return false
		}
	}
	return true
}

// QK is a grid type's super-block: the elements one d covers.
const QK = 256
