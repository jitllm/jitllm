package composer

import (
	"fmt"
	"math/bits"

	"github.com/jitllm/jitllm/composer/ir"
)

// selectMin is the group past which a top-k is selected by a threshold
// rather than by ranking the whole group: ranking compares every pair of
// the group, the threshold reads it a few times and ranks only the k kept.
// Ranking is one parallel pass and the selection a dozen dependent ones, so
// the crossover is not the compare count's (sortPays'); no measurement
// places it. The bound sits between the groups the two serve: a router's
// experts (hundreds) ranked, a vocabulary's rows (tens of thousands)
// selected.
const selectMin = 1024

// selectBlock is the block a sort's and the selection's counts run over,
// for a group of S: a power of two near the cube root of 2S, where a sort's
// counts before an element (S times the block) and those before a block
// (the blocks squared) cost about the same. The selection counts an
// element's place by words (selectWord), a sixteenth of that, but its
// threshold rounds count over the blocks too, and a block four times as
// wide measured slower on the CPU.
func selectBlock(S int) int {
	b := 16
	for b*b*b < 2*S {
		b *= 2
	}
	return b
}

// selectWord is the elements a word of the selection's masks holds, their
// bits above the threshold in its low half and at it in its high half, so
// that a word's counts are one word packed as the block counts are.
const (
	selectWord      = 16
	selectWordShift = 4
)

// wordCounts is the count of the bits set in each half of m, in that half.
func (x *exprs) wordCounts(m int) int {
	U := ir.U32
	m = x.op(OpSub, U, m, x.op(OpAnd, U, x.op(OpShr, U, m, x.u(1)), x.u(0x55555555)))
	m = x.op(OpAdd, U, x.op(OpAnd, U, m, x.u(0x33333333)), x.op(OpAnd, U, x.op(OpShr, U, m, x.u(2)), x.u(0x33333333)))
	m = x.op(OpAnd, U, x.op(OpAdd, U, m, x.op(OpShr, U, m, x.u(4))), x.u(0x0f0f0f0f))
	return x.op(OpAnd, U, x.op(OpAdd, U, m, x.op(OpShr, U, m, x.u(8))), x.u(0x00ff00ff))
}

// orderKey is x's float order as an unsigned order: the sign bit flipped on
// a positive float, every bit on a negative one, -0 taken as +0 so that the
// two compare equal as floats do.
func (x *exprs) orderKey(v int) int {
	U := ir.U32
	b := x.un(OpBitcast, U, v)
	b = x.sel(U, x.op(OpLess, ir.Pred, x.op(OpXor, U, b, x.u(0x80000000)), x.u(1)), x.u(0), b)
	neg := x.op(OpLess, ir.Pred, x.u(0x7fffffff), b)
	return x.sel(U, neg, x.op(OpXor, U, b, x.u(0xffffffff)), x.op(OpOr, U, b, x.u(0x80000000)))
}

// countsAt is the packed count of key k against threshold t: one where k is
// above t, 1<<16 where it equals t.
func (x *exprs) countsAt(k, t int) int {
	U := ir.U32
	above := x.op(OpLess, ir.Pred, t, k)
	below := x.op(OpLess, ir.Pred, k, t)
	return x.sel(U, above, x.u(1), x.sel(U, below, x.u(0), x.u(1<<16)))
}

// decomposeTopKSelect is the K largest of each row of S, largest first and
// equal values to the lower index, for a row too long to rank whole: the
// K-th largest key found four bits a round (each round counts the keys at
// or above fifteen candidates and keeps the largest that K reach), the keys
// above it and the first of those equal to it -- K in all -- written in
// index order by their prefix counts (counted a block at a time), then the
// K ranked as decomposeTopKRanked ranks a group, or sorted where K is wide
// enough that the sort costs less (sortPays). Its work is a few passes over
// the row and K squared compares, or the sort's.
func decomposeTopKSelect(c *Context, in, sel, val Operand, S, K int) []Prim {
	U, I, F := ir.U32, ir.I32, ir.F32
	R := c.Step.Rows
	B := selectBlock(S)
	sh := bits.TrailingZeros(uint(B))
	nb := (S + B - 1) / B
	nw, wpb := (S+selectWord-1)/selectWord, B/selectWord
	wsh := bits.TrailingZeros(uint(wpb))
	name := val.Name
	// Not Temp: a count is read past the kernel after its producer (the
	// prefix counts by the scatter, the kept by the ranking), which a chain
	// of the two that drops a Temp value's store would lose.
	scratch := func(s string, t ir.Type) Operand {
		return Operand{Kind: OperandScratch, Name: name + "." + s, Elem: t}
	}
	keyLoad := func(x *exprs, r, j int) int {
		return x.orderKey(x.load(0, x.op(OpAdd, U, x.op(OpMul, U, r, x.u(uint32(S))), j)))
	}
	ext := map[int]int{0: R * S}
	// A round's counts are sums of ones in floats, exact under 2^24, so a
	// device sums them as it sums floats, then made words.
	words := func(from, to Operand, n int) Prim {
		var x exprs
		x.un(OpBitcast, U, x.un(OpCvtI32, I, x.at(0, []int{R, n}, x.coord(0), x.coord(1))))
		return Prim{Kind: PrimMap, Shape: []int{R, n}, In: []Operand{from}, Out: to, Expr: x.e}
	}

	// A block's element j, clamped to the row where its blocks are not whole
	// (inRow says which are the row's).
	blockAt := func(x *exprs, b, u int) (j, jc int) {
		j = x.op(OpAdd, U, x.op(OpShl, U, b, x.u(uint32(sh))), u)
		if S%B != 0 {
			return j, x.op(OpMin, U, j, x.u(uint32(S-1)))
		}
		return j, j
	}
	// An expression's value is its last node: v where the blocks are
	// whole, else a select made after it.
	inRow := func(x *exprs, j int, t ir.Type, v int) int {
		if S%B == 0 {
			return v
		}
		none := x.add(Expr{Op: OpConst, Type: t})
		return x.sel(t, x.op(OpLess, ir.Pred, j, x.u(uint32(S))), v, none)
	}

	var prims []Prim
	var t Operand
	for round := range 8 {
		s := uint32(28 - 4*round)
		part := scratch(fmt.Sprintf("cnt%d.blocks", round), F)
		cnt, cw := scratch(fmt.Sprintf("cnt%d", round), F), scratch(fmt.Sprintf("cnt%d.w", round), U)
		// Each block's count at or above each candidate, then the blocks'
		// counts summed: fifteen sums over the whole row would be fifteen
		// workgroups' work, a device's few units reading the row while the
		// rest wait.
		var cx exprs
		r, d, b, u := cx.coord(0), cx.coord(1), cx.coord(2), cx.coord(3)
		base := cx.u(0)
		if round > 0 {
			base = cx.at(1, []int{R}, r)
		}
		thr := cx.op(OpAdd, U, base, cx.op(OpShl, U, cx.op(OpAdd, U, d, cx.u(1)), cx.u(s)))
		j, jc := blockAt(&cx, b, u)
		inRow(&cx, j, F, cx.sel(F, cx.op(OpLess, ir.Pred, keyLoad(&cx, r, jc), thr), cx.f(0), cx.f(1)))
		cin := []Operand{in}
		if round > 0 {
			cin = append(cin, t)
		}
		var sx exprs
		sx.at(0, []int{R, 15, nb}, sx.coord(0), sx.coord(1), sx.coord(2))
		prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, 15, nb, B}, In: cin, Out: part, Combine: OpAdd, Type: F, Expr: cx.e,
			Facts: Facts{Extents: ext}},
			Prim{Kind: PrimReduce, Shape: []int{R, 15, nb}, In: []Operand{part}, Out: cnt, Combine: OpAdd, Type: F, Expr: sx.e},
			words(cnt, cw, 15))

		next := scratch(fmt.Sprintf("t%d", round+1), U)
		var ux exprs
		r, j = ux.coord(0), ux.coord(1)
		prev := ux.u(0)
		if round > 0 {
			prev = ux.at(1, []int{R}, r)
		}
		jm := ux.op(OpSub, U, ux.op(OpMax, U, j, ux.u(1)), ux.u(1))
		reach := ux.sel(U, ux.op(OpLess, ir.Pred, ux.at(0, []int{R, 15}, r, jm), ux.u(uint32(K))), ux.u(0), ux.u(1<<s))
		ux.sel(U, ux.op(OpLess, ir.Pred, j, ux.u(1)), prev, reach)
		uin := []Operand{cw}
		if round > 0 {
			uin = append(uin, t)
		}
		prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, 16}, In: uin, Out: next, Combine: OpAdd, Type: U, Expr: ux.e})
		t = next
	}

	// Each word of the row's elements, a word's bits theirs: bit u where
	// element u of the word is above the threshold, bit 16+u where it is at
	// it. The counts the scatter places an element by are counted from
	// these, a word for a word's elements, rather than held an element each.
	mask := scratch("mask", U)
	var mx exprs
	r, w, u := mx.coord(0), mx.coord(1), mx.coord(2)
	j := mx.op(OpAdd, U, mx.op(OpShl, U, w, mx.u(selectWordShift)), u)
	jc := j
	if S%selectWord != 0 {
		jc = mx.op(OpMin, U, j, mx.u(uint32(S-1)))
	}
	k := keyLoad(&mx, r, jc)
	tt := mx.at(1, []int{R}, r)
	bit := mx.sel(U, mx.op(OpLess, ir.Pred, tt, k), mx.op(OpShl, U, mx.u(1), u),
		mx.sel(U, mx.op(OpLess, ir.Pred, k, tt), mx.u(0), mx.op(OpShl, U, mx.u(1<<16), u)))
	if S%selectWord != 0 {
		mx.sel(U, mx.op(OpLess, ir.Pred, j, mx.u(uint32(S))), bit, mx.u(0))
	}
	prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, nw, selectWord}, In: []Operand{in, t}, Out: mask, Combine: OpAdd, Type: U,
		Expr: mx.e, Facts: Facts{Extents: ext}})

	// The counts above and at the threshold, packed (wordCounts), of each
	// block's words, and of the words before each word in its block.
	wordSums := func(name string, block bool) Operand {
		out := scratch(name, U)
		var x exprs
		r, o, q := x.coord(0), x.coord(1), x.coord(2)
		first := x.op(OpShl, U, o, x.u(uint32(wsh)))
		if !block {
			first = x.op(OpShl, U, x.op(OpShr, U, o, x.u(uint32(wsh))), x.u(uint32(wsh)))
		}
		at := x.op(OpAdd, U, first, q)
		c := x.wordCounts(x.at(0, []int{R, nw}, r, x.op(OpMin, U, at, x.u(uint32(nw-1)))))
		live := x.op(OpLess, ir.Pred, at, x.u(uint32(nw)))
		shape := []int{R, nb, wpb}
		if !block {
			live = x.op(OpLess, ir.Pred, q, x.op(OpAnd, U, o, x.u(uint32(wpb-1))))
			shape = []int{R, nw, wpb}
		}
		x.sel(U, live, c, x.u(0))
		prims = append(prims, Prim{Kind: PrimReduce, Shape: shape, In: []Operand{mask}, Out: out, Combine: OpAdd, Type: U, Expr: x.e})
		return out
	}
	blk, wordBefore := wordSums("blocks", true), wordSums("word.before", false)

	// The keys above the threshold: the blocks' counts above it summed.
	above := scratch("above", U)
	var ax exprs
	ax.op(OpAnd, U, ax.at(0, []int{R, nb}, ax.coord(0), ax.coord(1)), ax.u(0xffff))
	prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, nb}, In: []Operand{blk}, Out: above, Combine: OpAdd, Type: U, Expr: ax.e})

	// The counts before each block, above and at the threshold.
	pre := [2]Operand{scratch("above.before", U), scratch("at.before", U)}
	for h, p := range pre {
		var px exprs
		r, b, v := px.coord(0), px.coord(1), px.coord(2)
		w := px.at(0, []int{R, nb}, r, v)
		if h == 0 {
			w = px.op(OpAnd, U, w, px.u(0xffff))
		} else {
			w = px.op(OpShr, U, w, px.u(16))
		}
		px.sel(U, px.op(OpLess, ir.Pred, v, b), w, px.u(0))
		prims = append(prims, Prim{Kind: PrimReduce, Shape: []int{R, nb, nb}, In: []Operand{blk}, Out: p, Combine: OpAdd, Type: U, Expr: px.e})
	}

	// Every kept element written at its place among its row's kept, in
	// index order; the others at the place after them, a row K+1 wide. An
	// element's counts before it are its block's, its word's within the
	// block and its word's bits below its own; its class is its bits.
	ids, vals := scratch("kept", U), scratch("kept.v", F)
	var sx exprs
	r, i := sx.coord(0), sx.coord(1)
	v := sx.at(0, []int{R, S}, r, i)
	wi := sx.op(OpShr, U, i, sx.u(selectWordShift))
	sb := sx.op(OpAnd, U, i, sx.u(selectWord-1))
	m := sx.at(4, []int{R, nw}, r, wi)
	low := sx.op(OpSub, U, sx.op(OpShl, U, sx.u(1), sb), sx.u(1))
	below := sx.op(OpAdd, U, sx.at(5, []int{R, nw}, r, wi), sx.wordCounts(sx.op(OpAnd, U, m, sx.op(OpOr, U, low, sx.op(OpShl, U, low, sx.u(16))))))
	bi := sx.op(OpShr, U, i, sx.u(uint32(sh)))
	ab := sx.op(OpAdd, U, sx.at(2, []int{R, nb}, r, bi), sx.op(OpAnd, U, below, sx.u(0xffff)))
	eb := sx.op(OpAdd, U, sx.at(3, []int{R, nb}, r, bi), sx.op(OpShr, U, below, sx.u(16)))
	isAbove := sx.op(OpAnd, U, sx.op(OpShr, U, m, sb), sx.u(1))
	isAt := sx.op(OpAnd, U, sx.op(OpShr, U, m, sx.op(OpAdd, U, sb, sx.u(16))), sx.u(1))
	need := sx.op(OpSub, U, sx.u(uint32(K)), sx.at(1, []int{R}, r))
	kept := sx.sel(U, sx.op(OpLess, ir.Pred, sx.u(0), isAbove), sx.u(1),
		sx.sel(U, sx.op(OpLess, ir.Pred, sx.u(0), isAt), sx.sel(U, sx.op(OpLess, ir.Pred, eb, need), sx.u(1), sx.u(0)), sx.u(0)))
	row := sx.op(OpMul, U, r, sx.u(uint32(K+1)))
	place := sx.op(OpAdd, U, row, sx.op(OpAdd, U, ab, sx.op(OpMin, U, eb, need)))
	dest := sx.sel(U, sx.op(OpLess, ir.Pred, sx.u(0), kept), place, sx.op(OpAdd, U, row, sx.u(uint32(K))))
	prims = append(prims, Prim{Kind: PrimMap, Shape: []int{R, S}, In: []Operand{in, above, pre[0], pre[1], mask, wordBefore}, Out: ids, Expr: sx.e,
		Stores: []PrimStore{
			{Out: ids, Index: dest, Value: i, Extent: R * (K + 1)},
			{Out: vals, Index: dest, Value: v, Extent: R * (K + 1)},
		}})

	if sortPays(K) {
		return append(prims, sortedPlaces(c, vals, &ids, sel, val, K, K+1)...)
	}
	return append(prims, rankedPlaces(c, vals, &ids, sel, val, 1, K, K, K+1)...)
}
