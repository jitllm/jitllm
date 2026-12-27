package composer

import (
	"math"
	"math/bits"
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
)

// powerOfTwo is n where node i is the constant 2^n, n at least one.
func (k *Kernel) powerOfTwo(i int) (int, bool) {
	nd := k.Nodes[i]
	if nd.Op != OpConst || nd.Imm < 2 || nd.Imm&(nd.Imm-1) != 0 {
		return 0, false
	}
	n := 0
	for v := nd.Imm; v > 1; v >>= 1 {
		n++
	}
	return n, true
}

// Simplify folds what the IR's structure decides: equal nodes merged, the
// integer arithmetic of constants done, identities removed, a loop of one
// trip and no carried value dropped, and what a loop's iteration is known
// to satisfy, being below its count and a range's position inside it and
// below its end, taken as decided. With ConstLast, a commutative float
// operation reads a constant as its second operand.
type Simplify struct {
	ConstLast bool
}

func (Simplify) Name() string { return "simplify" }

func (p Simplify) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p Simplify) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	m := k.clone()
	changed := false
	for {
		step := m.cse(m.streamed())
		step = m.foldDecided() || step
		step = m.dropUnitLoops() || step
		step = m.dropEmptyLoops() || step
		step = p.ConstLast && m.constLast() || step
		if !step {
			break
		}
		changed = true
		m.compact()
	}
	if !changed {
		return nil, false, nil
	}
	return []*Kernel{m}, true, nil
}

// constLast swaps a commutative float operation's constant first operand
// for its second.
func (k *Kernel) constLast() bool {
	changed := false
	for i, nd := range k.Nodes {
		switch nd.Op {
		case OpAdd, OpMul, OpMin, OpMax:
		default:
			continue
		}
		if nd.Type == ir.F32 && k.Nodes[nd.A].Op == OpConst && k.Nodes[nd.B].Op != OpConst {
			k.Nodes[i].A, k.Nodes[i].B = nd.B, nd.A
			changed = true
		}
	}
	return changed
}

// cse merges each node into the first node equal to it: the same op, type,
// operands and immediate, a load only of a buffer the kernel does not
// store, and of a weight only where weights is set: a streamed weight's
// load held across a body is a register a jam needs.
//
// The first of each kind is found in a table of node indices, open-addressed
// and compared by the nodes themselves, so a kernel of two hundred thousand
// nodes holds two words each rather than a key of a hundred bytes.
func (k *Kernel) cse(weights bool) bool {
	var stores [16]Operand
	stored := stores[:0]
	for _, s := range k.Stores {
		if !s.Barrier && !s.Run {
			if o := k.Bufs[s.Buf].Operand; !slices.Contains(stored, o) {
				stored = append(stored, o)
			}
		}
	}
	bufStored := make([]bool, len(k.Bufs))
	for i := range k.Bufs {
		bufStored[i] = slices.Contains(stored, k.Bufs[i].Operand)
	}
	same := make([]int32, len(k.Nodes))
	for i := range same {
		same[i] = -1
	}
	table := make([]int32, 1<<bits.Len(uint(2*len(k.Nodes))))
	mask := uint64(len(table) - 1)
	var bi, bj [3]int
	merged := false
	for i := range k.Nodes {
		nd := &k.Nodes[i]
		switch nd.Op {
		case OpFold, OpExchange, OpShuffle, OpGroupSum, OpGroupMax:
			continue
		case OpLoad:
			if bufStored[nd.Buf] || !weights && k.Bufs[nd.Buf].Operand.Kind == OperandWeight {
				continue
			}
		}
		h := k.cseHash(i, same, &bi)
		found := false
		for p := h & mask; table[p] != 0; p = (p + 1) & mask {
			if j := int(table[p] - 1); k.cseEqual(i, j, same, &bi, &bj) {
				same[i] = int32(j)
				merged, found = true, true
				break
			}
		}
		if found {
			continue
		}
		p := h & mask
		for table[p] != 0 {
			p = (p + 1) & mask
		}
		table[p] = int32(i + 1)
	}
	if merged {
		k.redirectWith(func(x int) (int, bool) {
			if x < 0 || x >= len(same) || same[x] < 0 {
				return 0, false
			}
			return int(same[x]), true
		})
	}
	return merged
}

// cseOperand is node operand o as the merges so far leave it.
func cseOperand(same []int32, o int) int {
	if o >= 0 && o < len(same) && same[o] >= 0 {
		return int(same[o])
	}
	return o
}

// cseHash is a hash of what cseEqual compares of node i.
func (k *Kernel) cseHash(i int, same []int32, buf *[3]int) uint64 {
	nd := &k.Nodes[i]
	h := uint64(nd.Op)*0x9e3779b97f4a7c15 + 1
	mix := func(v uint64) { h = (h ^ v) * 0xff51afd7ed558ccd; h ^= h >> 32 }
	switch nd.Op {
	case OpConst, OpCoord, OpParam, OpLength, OpSpan:
		mix(uint64(nd.Type))
		mix(uint64(nd.A))
		mix(uint64(nd.Imm))
	case OpIter:
		mix(uint64(nd.At))
	default:
		mix(uint64(nd.Type))
		mix(uint64(nd.At))
		mix(uint64(nd.Buf))
		mix(uint64(nd.Imm))
		if nd.Tile != nil {
			mix(uint64(nd.Tile.Rows)<<32 | uint64(nd.Tile.Cols))
			mix(uint64(nd.Tile.Elem)<<8 | uint64(nd.Tile.Use))
		}
		for _, o := range k.args(i, buf) {
			mix(uint64(cseOperand(same, o)))
		}
	}
	return h
}

// cseEqual reports whether nodes i and j are the same value: cse's key, field
// by field.
func (k *Kernel) cseEqual(i, j int, same []int32, bi, bj *[3]int) bool {
	a, b := &k.Nodes[i], &k.Nodes[j]
	if a.Op != b.Op {
		return false
	}
	switch a.Op {
	case OpConst, OpCoord, OpParam, OpLength, OpSpan:
		return a.Type == b.Type && a.A == b.A && a.Imm == b.Imm
	case OpIter:
		return a.At == b.At
	}
	if a.Type != b.Type || a.At != b.At || a.Buf != b.Buf || a.Imm != b.Imm || (a.Tile == nil) != (b.Tile == nil) || a.Tile != nil && *a.Tile != *b.Tile {
		return false
	}
	x, y := k.args(i, bi), k.args(j, bj)
	if len(x) != len(y) {
		return false
	}
	for n := range x {
		if cseOperand(same, x[n]) != cseOperand(same, y[n]) {
			return false
		}
	}
	return true
}

// redirectMany is redirectAll for each node of same, to the node it maps to,
// in one sweep: a kernel of two hundred thousand nodes with as many
// duplicates read every node once per duplicate.
func (k *Kernel) redirectMany(same map[int]int) {
	if len(same) == 0 {
		return
	}
	k.redirectWith(func(x int) (int, bool) {
		j, ok := same[x]
		return j, ok
	})
}

// redirectWith is redirectMany for the nodes to says where to.
func (k *Kernel) redirectWith(to func(x int) (int, bool)) {
	node := func(x *int) {
		if j, ok := to(*x); ok {
			*x = j
		}
	}
	// A reference that is one past its node, zero for none.
	next := func(x *int) {
		if j, ok := to(*x - 1); ok && *x > 0 {
			*x = j + 1
		}
	}
	remap := func(x int) int {
		if j, ok := to(x); ok {
			return j
		}
		return x
	}
	var buf [3]int
	for i := range k.Nodes {
		if !slices.ContainsFunc(k.args(i, &buf), func(x int) bool {
			_, ok := to(x)
			return ok
		}) {
			continue
		}
		k.mapOperands(&k.Nodes[i], remap)
	}
	for i := range k.Stores {
		if k.Stores[i].Barrier || k.Stores[i].Run {
			continue
		}
		k.mapStore(&k.Stores[i], remap)
	}
	for i := range k.Loops {
		l := &k.Loops[i]
		next(&l.Count)
		next(&l.Span)
		next(&l.Elem)
		next(&l.End)
		for j := range l.Cursors {
			next(&l.Cursors[j].Init)
		}
	}
	next(&k.Rows)
	next(&k.Clamp)
	next(&k.LiveParts)
	next(&k.TileBase)
	next(&k.TileLast)
	next(&k.TileFirst)
	for i := range k.Bufs {
		next(&k.Bufs[i].Base)
		next(&k.Bufs[i].Offset)
		for j := range k.Bufs[i].Dims {
			next(&k.Bufs[i].Dims[j])
		}
	}
	for i := range k.Args {
		next(&k.Args[i].Node)
	}
	if p := k.Positions; p != nil {
		q := *p
		node(&q.First)
		node(&q.End)
		q.Live = append([]int(nil), p.Live...)
		q.Pos = append([]int(nil), p.Pos...)
		for _, xs := range [][]int{q.Live, q.Pos} {
			for j := range xs {
				node(&xs[j])
			}
		}
		next(&q.Span)
		next(&q.Part)
		next(&q.Parts)
		k.Positions = &q
	}
}

// redirectAll points every reader of node from at node to: nodes, stores,
// loops, buffers and facts.
func (k *Kernel) redirectAll(from, to int) {
	k.redirect(from, to, -1)
	re := func(x *int) {
		if *x == from+1 {
			*x = to + 1
		}
	}
	for i := range k.Loops {
		l := &k.Loops[i]
		re(&l.Count)
		re(&l.Span)
		re(&l.Elem)
		re(&l.End)
		for j := range l.Cursors {
			re(&l.Cursors[j].Init)
		}
	}
	re(&k.Rows)
	re(&k.Clamp)
	re(&k.LiveParts)
	re(&k.TileBase)
	re(&k.TileLast)
	re(&k.TileFirst)
	for i := range k.Bufs {
		re(&k.Bufs[i].Base)
		re(&k.Bufs[i].Offset)
		for j := range k.Bufs[i].Dims {
			re(&k.Bufs[i].Dims[j])
		}
	}
	for i := range k.Args {
		re(&k.Args[i].Node)
	}
	if p := k.Positions; p != nil {
		q := *p
		if q.First == from {
			q.First = to
		}
		if q.End == from {
			q.End = to
		}
		q.Live = append([]int(nil), p.Live...)
		q.Pos = append([]int(nil), p.Pos...)
		for _, xs := range [][]int{q.Live, q.Pos} {
			for j := range xs {
				if xs[j] == from {
					xs[j] = to
				}
			}
		}
		re(&q.Span)
		re(&q.Part)
		re(&q.Parts)
		k.Positions = &q
	}
}

func (k *Kernel) isConst(i int, v int64) bool {
	nd := k.Nodes[i]
	return nd.Op == OpConst && nd.Imm == v && nd.Type != ir.F32
}

// countOf is the loop whose count node i is, or -1.
func (k *Kernel) countOf(i int) int {
	for c, l := range k.Loops {
		if l.Count == i+1 {
			return c
		}
	}
	return -1
}

// foldDecided rewrites each node its operands decide.
func (k *Kernel) foldDecided() bool {
	changed := false
	to := func(i, j int) {
		k.redirectAll(i, j)
		changed = true
	}
	for i := range k.Nodes {
		nd := k.Nodes[i]
		if nd.Type == ir.F32 && nd.Op != OpSelect && nd.Op != OpBitcast && nd.Op != OpCvtF32 {
			continue
		}
		a, b := nd.A, nd.B
		switch nd.Op {
		case OpCvtF32:
			// A word known here, an iteration of a loop of one trip among
			// them, is the float it converts to.
			if c := k.Nodes[a]; c.Op == OpConst && (c.Type == ir.I32 || uint32(c.Imm) < 1<<31) {
				k.Nodes[i] = Node{Op: OpConst, Type: ir.F32, Imm: int64(math.Float32bits(float32(int32(uint32(c.Imm)))))}
				changed = true
			}
		case OpAdd:
			if k.isConst(b, 0) {
				to(i, a)
			} else if k.isConst(a, 0) {
				to(i, b)
			} else if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(uint32(ca.Imm + cb.Imm))}
				changed = true
			}
		case OpSub:
			if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst && nd.Type == ir.U32 {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(uint32(ca.Imm) - uint32(cb.Imm))}
				changed = true
			} else if k.isConst(b, 0) {
				to(i, a)
			} else if x := k.Nodes[a]; x.Op == OpAdd && x.A == b {
				to(i, x.B)
			} else if x.Op == OpAdd && x.B == b {
				to(i, x.A)
			}
		case OpMul:
			if k.isConst(b, 1) {
				to(i, a)
			} else if k.isConst(a, 1) {
				to(i, b)
			} else if k.isConst(a, 0) || k.isConst(b, 0) {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type}
				changed = true
			} else if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(uint32(ca.Imm * cb.Imm))}
				changed = true
			} else if x := k.Nodes[a]; nd.Type == ir.U32 && x.Op == OpMul && x.Type == ir.U32 && cb.Op == OpConst && k.Nodes[x.B].Op == OpConst {
				// (x*c1)*c2 is x*(c1*c2).
				k.Nodes[i] = Node{Op: OpMul, Type: ir.U32, A: x.A, B: k.u32(int(uint32(k.Nodes[x.B].Imm * cb.Imm)))}
				changed = true
			}
		case OpDiv:
			if k.isConst(b, 1) {
				to(i, a)
			} else if k.isConst(a, 0) {
				to(i, a)
			} else if x, ok := k.multipleOf(a, b); ok {
				to(i, x)
			} else if m := k.Nodes[b]; m.Op == OpConst && m.Imm > 0 && nd.Type == ir.U32 && k.sameQuotient(a, m.Imm) >= 0 {
				k.Nodes[i].A = k.sameQuotient(a, m.Imm)
				changed = true
			} else if n, ok := k.powerOfTwo(b); ok && nd.Type == ir.U32 {
				// An unsigned quotient by 2^n is a shift by n.
				k.Nodes[i] = Node{Op: OpShr, Type: ir.U32, A: a, B: k.u32(n)}
				changed = true
			}
		case OpBitcast:
			if x := k.Nodes[a]; nd.Type == ir.F32 && x.Op == OpLoad && x.Type == ir.U32 && k.uses(a) == 1 && k.Bufs[x.Buf].Operand.Kind == OperandTable {
				x.Type = ir.F32
				if nd.Hint > 0 {
					x.Hint = nd.Hint
				}
				k.Nodes[i] = x
				changed = true
			} else if x.Type == nd.Type {
				to(i, a)
			} else if nd.Type != ir.F32 && x.Type != ir.F32 && (x.Op == OpConst || x.Op == OpLanes) {
				x.Type = nd.Type
				k.Nodes[i] = x
				changed = true
			}
		case OpAnd:
			if k.isConst(a, 0) || k.isConst(b, 0) {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type}
				changed = true
			} else if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(uint32(ca.Imm) & uint32(cb.Imm))}
				changed = true
			} else if c, ok := k.lowBits(a, b); ok && nd.Type == ir.U32 {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: c}
				changed = true
			} else if x, ok := k.beside(a, b); ok && nd.Type == ir.U32 {
				// (x + y) & (2^n - 1), y a multiple of 2^n, is x's low bits.
				k.Nodes[i].A = x
				changed = true
			} else if x, m, ok := k.maskOfMask(a, b); ok && nd.Type == ir.U32 {
				k.Nodes[i] = Node{Op: OpAnd, Type: ir.U32, A: x, B: k.u32(int(m))}
				changed = true
			}
		case OpShl:
			if k.isConst(b, 0) && nd.Type == ir.U32 {
				to(i, a)
			} else if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst && cb.Imm >= 0 && cb.Imm < 32 {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(uint32(ca.Imm) << cb.Imm)}
				changed = true
			} else if x := k.Nodes[a]; x.Op == OpShl && nd.Type == ir.U32 && x.Type == ir.U32 && k.Nodes[x.B].Op == OpConst && cb.Op == OpConst && k.Nodes[x.B].Imm >= 0 && cb.Imm >= 0 && k.Nodes[x.B].Imm+cb.Imm < 32 {
				k.Nodes[i] = Node{Op: OpShl, Type: nd.Type, A: x.A, B: k.u32(int(k.Nodes[x.B].Imm + cb.Imm))}
				changed = true
			} else if sh, m, ok := k.maskedShr(a); ok && nd.Type == ir.U32 && cb.Op == OpConst && cb.Imm > 0 && cb.Imm < 32 &&
				k.uses(a) == 1 && (k.uses(sh) == 1 || k.Nodes[k.Nodes[sh].B].Imm == cb.Imm) {
				// ((x >> c1) & m) << c2 is x shifted by c1 - c2 under m << c2,
				// one op fewer where nothing else reads the masked shift.
				x, c1, c2 := k.Nodes[sh].A, k.Nodes[k.Nodes[sh].B].Imm, cb.Imm
				v := x
				switch {
				case c1 > c2:
					v = k.bin(OpShr, ir.U32, x, k.u32(int(c1-c2)))
				case c2 > c1:
					v = k.bin(OpShl, ir.U32, x, k.u32(int(c2-c1)))
				}
				k.Nodes[i] = Node{Op: OpAnd, Type: ir.U32, A: v, B: k.u32(int(m & (math.MaxUint32 >> c1) << c2))}
				changed = true
			}
		case OpShr:
			if k.isConst(b, 0) && nd.Type == ir.U32 {
				to(i, a)
			} else if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst && cb.Imm >= 0 && cb.Imm < 32 {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(uint32(ca.Imm) >> cb.Imm)}
				changed = true
			} else if x := k.Nodes[a]; x.Op == OpShr && k.Nodes[x.B].Op == OpConst && k.Nodes[b].Op == OpConst {
				k.Nodes[i] = Node{Op: OpShr, Type: nd.Type, A: x.A, B: k.u32(int(k.Nodes[x.B].Imm + k.Nodes[b].Imm))}
				changed = true
			} else if n := k.Nodes[b]; n.Op == OpConst && nd.Type == ir.U32 && n.Imm > 0 && n.Imm < 32 {
				// (x*2^n + c) >> n is x where c is below 2^n, as the quotient
				// is.
				if x, ok := k.multipleOfImm(a, 1<<n.Imm); ok {
					to(i, x)
				} else if y := k.sameQuotient(a, 1<<n.Imm); y >= 0 {
					k.Nodes[i].A = y
					changed = true
				} else if x := k.Nodes[a]; x.Op == OpMul && x.Type == ir.U32 && k.Nodes[x.B].Op == OpConst && k.Nodes[x.B].Imm%(1<<n.Imm) == 0 {
					// (x*c) >> n, c a multiple of 2^n, is x*(c >> n).
					k.Nodes[i] = Node{Op: OpMul, Type: ir.U32, A: x.A, B: k.u32(int(k.Nodes[x.B].Imm >> n.Imm))}
					changed = true
				} else if x, p, c, ok := k.shiftedAddend(a, n.Imm); ok {
					// (x + p*c) >> n, c a multiple of 2^n, is (x >> n) + p*(c >> n).
					q := k.bin(OpShr, ir.U32, x, b)
					r := k.bin(OpMul, ir.U32, p, k.u32(int(c>>n.Imm)))
					k.Nodes[i] = Node{Op: OpAdd, Type: ir.U32, A: q, B: r}
					changed = true
				}
			}
		case OpRem:
			if k.isConst(b, 1) || k.isConst(a, 0) {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type}
				changed = true
			} else if n, ok := k.powerOfTwo(b); ok && nd.Type == ir.U32 {
				// An unsigned remainder by 2^n is its low n bits.
				k.Nodes[i] = Node{Op: OpAnd, Type: ir.U32, A: a, B: k.u32(1<<n - 1)}
				changed = true
			}
		case OpXor, OpOr:
			if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst && nd.Type == ir.U32 {
				v := uint32(ca.Imm) ^ uint32(cb.Imm)
				if nd.Op == OpOr {
					v = uint32(ca.Imm) | uint32(cb.Imm)
				}
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(v)}
				changed = true
			}
		case OpLess:
			if it := k.Nodes[a]; it.Op == OpIter && k.countOf(b) == it.At || k.belowEnd(a, b) {
				k.Nodes[i] = Node{Op: OpConst, Type: ir.Pred, Imm: 1}
				changed = true
			} else if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst && ca.Type == cb.Type && (ca.Type == ir.U32 || ca.Type == ir.I32) {
				// Two words known here: a grid of one row's bounds.
				v := int64(0)
				if ca.Type == ir.I32 && int32(ca.Imm) < int32(cb.Imm) || ca.Type == ir.U32 && uint32(ca.Imm) < uint32(cb.Imm) {
					v = 1
				}
				k.Nodes[i] = Node{Op: OpConst, Type: ir.Pred, Imm: v}
				changed = true
			}
		case OpSelect:
			if c := k.Nodes[a]; c.Op == OpConst && c.Type == ir.Pred {
				if c.Imm != 0 {
					to(i, b)
				} else {
					to(i, nd.C)
				}
			}
		case OpMax:
			if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst && nd.Type == ir.U32 {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(max(uint32(ca.Imm), uint32(cb.Imm)))}
				changed = true
			} else if x := k.Nodes[a]; x.Op == OpAdd && x.A == b && k.Nodes[x.B].Op == OpIter {
				to(i, a)
			}
		case OpMin:
			if ca, cb := k.Nodes[a], k.Nodes[b]; ca.Op == OpConst && cb.Op == OpConst && nd.Type == ir.U32 {
				k.Nodes[i] = Node{Op: OpConst, Type: nd.Type, Imm: int64(min(uint32(ca.Imm), uint32(cb.Imm)))}
				changed = true
			} else if k.insideRange(a, b) {
				to(i, a)
			}
		}
	}
	return changed
}

// insideRange reports whether node pos, a range's first plus an iteration
// of a loop counting end less first, is at most node last, max(end, 1) - 1.
func (k *Kernel) insideRange(pos, last int) bool {
	p := k.Nodes[pos]
	if p.Op != OpAdd || k.Nodes[p.B].Op != OpIter {
		return false
	}
	l := k.Loops[k.Nodes[p.B].At]
	if l.Count == 0 {
		return false
	}
	cnt := k.Nodes[l.Count-1]
	if cnt.Op != OpSub || cnt.B != p.A {
		return false
	}
	ls := k.Nodes[last]
	if ls.Op != OpSub || !k.isConst(ls.B, 1) {
		return false
	}
	mx := k.Nodes[ls.A]
	return mx.Op == OpMax && mx.A == cnt.A && k.isConst(mx.B, 1)
}

// dropUnitLoops removes each loop of one static trip that carries no value:
// its iteration is 0, what ran in it runs in its parent.
func (k *Kernel) dropUnitLoops() bool {
	for c, l := range k.Loops {
		if !l.once() || l.Range || len(k.foldsOf(c)) > 0 || l.Lanes > 0 {
			continue
		}
		zero := k.u32(0)
		for i := range k.Nodes {
			if k.Nodes[i].Op == OpIter && k.Nodes[i].At == c {
				k.redirectAll(i, zero)
			}
		}
		k.removeLoop(c)
		return true
	}
	return false
}

// removeLoop deletes loop c: its stores and inner loops move to its parent,
// later loops' indices close up, and the loops that took trips of it take
// them of the loop c took its own of, or else of the first of them.
func (k *Kernel) removeLoop(c int) {
	parent := k.Loops[c].Parent
	if parent > c {
		parent--
	}
	re := func(x int) int {
		switch {
		case x == c && parent > c:
			return parent - 1
		case x == c:
			return parent
		case x > c:
			return x - 1
		}
		return x
	}
	heir := k.Loops[c].Of - 1
	if heir < 0 {
		heir = slices.IndexFunc(k.Loops, func(l Loop) bool { return l.Of == c+1 })
	}
	for i := range k.Loops {
		k.Loops[i].Parent = re(k.Loops[i].Parent)
		if of := k.Loops[i].Of; of > 0 {
			if of-1 == c {
				k.Loops[i].Of = 0
				if heir >= 0 && heir != i {
					k.Loops[i].Of = re(heir) + 1
				}
			} else {
				k.Loops[i].Of = re(of-1) + 1
			}
		}
	}
	k.Loops = append(k.Loops[:c:c], k.Loops[c+1:]...)
	for i := range k.Nodes {
		switch nd := &k.Nodes[i]; {
		case nd.Op == OpIter || nd.Op == OpFold:
			nd.At = re(nd.At)
		case (nd.Op == OpLoad || nd.Op == OpTileLoad) && nd.At > 0:
			nd.At = re(nd.At-1) + 1
		}
	}
	for i := range k.Stores {
		k.Stores[i].At = re(k.Stores[i].At)
	}
	if p := k.Positions; p != nil && p.Loop >= 0 {
		q := *p
		q.Loop = re(p.Loop)
		k.Positions = &q
	}
	var seq []Entry
	for _, e := range k.Seq {
		if (e.Kind == EntryLoop || e.Kind == EntryEnd) && e.I == c {
			continue
		}
		if e.Kind == EntryLoop || e.Kind == EntryEnd {
			e.I = re(e.I)
		}
		seq = append(seq, e)
	}
	if k.Seq != nil {
		k.Seq = seq
	}
}

// dropEmptyLoops removes each loop of no static trips and nothing inside
// it: what it carries is where it started, what it stores is never stored.
func (k *Kernel) dropEmptyLoops() bool {
	for c, l := range k.Loops {
		if l.Trip != 0 || l.Count != 0 || len(k.innerLoops(c)) > 0 {
			continue
		}
		for _, f := range k.foldsOf(c) {
			k.redirectAll(f, k.Nodes[f].B)
		}
		var keep []Store
		for _, s := range k.Stores {
			if s.At != c {
				keep = append(keep, s)
			}
		}
		k.Stores = keep
		for i := range k.Nodes {
			if k.Nodes[i].Op == OpIter && k.Nodes[i].At == c {
				k.Nodes[i] = Node{Op: OpConst, Type: ir.U32}
			}
			if k.Nodes[i].Op == OpFold && k.Nodes[i].At == c {
				k.Nodes[i] = Node{Op: OpConst, Type: k.Nodes[i].Type}
			}
		}
		k.removeLoop(c)
		return true
	}
	return false
}

// sameQuotient is y where node a is y + c, y a multiple of a constant g
// that divides m and c a constant below g: no multiple of m lies past y up
// to y + c, so a / m is y / m; -1 where a is not.
func (k *Kernel) sameQuotient(a int, m int64) int {
	nd := k.Nodes[a]
	if nd.Op != OpAdd {
		return -1
	}
	c := k.Nodes[nd.B]
	if g := k.factor(nd.A); c.Op != OpConst || c.Imm <= 0 || g <= c.Imm || m%g != 0 {
		return -1
	}
	return nd.A
}

// factor is a constant that node i's integer is a known multiple of: a
// product's constant, 2^n for a shift left by n; 1 where none is known.
func (k *Kernel) factor(i int) int64 {
	nd := k.Nodes[i]
	switch nd.Op {
	case OpMul:
		for _, c := range []int{nd.A, nd.B} {
			if x := k.Nodes[c]; x.Op == OpConst && x.Imm > 0 {
				return x.Imm
			}
		}
	case OpShl:
		if x := k.Nodes[nd.B]; x.Op == OpConst && x.Imm > 0 && x.Imm < 32 {
			return 1 << x.Imm
		}
	}
	return 1
}

// lowBits is node a's bits under node b's mask 2^n - 1 where they are a
// constant: a a known multiple of 2^n, or one plus a constant, whose low
// n bits are the constant's.
func (k *Kernel) lowBits(a, b int) (int64, bool) {
	mb := k.Nodes[b]
	if mb.Op != OpConst || mb.Imm <= 0 || mb.Imm&(mb.Imm+1) != 0 {
		return 0, false
	}
	m := mb.Imm + 1
	if k.factor(a)%m == 0 {
		return 0, true
	}
	nd := k.Nodes[a]
	if c := k.Nodes[nd.B]; nd.Op == OpAdd && c.Op == OpConst && k.factor(nd.A)%m == 0 {
		return int64(uint32(c.Imm) & uint32(mb.Imm)), true
	}
	return 0, false
}

// maskOfMask is x and c1 & c2 where nodes a and b are x & c1 and c2, in
// either order, x & c1 read nowhere else: one mask where there were two,
// and no value kept beside it.
func (k *Kernel) maskOfMask(a, b int) (int, uint32, bool) {
	for _, p := range [2][2]int{{a, b}, {b, a}} {
		in, c := k.Nodes[p[0]], k.Nodes[p[1]]
		if in.Op != OpAnd || in.Type != ir.U32 || c.Op != OpConst || k.uses(p[0]) != 1 {
			continue
		}
		for _, q := range [2][2]int{{in.A, in.B}, {in.B, in.A}} {
			if m := k.Nodes[q[1]]; m.Op == OpConst {
				return q[0], uint32(m.Imm) & uint32(c.Imm), true
			}
		}
	}
	return 0, 0, false
}

// beside is x where node a is x + y and y a known multiple of 2^n, node
// b's constant 2^n - 1: a's low n bits are x's.
func (k *Kernel) beside(a, b int) (int, bool) {
	mb, nd := k.Nodes[b], k.Nodes[a]
	if mb.Op != OpConst || mb.Imm <= 0 || mb.Imm&(mb.Imm+1) != 0 || nd.Op != OpAdd || nd.Type != ir.U32 {
		return 0, false
	}
	m := mb.Imm + 1
	switch {
	case k.factor(nd.B)%m == 0:
		return nd.A, true
	case k.factor(nd.A)%m == 0:
		return nd.B, true
	}
	return 0, false
}

// shiftedAddend is x, p and c where node a is x + p*c, c a constant
// multiple of 2^n and x no constant: the addend a shift by n divides
// exactly.
func (k *Kernel) shiftedAddend(a int, n int64) (x, p int, c int64, ok bool) {
	nd := k.Nodes[a]
	if nd.Op != OpAdd || nd.Type != ir.U32 {
		return 0, 0, 0, false
	}
	for _, s := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
		y := k.Nodes[s[1]]
		if y.Op != OpMul || k.Nodes[s[0]].Op == OpConst {
			continue
		}
		for _, f := range [2][2]int{{y.A, y.B}, {y.B, y.A}} {
			if cn := k.Nodes[f[1]]; cn.Op == OpConst && cn.Imm > 0 && cn.Imm%(1<<n) == 0 {
				return s[0], f[0], cn.Imm, true
			}
		}
	}
	return 0, 0, 0, false
}

// multipleOf is x where node a is x*m + j, m node b's constant and j a
// constant below it: what a divided by m is.
func (k *Kernel) multipleOf(a, b int) (int, bool) {
	mb := k.Nodes[b]
	if mb.Op != OpConst || mb.Imm <= 0 {
		return 0, false
	}
	return k.multipleOfImm(a, mb.Imm)
}

// multipleOfImm is multipleOf by the integer m.
func (k *Kernel) multipleOfImm(a int, m int64) (int, bool) {
	nd := k.Nodes[a]
	j := int64(0)
	if nd.Op == OpAdd {
		if c := k.Nodes[nd.B]; c.Op == OpConst && c.Imm >= 0 && c.Imm < m {
			j, nd = c.Imm, k.Nodes[nd.A]
		}
	}
	if nd.Op == OpMul && k.isConst(nd.B, m) && j < m {
		return nd.A, true
	}
	return 0, false
}

// belowEnd reports whether node pos, a range's first plus an iteration of
// a loop counting end less first, is below node end.
func (k *Kernel) belowEnd(pos, end int) bool {
	p := k.Nodes[pos]
	if p.Op != OpAdd || k.Nodes[p.B].Op != OpIter {
		return false
	}
	l := k.Loops[k.Nodes[p.B].At]
	if l.Count == 0 {
		return false
	}
	cnt := k.Nodes[l.Count-1]
	return cnt.Op == OpSub && cnt.A == end && cnt.B == p.A
}

// maskedShr is node a as (x >> c) & m, c and m constants: the shift's node
// and m.
func (k *Kernel) maskedShr(a int) (int, uint32, bool) {
	nd := k.Nodes[a]
	if nd.Op != OpAnd || nd.Type != ir.U32 {
		return 0, 0, false
	}
	for _, p := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
		sh, c := k.Nodes[p[0]], k.Nodes[p[1]]
		if sh.Op == OpShr && sh.Type == ir.U32 && c.Op == OpConst && k.Nodes[sh.B].Op == OpConst && k.Nodes[sh.B].Imm > 0 && k.Nodes[sh.B].Imm < 32 {
			return p[0], uint32(c.Imm), true
		}
	}
	return 0, 0, false
}
