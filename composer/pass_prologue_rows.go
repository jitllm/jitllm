package composer

import (
	"github.com/jitllm/jitllm/composer/ir"
)

// rowSlice is the rows of a form's capacity each workgroup of consumer c
// reads of what producer pr writes, where both are of that capacity: c's
// leading coordinate holds t rows (Kernel.Capacity), pr's leading axis
// whole rows -- a workgroup a row, or its threads in rows -- and every
// output of pr that c reads lies row after row, the same words a row. 0
// where they are not: pr runs whole in each workgroup of c, or apart.
func rowSlice(pr, c *Kernel) int {
	R := c.Capacity
	if R <= 1 || pr.Capacity != R || !c.Work || len(c.Space) < 2 || c.Space[0] <= 0 || R%c.Space[0] != 0 {
		return 0
	}
	if pr.Work {
		if len(pr.Space) != 1 || pr.Space[0] != R {
			return 0
		}
	} else if len(pr.Space) == 0 || pr.Elements()%R != 0 || pr.Space[0]%R != 0 && len(pr.Space) > 1 {
		return 0
	}
	for _, b := range pr.Bufs {
		if b.Kind != BufOut || !readsOperand(c, b.Operand) {
			continue
		}
		if b.Operand.Out || b.bytes()%int64(R) != 0 || b.bytes()/int64(R)%int64(ElemBytes(b)) != 0 || b.Shape != nil && b.Shape[0] != R {
			return 0
		}
	}
	return R / c.Space[0]
}

// liveTiles is the leading coordinates of c a call launches at most: those
// of the most rows its band runs (Device.SplitRows), t rows a coordinate.
func liveTiles(c *Kernel, t int, d Device) int {
	if d.SplitRows <= 0 || d.SplitRows >= c.Capacity {
		return c.Space[0]
	}
	return min((d.SplitRows+t-1)/t, c.Space[0])
}

// rowStride is the elements of buffer b one row of a capacity of R rows
// holds.
func rowStride(b Buf, R int) int { return int(b.bytes() / int64(R) / int64(ElemBytes(b))) }

// interval is the values [lo, hi] a u32 node takes over a domain.
type interval struct{ lo, hi uint32 }

// sliceDomain is the part of a kernel's domain intervalOf bounds a node over:
// each coordinate's values, the thread's, and the call's rows; each loop's
// iteration is its whole trip.
type sliceDomain struct {
	coord        []interval
	thread, rows interval
}

// intervalOf bounds node i of k over d by interval arithmetic: true and the
// least and most it takes, or false where no bound holds -- an operand that
// is not a constant, a coordinate, the thread, a loop's iteration over a
// stated trip, the call's rows or arithmetic on them, or arithmetic that
// can wrap.
func (k *Kernel) intervalOf(i int, d *sliceDomain, memo map[int]interval) (interval, bool) {
	if v, ok := memo[i]; ok {
		return v, true
	}
	nd := k.Nodes[i]
	var v interval
	switch nd.Op {
	case OpConst:
		v = interval{uint32(nd.Imm), uint32(nd.Imm)}
	case OpCoord:
		if nd.A >= len(d.coord) {
			return interval{}, false
		}
		v = d.coord[nd.A]
	case OpThread:
		v = d.thread
	case OpIter:
		// A loop with a count runs its count's value times, capped or
		// not; a spread loop's iteration is its thread plus its trips
		// times the group, up to the group's last thread on its last trip.
		if nd.At < 0 || nd.At >= len(k.Loops) {
			return interval{}, false
		}
		l := k.Loops[nd.At]
		switch {
		case l.Count > 0:
			n, ok := k.intervalOf(l.Count-1, d, memo)
			if !ok {
				return interval{}, false
			}
			v = interval{0, max(n.hi, 1) - 1}
			if l.Capped && l.Trip > 0 {
				v.hi = min(v.hi, uint32(l.Trip-1))
			}
		case l.Trip <= 0:
			return interval{}, false
		case l.Spread && k.Group > 0:
			v = interval{0, uint32((l.Trip+k.Group-1)/k.Group*k.Group - 1)}
		default:
			v = interval{0, uint32(l.Trip - 1)}
		}
	case OpLoad:
		if k.Bufs[nd.Buf].Operand != TableCall.op() {
			return interval{}, false
		}
		v = d.rows
	case OpSelect:
		p, ok := k.intervalOf(nd.A, d, memo)
		if !ok {
			return interval{}, false
		}
		b, okb := k.intervalOf(nd.B, d, memo)
		c, okc := k.intervalOf(nd.C, d, memo)
		switch {
		case p.lo > 0 && okb:
			v = b
		case p.hi == 0 && okc:
			v = c
		case p.lo == 0 && p.hi > 0 && okb && okc:
			v = interval{min(b.lo, c.lo), max(b.hi, c.hi)}
		default:
			return interval{}, false
		}
	default:
		a, ok := k.intervalOf(nd.A, d, memo)
		if !ok {
			return interval{}, false
		}
		b, ok := k.intervalOf(nd.B, d, memo)
		if !ok {
			return interval{}, false
		}
		if v, ok = intervalOp(nd.Op, a, b); !ok {
			return interval{}, false
		}
	}
	memo[i] = v
	return v, true
}

// intervalOp is op's values over operands in a and b, false where it can wrap
// or op is not one intervalOf follows.
func intervalOp(op Op, a, b interval) (interval, bool) {
	fits := func(lo, hi uint64) (interval, bool) {
		if hi > 1<<32-1 {
			return interval{}, false
		}
		return interval{uint32(lo), uint32(hi)}, true
	}
	exact := a.lo == a.hi && b.lo == b.hi
	switch op {
	case OpAdd:
		return fits(uint64(a.lo)+uint64(b.lo), uint64(a.hi)+uint64(b.hi))
	case OpSub:
		if a.lo < b.hi {
			return interval{}, false
		}
		return interval{a.lo - b.hi, a.hi - b.lo}, true
	case OpMul:
		return fits(uint64(a.lo)*uint64(b.lo), uint64(a.hi)*uint64(b.hi))
	case OpDiv:
		if b.lo == 0 {
			return interval{}, false
		}
		return interval{a.lo / b.hi, a.hi / b.lo}, true
	case OpRem:
		switch {
		case b.lo == 0:
			return interval{}, false
		case b.lo == b.hi && a.lo/b.lo == a.hi/b.lo:
			return interval{a.lo % b.lo, a.hi % b.lo}, true
		}
		return interval{0, min(a.hi, b.hi-1)}, true
	case OpMin:
		return interval{min(a.lo, b.lo), min(a.hi, b.hi)}, true
	case OpMax:
		return interval{max(a.lo, b.lo), max(a.hi, b.hi)}, true
	case OpShl:
		if b.hi > 31 {
			return interval{}, false
		}
		return fits(uint64(a.lo)<<b.lo, uint64(a.hi)<<b.hi)
	case OpShr:
		if b.hi > 31 {
			return interval{}, false
		}
		return interval{a.lo >> b.hi, a.hi >> b.lo}, true
	case OpAnd:
		if exact {
			return interval{a.lo & b.lo, a.lo & b.lo}, true
		}
		return interval{0, min(a.hi, b.hi)}, true
	case OpOr, OpXor:
		if exact {
			if op == OpOr {
				return interval{a.lo | b.lo, a.lo | b.lo}, true
			}
			return interval{a.lo ^ b.lo, a.lo ^ b.lo}, true
		}
		m := max(a.hi, b.hi)
		m |= m >> 1
		m |= m >> 2
		m |= m >> 4
		m |= m >> 8
		m |= m >> 16
		return interval{0, m}, true
	case OpLess:
		switch {
		case a.hi < b.lo:
			return interval{1, 1}, true
		case a.lo >= b.hi:
			return interval{0, 0}, true
		}
		return interval{0, 1}, true
	}
	return interval{}, false
}

// guardedAt narrows memo by the guards of the loops holding loop at: a loop
// whose count is select(x < c, n, 0) runs only where x is below c, so
// within it x's interval is cut at c-1. False where a guard's x cannot
// reach below its c: nothing in the loop runs.
func (k *Kernel) guardedAt(at int, d *sliceDomain, memo map[int]interval) bool {
	for l := at; l >= 0 && l < len(k.Loops); l = k.Loops[l].Parent {
		if k.Loops[l].Count <= 0 {
			continue
		}
		sel := k.Nodes[k.Loops[l].Count-1]
		if sel.Op != OpSelect || k.Nodes[sel.C].Op != OpConst || k.Nodes[sel.C].Imm != 0 {
			continue
		}
		less := k.Nodes[sel.A]
		if less.Op != OpLess || k.Nodes[less.B].Op != OpConst {
			continue
		}
		v, ok := k.intervalOf(less.A, d, memo)
		if !ok {
			continue
		}
		c := uint32(k.Nodes[less.B].Imm)
		if c == 0 || v.lo >= c {
			return false
		}
		v.hi = min(v.hi, c-1)
		memo[less.A] = v
	}
	return true
}

// slicedRows reports whether, over every coordinate, thread and loop
// iteration, each store of pr to an output c reads lands in its element's
// own row, and each load of c of one lands in the t rows its leading
// coordinate holds, whatever rows the call states: the workgroup array of
// t rows holds all c reads. The bound is proved by interval arithmetic
// (intervalOf), a row or a tile at a time; where it cannot be, the pair is not
// sliced.
func slicedRows(pr, c *Kernel, t int) bool {
	R := c.Capacity
	stride := map[Operand]int{}
	for _, b := range pr.Bufs {
		if b.Kind == BufOut && readsOperand(c, b.Operand) {
			stride[b.Operand] = rowStride(b, R)
		}
	}
	// reach is the rows [lo, hi) an access of buffer b whose index spans
	// ix addresses: ix itself where it is the row coordinate (Ax[0]).
	reach := func(k *Kernel, b int, flat bool, ix interval) (lo, hi uint32) {
		if ix.lo > ix.hi {
			return 0, 0
		}
		if !flat {
			return ix.lo, ix.hi + 1
		}
		s := uint32(stride[k.Bufs[b].Operand])
		return ix.lo / s, ix.hi/s + 1
	}
	index := func(k *Kernel, at, A int, imm int64, ax []int, d *sliceDomain) (interval, bool, bool) {
		memo := map[int]interval{}
		if !k.guardedAt(at, d, memo) {
			return interval{1, 0}, true, true
		}
		if ax != nil {
			v, ok := k.intervalOf(ax[0], d, memo)
			return v, false, ok
		}
		v, ok := k.intervalOf(A, d, memo)
		if !ok {
			return interval{}, true, false
		}
		v, ok = intervalOp(OpAdd, v, interval{uint32(imm), uint32(imm)})
		return v, true, ok
	}
	domain := func(k *Kernel, rows interval) *sliceDomain {
		d := &sliceDomain{coord: make([]interval, len(k.Space)), rows: rows}
		for a, x := range k.Space {
			d.coord[a] = interval{0, uint32(x - 1)}
		}
		if k.Group > 0 {
			d.thread = interval{0, uint32(k.Group - 1)}
		}
		return d
	}
	// The producer, a row at a time: a workgroup a row, or the elements of
	// threads in rows, its leading axis the row's share of it.
	q := 1
	if !pr.Work {
		q = pr.Space[0] / R
	}
	for row := range R {
		d := domain(pr, interval{uint32(R), uint32(R)})
		d.coord[0] = interval{uint32(row * q), uint32(row*q + q - 1)}
		for _, st := range pr.Stores {
			if st.Barrier || st.Run {
				continue
			}
			if _, ok := stride[pr.Bufs[st.Buf].Operand]; !ok {
				continue
			}
			ix, flat, ok := index(pr, st.At, st.Ix, 0, st.Ax, d)
			if !ok {
				return false
			}
			if lo, hi := reach(pr, st.Buf, flat, ix); hi > lo && (lo != uint32(row) || hi != uint32(row+1)) {
				return false
			}
		}
	}
	// The consumer, a tile at a time, at every call whose rows reach into
	// the tile.
	for tile := range c.Space[0] {
		first := uint32(tile * t)
		d := domain(c, interval{min(first+1, uint32(R)), uint32(R)})
		d.coord[0] = interval{uint32(tile), uint32(tile)}
		for _, nd := range c.Nodes {
			if nd.Op != OpLoad {
				continue
			}
			if _, ok := stride[c.Bufs[nd.Buf].Operand]; !ok {
				continue
			}
			ix, flat, ok := index(c, -1, nd.A, nd.Imm, nd.Ax, d)
			if !ok {
				return false
			}
			if lo, hi := reach(c, nd.Buf, flat, ix); hi > lo && (lo < first || hi > first+uint32(t)) {
				return false
			}
		}
	}
	return true
}

// sliceBase is the node of the first row of k's leading coordinate, t rows
// a coordinate.
func (k *Kernel) sliceBase(t int) int {
	return k.bin(OpMul, ir.U32, k.add(Node{Op: OpCoord, Type: ir.U32}), k.u32(t))
}
