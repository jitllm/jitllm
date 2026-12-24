package composer

import (
	"strconv"

	"github.com/jitllm/jitllm/composer/ir"
)

// vecLoad is a load the lowering reads with three others in one access
// (ir.OpLoadV): its group and its lane.
type vecLoad struct {
	group *vecGroup
	lane  int
}

// vecGroup is one access's n loads by lane and every other load of one of
// their words; a group of loads at coordinates reads at its loads'
// coordinates with the last one base, past them by off.
type vecGroup struct {
	loads [4]int
	n     int
	dups  [][2]int
	base  int
	off   int64
}

// vectorGroups finds, on a device that reads four consecutive words of a
// buffer in one access (Device.VectorLoads), the 32-bit loads of a scratch
// buffer or a history pool at one index and the four offsets of an aligned
// run of four: one sixteen-byte access reads them. A scratch buffer and a
// history pool are each an allocation of its own, never bound at an offset
// (Binding), so an index a multiple of four is aligned to sixteen bytes.
// Indices equal by their structure are one index: a load carried a trip
// ahead (Prefetch) is a copy of its index.
func (e *lowerer) vectorGroups() {
	n := e.n
	canon := map[int]int{}
	ids := map[[8]int64]int{}
	var id func(i int) int
	id = func(i int) int {
		if v, ok := canon[i]; ok {
			return v
		}
		nd := n.Nodes[i]
		key := [8]int64{int64(nd.Op), int64(nd.Type), nd.Imm, int64(nd.At), int64(nd.Buf), -1, -1, -1}
		if nd.Op == OpFold || nd.Ax != nil || nd.Tile != nil {
			key[5] = int64(i)
		} else {
			for j := range operandLen(&nd) {
				key[5+j] = int64(id(operand(&nd, j)))
			}
		}
		v, ok := ids[key]
		if !ok {
			v = len(ids)
			ids[key] = v
		}
		canon[i] = v
		return v
	}
	type at struct {
		buf, ix, n int
		lead       string
		base       int64
		typ        ir.Type
	}
	groups := map[at]*vecGroup{}
	have := map[at]int{}
	written := map[int]bool{}
	for _, st := range n.Stores {
		written[st.Buf] = true
	}
	for i, nd := range n.Nodes {
		if nd.Op != OpLoad || nd.Imm < 0 || nd.Type != ir.U32 && nd.Type != ir.F32 && nd.Type != ir.I32 {
			continue
		}
		bf := n.Bufs[nd.Buf]
		if bf.Kind != BufShared && bf.Operand.Kind != OperandScratch && !bf.Operand.pool() {
			continue
		}
		ix, off, lead, base := nd.A, nd.Imm, "", -1
		if nd.Ax != nil {
			// Rows of whole runs of four before the last coordinate: the
			// flat index is aligned where the last coordinate is.
			sh := bf.Shape
			if written[nd.Buf] || len(nd.Ax) != len(sh) || sh[len(sh)-1]%4 != 0 {
				continue
			}
			ix = nd.Ax[len(nd.Ax)-1]
			if x, c, ok := n.addConst(ix); ok && c < 1<<30 {
				ix, off = x, off+int64(c)
			}
			for _, a := range nd.Ax[:len(nd.Ax)-1] {
				lead += strconv.Itoa(id(a)) + ","
			}
			base = ix
		}
		// A history pool's index aligned to two words alone reads its
		// pairs as one access each.
		w := 4
		if !n.alignedTo(ix, 4) {
			if !bf.Operand.pool() || !n.alignedTo(ix, 2) {
				continue
			}
			w = 2
		}
		k := at{nd.Buf, id(ix), w, lead, off &^ int64(w-1), nd.Type}
		g := groups[k]
		if g == nil {
			g = &vecGroup{loads: [4]int{-1, -1, -1, -1}, n: w, base: base, off: k.base}
			groups[k] = g
		}
		if g.loads[off-k.base] < 0 {
			g.loads[off-k.base] = i
			have[k] |= 1 << (off - k.base)
		} else if !written[nd.Buf] {
			g.dups = append(g.dups, [2]int{i, int(off - k.base)})
		}
	}
	e.storeGroups(id)
	for k, g := range groups {
		if have[k] != 1<<k.n-1 {
			continue
		}
		if e.vec == nil {
			e.vec = map[int]vecLoad{}
		}
		for lane, i := range g.loads[:g.n] {
			e.vec[i] = vecLoad{group: g, lane: lane}
		}
		for _, d := range g.dups {
			e.vec[d[0]] = vecLoad{group: g, lane: d[1]}
		}
	}
}

// storeGroups finds runs of four consecutive stores to a workgroup array at
// an aligned index and the three words after it: one 16-byte access.
func (e *lowerer) storeGroups(id func(int) int) {
	n := e.n
	split := func(i int) (int, int64) {
		var off int64
		for {
			nd := n.Nodes[i]
			if nd.Op != OpAdd || nd.Type != ir.U32 {
				return i, off
			}
			if c := n.Nodes[nd.B]; c.Op == OpConst {
				off, i = off+c.Imm, nd.A
				continue
			}
			if c := n.Nodes[nd.A]; c.Op == OpConst {
				off, i = off+c.Imm, nd.B
				continue
			}
			return i, off
		}
	}
	for si := 0; si+3 < len(n.Stores); si++ {
		st := n.Stores[si]
		if st.Barrier || st.Run || st.Tile || st.Ax != nil || n.Bufs[st.Buf].Kind != BufShared {
			continue
		}
		base, off := split(st.Ix)
		if off != 0 || !n.alignedTo(base, 4) {
			continue
		}
		run := [4]int{si}
		for j := 1; j < 4; j++ {
			o := n.Stores[si+j]
			b, f := split(o.Ix)
			if o.Barrier || o.Run || o.Tile || o.Ax != nil || o.Buf != st.Buf || o.At != st.At || f != int64(j) || id(b) != id(base) {
				run[0] = -1
				break
			}
			run[j] = si + j
		}
		if run[0] < 0 {
			continue
		}
		if e.vecStore == nil {
			e.vecStore = map[int][4]int{}
		}
		e.vecStore[si] = run
		si += 3
	}
}

// loadVector reads load i's group in one access and holds each lane's
// value; it is i's.
func (e *lowerer) loadVector(i int, v vecLoad) ir.Value {
	g := v.group
	nd := e.n.Nodes[g.loads[0]]
	var lanes []ir.Value
	if nd.Ax != nil {
		ax := append(append([]int(nil), nd.Ax[:len(nd.Ax)-1]...), g.base)
		lanes = e.b.LoadV(nd.Type, e.params[nd.Buf], e.flatten(nd.Buf, ax), g.off, g.n)
	} else {
		lanes = e.b.LoadV(nd.Type, e.params[nd.Buf], e.get(nd.A), g.off, g.n)
	}
	for lane, j := range g.loads[:g.n] {
		e.val[j] = lanes[lane]
	}
	for _, d := range g.dups {
		e.val[d[0]] = lanes[d[1]]
	}
	return lanes[v.lane]
}

// alignedTo reports whether node i is a multiple of m, a power of two, by
// its structure: divisibleBy, and a shift right by s of a multiple of m<<s.
func (n *Kernel) alignedTo(i int, m uint32) bool {
	nd := n.Nodes[i]
	if nd.Type != ir.U32 {
		return false
	}
	switch nd.Op {
	case OpAdd:
		return n.alignedTo(nd.A, m) && n.alignedTo(nd.B, m)
	case OpMul, OpAnd:
		return n.alignedTo(nd.A, m) || n.alignedTo(nd.B, m)
	case OpShr:
		if s := n.Nodes[nd.B]; s.Op == OpConst && s.Imm >= 0 && s.Imm < 32 && uint64(m)<<uint64(s.Imm) < 1<<32 {
			return n.alignedTo(nd.A, m<<uint32(s.Imm))
		}
		return false
	}
	return n.divisibleBy(i, m)
}
