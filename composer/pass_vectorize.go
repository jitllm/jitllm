package composer

import (
	"maps"
	"math"
	"math/bits"

	"github.com/jitllm/jitllm/composer/ir"
)

// Vectorize runs an innermost loop that reads and writes consecutive
// elements of its iteration Lanes iterations a trip, one in each lane, and
// the trips that do not fill a vector after it in a loop of one a trip. A
// sum the loop carries becomes a sum in each lane, the tail adding into its
// first lane, its term kept to that lane where it is not zero in the others
// (a store of the term stores the kept term, the same in that lane),
// and the lanes are summed where the sum is read. A loop that
// stores a pair of values at 2i and 2i+1 stores the two vectors' lanes
// zipped, the low pairs then the high.
type Vectorize struct {
	Lanes int
	// Pairs, where set, are the registers of a complex product's values:
	// the second operand, its pairs' first lanes, their second lanes, the
	// row and its pairs swapped.
	Pairs [5]int
	// Carry, where set, are the registers of a carried extreme's tail
	// value, the tail's carried value and the copy of the lanes' extremes
	// the comparison after the loops reads.
	Carry []int
	// Keep keeps a vector loop of fixed trips at the top of its kernel a
	// loop, counted at run time, though it makes one trip.
	Keep bool
	// Quads stores a pair's zipped vectors as the 128-bit lanes of the two
	// in-lane interleaves, in order, with no exchange across lanes; QuadRegs,
	// where set, are the registers of the two interleaves and of their upper
	// halves.
	Quads    bool
	QuadRegs []int
}

func (Vectorize) Name() string { return "vectorize" }

func (p Vectorize) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return eachKernel(p.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) {
		if k.Unvector {
			return nil, false, nil
		}
		m := k.clone()
		changed := false
		for c := 0; c < len(m.Loops); c++ {
			if cp, ok := m.complexPairOf(c, p.Lanes); ok {
				m.vectorizeComplex(c, p.Lanes, cp, p.Pairs)
				changed = true
				continue
			}
			if m.vectorizable(c) {
				m.iterLast(c)
				m.vectorize(c, p.Lanes, p.Carry, p.Quads, p.QuadRegs)
				if l := &m.Loops[c]; p.Keep && l.Parent < 0 && l.Count == 0 && l.Trip == 1 {
					l.Kept = true
				}
				changed = true
				c++
			}
		}
		if !changed {
			return nil, false, nil
		}
		return []*Kernel{m}, true, nil
	})
}

func (k *Kernel) vectorizable(c int) bool {
	l := k.Loops[c]
	if l.Lanes > 0 || l.Wide > 0 || len(k.innerLoops(c)) > 0 || k.iterOf(c) < 0 {
		return false
	}
	folds := k.foldsOf(c)
	for _, f := range folds {
		ty := k.Nodes[f].Type
		if ty == ir.F32 && (k.sumFold(f) || k.extremeTerm(f) >= 0) || ty == ir.U32 && k.wordsSum(f) || k.carriedBy(f) >= 0 {
			continue
		}
		return false
	}
	it := k.iterOf(c)
	stores := 0
	_, paired := k.pairStores(c)
	for _, s := range k.Stores {
		if s.At != c || s.Barrier || s.Run {
			continue
		}
		stores++
		if !paired && !k.consecutive(s.Buf, s.Ix, s.Ax, it, c) {
			return false
		}
	}
	if stores == 0 && len(folds) == 0 {
		return false
	}
	for i, nd := range k.Nodes {
		if nd.Op == OpLoad && k.Varies(i, c) && !k.consecutive(nd.Buf, nd.A, nd.Ax, it, c) {
			return false
		}
	}
	return true
}

// consecutive reports whether an access of buffer b at flat index ix, or at
// coordinates ax of its shape, takes consecutive elements over loop c's
// iterations it: the last coordinate the iteration, the others fixed in c.
func (k *Kernel) consecutive(b, ix int, ax []int, it, c int) bool {
	if ax != nil {
		for _, a := range ax[:len(ax)-1] {
			if k.Varies(a, c) {
				return false
			}
		}
		return k.iterAdded(b, ax[len(ax)-1], it, c)
	}
	return k.iterAdded(b, ix, it, c)
}

// iterAdded reports whether index x of buffer b adds iteration it to terms
// that do not vary in loop c: directly, or for a float buffer that is not a
// weight, in any grouping of the terms (iterLast regroups it) where the loop
// sums no float. A float sum vectorized adds in another order, and a step of
// several rows, whose rows index the buffer through their own terms, may keep
// the scalar order: a row's values would then differ by the step it ran in.
func (k *Kernel) iterAdded(b, x, it, c int) bool {
	if x == it {
		return true
	}
	if nd := k.Nodes[x]; nd.Op == OpAdd && (nd.B == it && !k.Varies(nd.A, c) || nd.A == it && !k.Varies(nd.B, c)) {
		return true
	}
	return k.Bufs[b].Elem == ir.F32 && k.Bufs[b].Operand.Kind != OperandWeight && !k.sumsFloats(c) && k.addsIter(x, it, c)
}

// sumsFloats reports whether loop c folds a float sum.
func (k *Kernel) sumsFloats(c int) bool {
	for _, f := range k.foldsOf(c) {
		if k.Nodes[f].Type == ir.F32 && k.sumFold(f) {
			return true
		}
	}
	return false
}

// addsIter reports whether node x is iteration it plus terms that do not
// vary in loop c, added in any grouping.
func (k *Kernel) addsIter(x, it, c int) bool {
	if x == it {
		return true
	}
	nd := k.Nodes[x]
	return nd.Op == OpAdd && (!k.Varies(nd.A, c) && k.addsIter(nd.B, it, c) || !k.Varies(nd.B, c) && k.addsIter(nd.A, it, c))
}

// lessIterOf is node x, iteration it plus terms that do not vary in loop
// c, less it: the sum of those terms, made outside the loop's iteration.
func (k *Kernel) lessIterOf(x, it, c int) int {
	nd := k.Nodes[x]
	if nd.A == it {
		return nd.B
	}
	if nd.B == it {
		return nd.A
	}
	if !k.Varies(nd.A, c) && k.addsIter(nd.B, it, c) {
		return k.bin(OpAdd, ir.U32, nd.A, k.lessIterOf(nd.B, it, c))
	}
	return k.bin(OpAdd, ir.U32, k.lessIterOf(nd.A, it, c), nd.B)
}

// iterLast rewrites each access of loop c whose index adds iteration it to
// invariant terms in a grouping of their own as their sum plus it, the
// form the lowering reads as consecutive.
func (k *Kernel) iterLast(c int) {
	it := k.iterOf(c)
	flat := func(x int) int {
		if x == it {
			return x
		}
		if nd := k.Nodes[x]; nd.Op == OpAdd && (nd.A == it && !k.Varies(nd.B, c) || nd.B == it && !k.Varies(nd.A, c)) || !k.addsIter(x, it, c) {
			return x
		}
		return k.bin(OpAdd, ir.U32, k.lessIterOf(x, it, c), it)
	}
	for i := range k.Stores {
		s := &k.Stores[i]
		if s.At != c || s.Barrier || s.Run {
			continue
		}
		if s.Ax != nil {
			ax := append([]int(nil), s.Ax...)
			ax[len(ax)-1] = flat(ax[len(ax)-1])
			s.Ax = ax
		} else {
			s.Ix = flat(s.Ix)
		}
	}
	for i := range k.Nodes {
		nd := k.Nodes[i]
		if nd.Op != OpLoad || !k.Varies(i, c) {
			continue
		}
		if nd.Ax != nil {
			ax := append([]int(nil), nd.Ax...)
			ax[len(ax)-1] = flat(ax[len(ax)-1])
			k.Nodes[i].Ax = ax
		} else {
			a := flat(nd.A)
			k.Nodes[i].A = a
		}
	}
}

func (k *Kernel) vectorize(c, L int, carry []int, quads bool, quadRegs []int) {
	l := k.Loops[c]
	U := ir.U32
	shift := bits.TrailingZeros(uint(L))
	var tailCount, done int
	tail := Loop{Parent: l.Parent, Range: l.Range, Of: c + 1}
	if l.Of > 0 {
		tail.Of = l.Of
	}
	if l.Count > 0 {
		n := l.Count - 1
		vec := k.bin(OpShr, U, n, k.u32(shift))
		k.Loops[c].Count = vec + 1
		tailCount = k.bin(OpAnd, U, n, k.u32(L-1))
		tail.Count = tailCount + 1
		done = k.bin(OpShl, U, vec, k.u32(shift))
	} else {
		tail.Trip = l.Trip % L
		k.Loops[c].Trip = l.Trip / L
		done = k.u32(l.Trip / L * L)
		// A tail of one trip stays a loop (Loop.Kept): dropped for its one
		// trip its store moves to the loop above, where the vectorized loop's
		// cursor has already run, and it writes the wrong element.
		tail.Kept = tail.Trip == 1 && l.Parent >= 0
	}
	k.Loops[c].Lanes = L
	k.broadcastInto(c)
	t := k.insertLoop(c+1, tail)
	ti := k.add(Node{Op: OpIter, At: t, Type: U})
	sub := map[int]int{k.iterOf(c): k.bin(OpAdd, U, done, ti)}
	carries, kept := map[int]int{}, map[int]int{}
	for _, f := range k.foldsOf(c) {
		if v := k.carriedBy(f); v >= 0 {
			carries[v] = f
		}
	}
	for v, cf := range carries {
		k.vectorizeCarry(c, t, v, cf, sub, carry)
	}
	for _, f := range k.foldsOf(c) {
		if _, ok := carries[f]; ok || k.carriedBy(f) >= 0 {
			continue
		}
		if k.extremeTerm(f) >= 0 {
			k.vectorizeExtreme(c, t, f, sub)
			continue
		}
		ft := k.add(Node{Op: OpFold, At: t, Type: k.Nodes[f].Type, B: f})
		step := k.Nodes[f].A
		sub[f] = ft
		k.Nodes[ft].A = k.copyKeep(step, sub)
		si := k.Nodes[ft].A
		if st := k.Nodes[si]; st.Op == OpAdd && st.A == ft && !k.zeroKept(st.B, t) {
			v := k.firstLane(st.B)
			k.Nodes[si].B = v
			kept[st.B] = v
		} else if st.Op == OpFma && st.C == ft && !k.zeroKept(st.A, t) && !k.zeroKept(st.B, t) {
			// A product's factors kept to the first lane: the others' are
			// zero, so the product adds nothing there.
			a := k.firstLane(st.A)
			b := a
			if st.B != st.A {
				b = k.firstLane(st.B)
			}
			k.Nodes[si].A, k.Nodes[si].B = a, b
		}
		h := k.add(Node{Op: OpHSum, Type: k.Nodes[f].Type, A: ft})
		hs := k.Homes()
		for i := range k.Nodes {
			if i == step || i == ft || i == h || i < len(hs) && hs[i] >= 0 && (k.within(hs[i], c) || k.within(hs[i], t)) {
				continue
			}
			for _, a := range k.Operands(&k.Nodes[i]) {
				if *a == f {
					*a = h
				}
			}
		}
		for i := range k.Stores {
			if k.Stores[i].Val == f {
				k.Stores[i].Val = h
			}
		}
	}
	var stores []Store
	last := -1
	for i, s := range k.Stores {
		if s.At != c || s.Barrier || s.Run {
			continue
		}
		last = i
		n := s
		n.At = t
		n.Val = k.copyKeep(s.Val, sub)
		if v, ok := kept[n.Val]; ok {
			n.Val = v
		}
		if s.Ax != nil {
			n.Ax = make([]int, len(s.Ax))
			for j, a := range s.Ax {
				n.Ax[j] = k.copyKeep(a, sub)
			}
		} else {
			n.Ix = k.copyKeep(s.Ix, sub)
		}
		stores = append(stores, n)
	}
	k.Stores = append(k.Stores[:last+1:last+1], append(stores, k.Stores[last+1:]...)...)
	if pair, ok := k.pairStores(c); ok && quads && L == 8 {
		a, b := k.Stores[pair[0]], k.Stores[pair[1]]
		u := k.add(Node{Op: OpUnpack, Type: ir.F32, A: a.Val, B: b.Val})
		v := k.add(Node{Op: OpUnpack, Type: ir.F32, A: a.Val, B: b.Val, Imm: 1})
		at := func(w int) int { return k.bin(OpAdd, U, a.Ix, k.u32(w)) }
		uu, vu := k.add(Node{Op: OpUpper, Type: ir.F32, A: u}), k.add(Node{Op: OpUpper, Type: ir.F32, A: v})
		if len(quadRegs) == 3 {
			k.Nodes[u].Hint, k.Nodes[v].Hint = quadRegs[0]+1, quadRegs[1]+1
			k.Nodes[uu].Hint, k.Nodes[vu].Hint = quadRegs[2]+1, quadRegs[2]+1
		}
		q := []Store{
			{Buf: a.Buf, At: c, Ix: a.Ix, Val: u, Narrow: true},
			{Buf: a.Buf, At: c, Ix: at(4), Val: v, Narrow: true},
			{Buf: a.Buf, At: c, Ix: at(8), Val: uu, Narrow: true},
			{Buf: a.Buf, At: c, Ix: at(12), Val: vu, Narrow: true},
		}
		lo, hi := min(pair[0], pair[1]), max(pair[0], pair[1])
		k.Stores = append(k.Stores[:lo:lo], append(append(q, k.Stores[lo+1:hi]...), k.Stores[hi+1:]...)...)
	} else if ok {
		a, b := k.Stores[pair[0]], k.Stores[pair[1]]
		lo := Store{Buf: a.Buf, At: c, Ix: a.Ix, Val: k.add(Node{Op: OpZip, Type: ir.F32, A: a.Val, B: b.Val})}
		hi := Store{Buf: a.Buf, At: c, Ix: k.bin(OpAdd, U, a.Ix, k.u32(L)), Val: k.add(Node{Op: OpZip, Type: ir.F32, A: a.Val, B: b.Val, Imm: 1})}
		k.Stores[pair[0]], k.Stores[pair[1]] = lo, hi
	}
}

// firstLane is node x in the first lane and zero in the others.
func (k *Kernel) firstLane(x int) int {
	z := k.add(Node{Op: OpConst, Type: ir.F32})
	return k.add(Node{Op: OpFirstLane, Type: ir.F32, A: x, B: z})
}

// zeroKept reports whether node i is zero in the lanes past the first
// where the loads of tail t, which fill the first lane alone, are.
func (k *Kernel) zeroKept(i, t int) bool {
	nd := k.Nodes[i]
	switch nd.Op {
	case OpLoad:
		return k.Varies(i, t)
	case OpConst:
		return nd.Imm == 0
	case OpMul:
		return k.zeroKept(nd.A, t) || k.zeroKept(nd.B, t)
	case OpAdd, OpSub:
		return k.zeroKept(nd.A, t) && k.zeroKept(nd.B, t)
	case OpFma:
		return (k.zeroKept(nd.A, t) || k.zeroKept(nd.B, t)) && k.zeroKept(nd.C, t)
	}
	return false
}

// vectorizeExtreme continues fold f, the largest or least of loop c's
// terms, in tail t with each term in every lane, and takes its lanes'
// largest or least where it is read after.
func (k *Kernel) vectorizeExtreme(c, t, f int, sub map[int]int) {
	st := k.Nodes[k.Nodes[f].A]
	ft := k.add(Node{Op: OpFold, At: t, Type: ir.F32, B: f})
	sub[f] = ft
	term := k.add(Node{Op: OpBroadcast, Type: ir.F32, A: k.copyOf(k.extremeTerm(f), sub)})
	a, b := term, ft
	if st.A == f {
		a, b = ft, term
	}
	k.Nodes[ft].A = k.bin(st.Op, ir.F32, a, b)
	lanes := OpHMax
	if st.Op == OpMin {
		lanes = OpHMin
	}
	h := k.add(Node{Op: lanes, Type: ir.F32, A: ft})
	k.readAfter(c, t, map[int]int{f: h}, h)
}

// vectorizeCarry runs fold v, the largest or least of loop c's terms, and
// fold cf, the value v carries, in each lane, and in tail t on folds of
// their own from v's start, cf from each lane's first term's: after the loops the lanes' extreme, the least
// carried value of the lanes that hold it, and the tail's where its own is
// beyond it. The lanes' extreme is taken in place, the comparison reading
// a copy of the lanes' values made by their own combine; the extreme and
// the value after the loops share the lanes' register, the carried values
// after them the carried lanes'.
func (k *Kernel) vectorizeCarry(c, t, v, cf int, sub map[int]int, carry []int) {
	ct := k.Nodes[cf].Type
	op := k.Nodes[k.Nodes[v].A].Op
	vt := k.add(Node{Op: OpFold, At: t, Type: ir.F32, B: k.Nodes[v].B})
	cft := k.add(Node{Op: OpFold, At: t, Type: ct, B: k.add(Node{Op: OpConst, Type: ct})})
	if len(carry) == 3 {
		k.Nodes[vt].Hint, k.Nodes[cft].Hint = carry[0]+1, carry[1]+1
	}
	sub[v], sub[cf] = vt, cft
	from := maps.Clone(sub)
	k.Nodes[vt].A = k.copyKeep(k.Nodes[v].A, sub)
	k.Nodes[cft].A = k.copyKeep(k.Nodes[cf].A, sub)
	if len(carry) == 3 {
		label := 1
		for _, nd := range k.Nodes {
			label = max(label, nd.Share+1)
		}
		hs := k.Homes()
		for x, y := range sub {
			if _, ok := from[x]; !ok && k.Nodes[x].Op == OpLoad && x < len(hs) && hs[x] == c {
				k.Nodes[x].Share, k.Nodes[y].Share = label, label
				label++
			}
		}
	}
	lanes0 := k.add(Node{Op: OpLanes, Type: ir.U32, Imm: int64(k.Loops[c].Lanes)})
	k.Nodes[cf].B = k.copyOf(k.Nodes[k.Nodes[cf].A].B, map[int]int{k.iterOf(c): lanes0})
	lanes, least := OpHMax, int64(math.MaxInt32)
	if op == OpMin {
		lanes = OpHMin
	}
	first := len(k.Nodes)
	kept := v
	if len(carry) == 3 {
		kept = k.add(Node{Op: op, Type: ir.F32, A: v, B: v, Hint: carry[2] + 1})
	}
	ext := k.add(Node{Op: lanes, Type: ir.F32, A: v})
	m := k.add(Node{Op: OpBroadcast, Type: ir.F32, A: ext})
	held := k.add(Node{Op: OpSelect, Type: ct, A: k.add(Node{Op: OpEq, Type: ir.Pred, A: kept, B: m}), B: cf,
		C: k.add(Node{Op: OpConst, Type: ct, Imm: least})})
	ci := k.add(Node{Op: OpHMin, Type: ct, A: held})
	val := k.bin(op, ir.F32, vt, m)
	car := k.add(Node{Op: OpSelect, Type: ct, A: k.add(Node{Op: OpLess, Type: ir.Pred, A: m, B: vt}), B: cft, C: ci})
	if len(carry) == 3 {
		label := 1
		for _, nd := range k.Nodes {
			label = max(label, nd.Share+1)
		}
		for _, i := range []int{v, ext, m, val} {
			k.Nodes[i].Share = label
		}
		for _, i := range []int{cf, held, ci, car} {
			k.Nodes[i].Share = label + 1
		}
	}
	k.readAfter(c, t, map[int]int{v: val, cf: car}, first)
}

// readAfter points each reader of a fold in sub outside loops c and t, the
// nodes from first on aside, at its replacement.
func (k *Kernel) readAfter(c, t int, sub map[int]int, first int) {
	hs := k.Homes()
	for i := range k.Nodes {
		if i >= first || i < len(hs) && hs[i] >= 0 && (k.within(hs[i], c) || k.within(hs[i], t)) {
			continue
		}
		if nd := k.Nodes[i]; nd.Op == OpFold && (nd.At == c || nd.At == t) {
			continue
		}
		for _, a := range k.Operands(&k.Nodes[i]) {
			if r, ok := sub[*a]; ok {
				*a = r
			}
		}
	}
	for i := range k.Stores {
		if r, ok := sub[k.Stores[i].Val]; ok {
			k.Stores[i].Val = r
		}
	}
}

// complexPair is a loop's product of two interleaved pairs as complex
// numbers: stores lo and hi of a*c - b*s and a*s + b*c, a and b the loads
// of one buffer at 2i and 2i+1, c and s of another.
type complexPair struct{ a, c, lo, hi int }

// complexPairOf is innermost loop cl's complex product, where its pairs
// fill whole vectors of lanes L.
func (k *Kernel) complexPairOf(cl, L int) (complexPair, bool) {
	l := k.Loops[cl]
	it := k.iterOf(cl)
	if l.Lanes > 0 || l.Count > 0 || it < 0 || len(k.innerLoops(cl)) > 0 || len(k.foldsOf(cl)) > 0 || 2*l.Trip%L != 0 {
		return complexPair{}, false
	}
	var st []int
	for i, s := range k.Stores {
		if s.At == cl && !s.Barrier && !s.Run {
			st = append(st, i)
		}
	}
	if len(st) != 2 {
		return complexPair{}, false
	}
	g := newAlg(k)
	last := func(ix int, ax []int) int {
		if ax != nil {
			return ax[len(ax)-1]
		}
		return ix
	}
	same := func(x, y []int) bool {
		if len(x) != len(y) {
			return false
		}
		for i := range x[:max(0, len(x)-1)] {
			if x[i] != y[i] {
				return false
			}
		}
		return true
	}
	// pair reports whether index lo moves two a trip and hi is one past it.
	pair := func(lo, hi int) bool {
		w, _ := g.coef(g.of(lo), g.id(atom{node: it}))
		if two, ok := w.constant(); !ok || two != 2 {
			return false
		}
		d := g.of(hi)
		d.add(g.of(lo), -1)
		one, ok := g.merged(d).constant()
		return ok && one == 1
	}
	s0, s1 := k.Stores[st[0]], k.Stores[st[1]]
	if k.Bufs[s0.Buf].Operand != k.Bufs[s1.Buf].Operand || !same(s0.Ax, s1.Ax) {
		return complexPair{}, false
	}
	if !pair(last(s0.Ix, s0.Ax), last(s1.Ix, s1.Ax)) {
		s0, s1, st[0], st[1] = s1, s0, st[1], st[0]
		if !pair(last(s0.Ix, s0.Ax), last(s1.Ix, s1.Ax)) {
			return complexPair{}, false
		}
	}
	mul := func(i int) (int, int, bool) {
		nd := k.Nodes[i]
		return nd.A, nd.B, nd.Op == OpMul && nd.Type == ir.F32
	}
	y0, y1 := k.Nodes[s0.Val], k.Nodes[s1.Val]
	if y0.Op != OpSub || y1.Op != OpAdd {
		return complexPair{}, false
	}
	a, c, ok1 := mul(y0.A)
	b, s, ok2 := mul(y0.B)
	if !ok1 || !ok2 {
		return complexPair{}, false
	}
	load := func(i int) (Node, bool) {
		nd := k.Nodes[i]
		return nd, nd.Op == OpLoad && k.Varies(i, cl)
	}
	la, oka := load(a)
	lb, okb := load(b)
	lc, okc := load(c)
	ls, oks := load(s)
	if !oka || !okb || !okc || !oks {
		return complexPair{}, false
	}
	of := func(nd Node) Operand { return k.Bufs[nd.Buf].Operand }
	if of(la) != of(lb) {
		a, c, la, lc = c, a, lc, la
		b, s, lb, ls = s, b, ls, lb
	}
	if of(la) != of(lb) || of(lc) != of(ls) || of(la) == of(lc) || !same(la.Ax, lb.Ax) || !same(lc.Ax, ls.Ax) ||
		!pair(last(la.A, la.Ax), last(lb.A, lb.Ax)) || !pair(last(lc.A, lc.Ax), last(ls.A, ls.Ax)) {
		return complexPair{}, false
	}
	is := func(i, x, y int) bool {
		p, q, ok := mul(i)
		return ok && (p == x && q == y || p == y && q == x)
	}
	if !(is(y1.A, a, s) && is(y1.B, b, c) || is(y1.A, b, c) && is(y1.B, a, s)) {
		return complexPair{}, false
	}
	return complexPair{a: a, c: c, lo: st[0], hi: st[1]}, true
}

// vectorizeComplex runs loop c's complex product over elements, L a trip:
// each lane its element times its pair's first of the other operand, plus
// or minus the pair's other element times the pair's second, as
// addsub(x * even(t), swap(x) * odd(t)).
func (k *Kernel) vectorizeComplex(c, L int, cp complexPair, regs [5]int) {
	g := newAlg(k)
	it := k.iterOf(c)
	halves := map[int]int{}
	half := func(ix int) int {
		if h, ok := halves[ix]; ok {
			return h
		}
		_, rest := g.coef(g.of(ix), g.id(atom{node: it}))
		halves[ix] = k.bin(OpAdd, ir.U32, g.build(rest), it)
		return halves[ix]
	}
	at := func(nd Node) Node {
		if nd.Ax != nil {
			nd.Ax = append([]int(nil), nd.Ax...)
			nd.Ax[len(nd.Ax)-1] = half(nd.Ax[len(nd.Ax)-1])
		} else {
			nd.A = half(nd.A)
		}
		return nd
	}
	hint := func(n, r int) int {
		if regs != [5]int{} {
			k.Nodes[n].Hint = r + 1
		}
		return n
	}
	x := hint(k.add(at(k.Nodes[cp.a])), regs[3])
	t := hint(k.add(at(k.Nodes[cp.c])), regs[0])
	p := k.bin(OpMul, ir.F32, x, hint(k.add(Node{Op: OpDupEven, Type: ir.F32, A: t}), regs[1]))
	q := k.bin(OpMul, ir.F32, hint(k.add(Node{Op: OpSwapPairs, Type: ir.F32, A: x}), regs[4]), hint(k.add(Node{Op: OpDupOdd, Type: ir.F32, A: t}), regs[2]))
	s := k.Stores[cp.lo]
	if s.Ax != nil {
		s.Ax = append([]int(nil), s.Ax...)
		s.Ax[len(s.Ax)-1] = half(s.Ax[len(s.Ax)-1])
	} else {
		s.Ix = half(s.Ix)
	}
	s.Val = k.bin(OpAddSub, ir.F32, p, q)
	k.Stores[cp.lo] = s
	k.Stores = append(k.Stores[:cp.hi:cp.hi], k.Stores[cp.hi+1:]...)
	k.Loops[c].Trip = 2 * k.Loops[c].Trip / L
	k.Loops[c].Lanes = L
}

// pairStores is loop c's two stores, where they are a pair: one buffer at
// 2i and 2i+1 for iteration i, flat.
func (k *Kernel) pairStores(c int) ([2]int, bool) {
	it := k.iterOf(c)
	var at []int
	for i, s := range k.Stores {
		if s.At == c && !s.Barrier && !s.Run {
			at = append(at, i)
		}
	}
	if it < 0 || len(at) != 2 || k.Stores[at[0]].Ax != nil || k.Stores[at[1]].Ax != nil ||
		k.Bufs[k.Stores[at[0]].Buf].Operand != k.Bufs[k.Stores[at[1]].Buf].Operand {
		return [2]int{}, false
	}
	g := newAlg(k)
	x, y := g.of(k.Stores[at[0]].Ix), g.of(k.Stores[at[1]].Ix)
	w, rx := g.coef(x, g.id(atom{node: it}))
	if two, ok := w.constant(); !ok || two != 2 || g.moves(rx, c) {
		return [2]int{}, false
	}
	y.add(x, -1)
	if one, ok := g.merged(y).constant(); !ok || one != 1 {
		return [2]int{}, false
	}
	return [2]int{at[0], at[1]}, true
}

// broadcastInto puts each value that vector loop c reads, made outside it,
// in every lane once before the loop: a value made from a lane sum, maximum
// or minimum, and one made in a scalar loop around it, whose lane 0 alone
// holds it.
func (k *Kernel) broadcastInto(c int) {
	hs := k.Homes()
	made := map[int]int{}
	for i := range k.Nodes {
		if hs[i] >= 0 && k.within(hs[i], c) {
			ops := k.Operands(&k.Nodes[i])
			for j := range ops {
				x := *ops[j]
				// A byte dot's words made outside the loop are every lane's.
				word := k.Nodes[i].Op.byteDot() && j < 2 && k.Nodes[x].Type != ir.F32
				if x >= len(hs) || hs[x] >= 0 && k.within(hs[x], c) || k.Nodes[x].Type != ir.F32 && !word || k.Nodes[x].Op == OpBroadcast {
					continue
				}
				if xn := k.Nodes[x]; xn.Op == OpFold && xn.At == c {
					continue
				}
				scalar := hs[x] >= 0 && k.Loops[hs[x]].Lanes == 0 || k.scalarFolded(x)
				if !scalar && !k.computedFrom(x, OpHSum) && !k.computedFrom(x, OpHMax) && !k.computedFrom(x, OpHMin) {
					continue
				}
				b, ok := made[x]
				if !ok {
					b = k.add(Node{Op: OpBroadcast, Type: k.Nodes[x].Type, A: x})
					made[x] = b
					// The append may have moved the nodes: the operands are
					// fields of the new copy of this one.
					ops = k.Operands(&k.Nodes[i])
				}
				*ops[j] = b
			}
		}
	}
}

// scalarFolded reports whether node i is computed from the sum of a loop
// that runs one lane a trip: a value in its first lane only.
func (k *Kernel) scalarFolded(i int) bool {
	return k.scalarFoldedSeen(i, make([]bool, len(k.Nodes)))
}

func (k *Kernel) scalarFoldedSeen(i int, seen []bool) bool {
	if seen[i] {
		return false
	}
	seen[i] = true
	nd := k.Nodes[i]
	if nd.Op == OpFold {
		return k.Loops[nd.At].Lanes == 0
	}
	for _, a := range k.Operands(&nd) {
		if k.scalarFoldedSeen(*a, seen) {
			return true
		}
	}
	return false
}
