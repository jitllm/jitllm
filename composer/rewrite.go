package composer

import (
	"iter"
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
)

// redirect points every reader of node from, but node keep, at node to.
func (n *Kernel) redirect(from, to, keep int) {
	var buf [3]int
	for i := range n.Nodes {
		if i == keep || !slices.Contains(n.args(i, &buf), from) {
			continue
		}
		nd := &n.Nodes[i]
		n.mapOperands(nd, func(x int) int {
			if x == from {
				return to
			}
			return x
		})
	}
	for i := range n.Stores {
		if n.Stores[i].Barrier || n.Stores[i].Run {
			continue
		}
		n.mapStore(&n.Stores[i], func(x int) int {
			if x == from {
				return to
			}
			return x
		})
	}
}

// moveLoops appends m's loops to n, re-pointed at n's buffers (bufOf) and
// loops, a loop of none set inside top, and returns each loop's index in n.
func (n *Kernel) moveLoops(m *Kernel, bufOf []int, top int) []int {
	loopOf := make([]int, len(m.Loops))
	for i := range loopOf {
		loopOf[i] = len(n.Loops) + i
	}
	for _, l := range m.Loops {
		p := l.Parent
		l.Parent = top
		if p >= 0 {
			l.Parent = loopOf[p]
		}
		if l.Of > 0 {
			l.Of = loopOf[l.Of-1] + 1
		}
		cs := make([]Cursor, len(l.Cursors))
		for j, c := range l.Cursors {
			c.Buf = bufOf[c.Buf]
			cs[j] = c
		}
		l.Cursors = cs
		n.Loops = append(n.Loops, l)
	}
	return loopOf
}

// moveNode re-points node nd, copied from one kernel into another, at the
// other's buffers (bufOf) and loops (loopOf).
func moveNode(nd *Node, bufOf, loopOf []int) {
	switch {
	case nd.Op == OpIter || nd.Op == OpFold:
		nd.At = loopOf[nd.At]
	case (nd.Op == OpLoad || nd.Op == OpTileLoad) && nd.At > 0:
		nd.At = loopOf[nd.At-1] + 1
	}
	switch nd.Op {
	case OpLoad, OpTileLoad, OpTileScale, OpTileScaleAdd, OpBytes, OpGather:
		nd.Buf = bufOf[nd.Buf]
	}
}

// moveStore is store s copied from one kernel into another: at its
// buffers and loops, a store at the element's end at loop top, and its
// nodes walk's.
func (n *Kernel) moveStore(s Store, bufOf, loopOf []int, top int, walk func(int) int) Store {
	s.Ax = slices.Clone(s.Ax)
	if s.At >= 0 {
		s.At = loopOf[s.At]
	} else {
		s.At = top
	}
	if s.Barrier || s.Run {
		return s
	}
	s.Buf = bufOf[s.Buf]
	n.mapStore(&s, walk)
	return s
}

// renumber maps nd's operands through at, a fold's start and step among them.
// Only a load's or an MMA's axes need room of their own, taken from ax: a
// compacted node shares its axes with the node it was copied from and cannot
// renumber them in place.
func renumber(nd *Node, at []int, ax *[]int) {
	if nd.Op == OpExchange {
		nd.A, nd.B = at[nd.A], at[nd.B]
		if nd.C >= 0 {
			nd.C = at[nd.C]
		}
		return
	}
	if nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA {
		lo := len(*ax)
		for _, x := range nd.Ax {
			*ax = append(*ax, at[x])
		}
		nd.Ax = (*ax)[lo:len(*ax):len(*ax)]
		return
	}
	switch arity(nd.Op) {
	case 0:
	case 1:
		nd.A = at[nd.A]
	case 3:
		nd.A, nd.B, nd.C = at[nd.A], at[nd.B], at[nd.C]
	default:
		nd.A, nd.B = at[nd.A], at[nd.B]
	}
}

// renumberStore maps s's operands through at, in place: a store belongs to
// the kernel being compacted, so its axes are its own to rewrite.
func renumberStore(s *Store, at []int) {
	s.Ix, s.Val = at[s.Ix], at[s.Val]
	for i := range s.Ax {
		s.Ax[i] = at[s.Ax[i]]
	}
	if s.Tile {
		s.Stride = at[s.Stride]
	}
}

// Reads is the operands of nd, a fold's start and step among them, read and
// not written: no slice is built and no node is rewritten. It yields values,
// not pointers, so the node it walks stays on its caller's stack.
func (n *Kernel) Reads(nd *Node) iter.Seq[int] {
	return func(yield func(int) bool) {
		if nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA {
			for _, x := range nd.Ax {
				if !yield(x) {
					return
				}
			}
			return
		}
		a := operandCount(nd)
		if a > 0 && !yield(nd.A) {
			return
		}
		if a > 1 && !yield(nd.B) {
			return
		}
		if a > 2 {
			yield(nd.C)
		}
	}
}

// operandCount is how many of A, B and C nd reads where it has no axes.
func operandCount(nd *Node) int {
	if nd.Op == OpExchange {
		if nd.C >= 0 {
			return 3
		}
		return 2
	}
	return arity(nd.Op)
}

// storeReads is a store's node fields, read and not written.
func (n *Kernel) storeReads(s *Store) iter.Seq[int] {
	return func(yield func(int) bool) {
		if !yield(s.Ix) || !yield(s.Val) {
			return
		}
		for _, x := range s.Ax {
			if !yield(x) {
				return
			}
		}
		if s.Tile {
			yield(s.Stride)
		}
	}
}

// operandLen is how many operands nd has.
func operandLen(nd *Node) int {
	if nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA {
		return len(nd.Ax)
	}
	return operandCount(nd)
}

// operand is nd's operand j, in the order Reads yields them.
func operand(nd *Node, j int) int {
	if nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA {
		return nd.Ax[j]
	}
	switch j {
	case 0:
		return nd.A
	case 1:
		return nd.B
	}
	return nd.C
}

// setOperand points nd's operand j at v. A load's or an MMA's axes are copied
// first, because a node copied from another shares its axes' backing array.
func setOperand(nd *Node, j, v int) {
	if nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA {
		nd.Ax = append([]int(nil), nd.Ax...)
		nd.Ax[j] = v
		return
	}
	switch j {
	case 0:
		nd.A = v
	case 1:
		nd.B = v
	default:
		nd.C = v
	}
}

// mapOperands replaces each operand of nd by f of it. A load's or an MMA's
// axes are copied before the first one changes, because a node copied from
// another shares its axes' backing array with it.
func (n *Kernel) mapOperands(nd *Node, f func(int) int) {
	if nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA {
		owned := false
		for i, x := range nd.Ax {
			if y := f(x); y != x {
				if !owned {
					nd.Ax, owned = append([]int(nil), nd.Ax...), true
				}
				nd.Ax[i] = y
			}
		}
		return
	}
	a := operandCount(nd)
	if a > 0 {
		nd.A = f(nd.A)
	}
	if a > 1 {
		nd.B = f(nd.B)
	}
	if a > 2 {
		nd.C = f(nd.C)
	}
}

// mapStore replaces each node field of s by f of it.
func (n *Kernel) mapStore(s *Store, f func(int) int) {
	s.Ix, s.Val = f(s.Ix), f(s.Val)
	for i, x := range s.Ax {
		s.Ax[i] = f(x)
	}
	if s.Tile {
		s.Stride = f(s.Stride)
	}
}

// args is node i's operands as Reads states them, read and not
// written: the node's own index fields, or its axes, in buf where it has
// no axes.
func (n *Kernel) args(i int, buf *[3]int) []int {
	nd := &n.Nodes[i]
	if nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA {
		return nd.Ax
	}
	buf[0], buf[1], buf[2] = nd.A, nd.B, nd.C
	switch {
	case nd.Op == OpExchange && nd.C < 0:
		return buf[:2]
	case nd.Op == OpExchange:
		return buf[:3]
	}
	switch arity(nd.Op) {
	case 0:
		return nil
	case 1:
		return buf[:1]
	case 3:
		return buf[:3]
	}
	return buf[:2]
}

// arity is how many operands an op reads, a fold its step and its start.
func arity(op Op) int {
	switch op {
	case OpConst, OpCoord, OpIter, OpThread, OpFlat, OpParam, OpLength, OpSpan, OpLanes:
		return 0
	case OpLoad, OpBitcast, OpSqrt, OpExp, OpCvtF32, OpCvtI32, OpGroupSum, OpGroupMax, OpLocal, OpShuffle, OpBroadcast, OpHSum, OpHMax, OpHMin, OpHalf, OpRoundI32, OpDupEven, OpDupOdd, OpSwapPairs, OpCopy, OpUpper, OpWidenHalf, OpTileSplat, OpMMAGet, OpSpanSum, OpBytes, OpGather:
		return 1
	case OpFma, OpSelect, OpDot4, OpDot4U, OpTileMMA, OpFmaF16x2, OpTileScaleAdd:
		return 3
	}
	return 2
}

// Varies reports whether node i changes from trip to trip of loop c.
func (n *Kernel) Varies(i, c int) bool {
	w := varyWalk{n: n, c: c}
	return w.walk(i)
}

type varyWalk struct {
	n    *Kernel
	c    int
	seen nodeSet
}

func (w *varyWalk) walk(i int) bool {
	if !w.seen.add(i) {
		return false
	}
	n := w.n
	nd := &n.Nodes[i]
	if (nd.Op == OpIter || nd.Op == OpFold) && n.within(nd.At, w.c) {
		return true
	}
	if (nd.Op == OpLoad || nd.Op == OpTileLoad) && nd.At > 0 && n.within(nd.At-1, w.c) {
		return true
	}
	if nd.Op == OpFold {
		return false
	}
	var buf [3]int
	for _, a := range n.args(i, &buf) {
		if w.walk(a) {
			return true
		}
	}
	return false
}

// within reports whether loop h is c or sits in it.
func (n *Kernel) within(h, c int) bool {
	for ; h >= 0; h = n.Loops[h].Parent {
		if h == c {
			return true
		}
	}
	return false
}

// copyOf is node i with each node in sub replaced: the nodes that read a
// replaced one copied, the rest shared.
func (n *Kernel) copyOf(i int, sub map[int]int) int {
	return n.copyMemo(i, sub, map[int]int{})
}

// copyMemo is copyOf with the copies made kept in memo, so copies of other
// nodes under the same sub share them.
func (n *Kernel) copyMemo(i int, sub, memo map[int]int) int {
	var walk func(i int) int
	walk = func(i int) int {
		if v, ok := sub[i]; ok {
			return v
		}
		if v, ok := memo[i]; ok {
			return v
		}
		nd := n.Nodes[i]
		if nd.Op == OpFold {
			return i
		}
		changed := false
		n.mapOperands(&nd, func(x int) int {
			if v := walk(x); v != x {
				changed = true
				return v
			}
			return x
		})
		v := i
		if changed {
			v = n.add(nd)
		}
		memo[i] = v
		return v
	}
	return walk(i)
}

// copyKeep is copyOf with each copy kept in sub, so a later copy of the
// same nodes reuses it.
func (n *Kernel) copyKeep(i int, sub map[int]int) int {
	var walk func(i int) int
	walk = func(i int) int {
		if v, ok := sub[i]; ok {
			return v
		}
		nd := n.Nodes[i]
		if nd.Op == OpFold {
			return i
		}
		changed := false
		n.mapOperands(&nd, func(x int) int {
			if v := walk(x); v != x {
				changed = true
				return v
			}
			return x
		})
		if !changed {
			return i
		}
		v := n.add(nd)
		sub[i] = v
		return v
	}
	return walk(i)
}

// wordsSum reports whether fold f sums the words a load reads: an index
// row's sum, a lane a word. A count a comparison makes stays a word a trip:
// vectorized, the composer's forming of the infill draw's counts went from
// about a second to minutes (TestComposedCPUSampleInfill logs the time).
func (n *Kernel) wordsSum(f int) bool {
	st := n.Nodes[n.Nodes[f].A]
	return st.Op == OpAdd && st.A == f && n.Nodes[st.B].Op == OpLoad && n.Nodes[st.B].Type == ir.U32
}

// sumFold reports whether fold f's step adds into it: an fma onto it or an
// add of it.
func (n *Kernel) sumFold(f int) bool {
	st := n.Nodes[n.Nodes[f].A]
	return st.Op == OpFma && st.C == f || st.Op == OpAdd && st.A == f
}

// extremeTerm is the term fold f's step takes the largest or least of with
// it, -1 where the step is not such a choice.
func (n *Kernel) extremeTerm(f int) int {
	st := n.Nodes[n.Nodes[f].A]
	if (st.Op != OpMax && st.Op != OpMin) || st.Type != ir.F32 {
		return -1
	}
	switch f {
	case st.A:
		return st.B
	case st.B:
		return st.A
	}
	return -1
}

// carriedBy is the fold whose choice fold f carries a value with: f's step
// selects a new value where that fold's term is above it, as a select or
// as its bits, -1 where f is not carried.
func (n *Kernel) carriedBy(f int) int {
	st := n.Nodes[n.Nodes[f].A]
	pred := -1
	switch {
	case st.Op == OpSelect && st.C == f:
		pred = st.A
	case st.Op == OpOr:
		set, clear := n.Nodes[st.A], n.Nodes[st.B]
		if set.Op == OpAnd && clear.Op == OpAndNot && clear.A == f && clear.B == set.B {
			pred = set.B
		}
	}
	if pred < 0 {
		return -1
	}
	won := n.Nodes[pred]
	if won.Op != OpLess || n.Nodes[won.A].Op != OpFold || n.extremeTerm(won.A) != won.B {
		return -1
	}
	return won.A
}

// foldsOf is loop c's folds.
func (n *Kernel) foldsOf(c int) []int {
	var out []int
	for i, nd := range n.Nodes {
		if nd.Op == OpFold && nd.At == c {
			out = append(out, i)
		}
	}
	return out
}

// iterOf is loop c's iteration node, -1 where nothing reads it.
func (n *Kernel) iterOf(c int) int {
	for i, nd := range n.Nodes {
		if nd.Op == OpIter && nd.At == c {
			return i
		}
	}
	return -1
}

// copyInto is src's node root as nodes of dst: each node src reaches from
// root copied, its operands first, a load into dst's buffer of the same
// operand, kind and shape; leaf, where it answers, stands for a node,
// given the node with its operands already copied.
func copyInto(dst, src *Kernel, root int, leaf func(i int, nd Node) (int, bool)) int {
	return copyRoots(dst, src, []int{root}, leaf)[0]
}

// copyRoots is copyInto of each of roots, one copy of each node of src
// however many of them reach it.
func copyRoots(dst, src *Kernel, roots []int, leaf func(i int, nd Node) (int, bool)) []int {
	w := rootCopy{dst: dst, src: src, leaf: leaf}
	out := make([]int, len(roots))
	for i, r := range roots {
		out[i] = w.walk(r)
	}
	return out
}

// rootCopy is one copyRoots: the kernels, the leaf answer and the copies made.
type rootCopy struct {
	dst, src *Kernel
	leaf     func(i int, nd Node) (int, bool)
	memo     nodeMap
}

func (w *rootCopy) walk(i int) int {
	if v, ok := w.memo.get(i); ok {
		return v
	}
	nd := w.src.Nodes[i]
	if nd.Op == OpFold {
		if v, ok := w.leaf(i, nd); ok {
			w.memo.set(i, v)
			return v
		}
		v := w.dst.add(Node{})
		w.memo.set(i, v)
		w.src.mapOperands(&nd, w.walk)
		w.dst.Nodes[v] = nd
		return v
	}
	w.src.mapOperands(&nd, w.walk)
	if v, ok := w.leaf(i, nd); ok {
		w.memo.set(i, v)
		return v
	}
	if nd.Op.readsBuf() {
		nd.Buf = w.dst.bufLike(w.src.Bufs[nd.Buf])
	}
	v := w.dst.add(nd)
	w.memo.set(i, v)
	return v
}

// bufLike is k's buffer of b's operand, kind and shape, added where k has
// none.
func (k *Kernel) bufLike(b Buf) int {
	for i, x := range k.Bufs {
		if x.Operand == b.Operand && x.Kind == b.Kind && sameShape(x.Shape, b.Shape) {
			return i
		}
	}
	return k.buf(b)
}

// compact drops the nodes nothing reaches: neither a store, nor a loop's
// count, live span or element, nor a fact.
func (k *Kernel) compact() {
	live := make([]bool, len(k.Nodes))
	reached := 0
	var stackBuf [64]int
	stack := stackBuf[:0]
	var buf [3]int
	walk := func(i int) {
		stack = append(stack[:0], i)
		for len(stack) > 0 {
			i := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if i < 0 || i >= len(k.Nodes) || live[i] {
				continue
			}
			live[i] = true
			reached++
			stack = append(stack, k.args(i, &buf)...)
		}
	}
	for i := range k.Stores {
		s := &k.Stores[i]
		if s.Barrier || s.Run {
			continue
		}
		walk(s.Ix)
		walk(s.Val)
		for _, x := range s.Ax {
			walk(x)
		}
		if s.Tile {
			walk(s.Stride)
		}
	}
	// A reference that is one past its node, zero for none.
	ref := func(x int) {
		if x > 0 {
			walk(x - 1)
		}
	}
	for _, l := range k.Loops {
		ref(l.Count)
		ref(l.Span)
		ref(l.Elem)
		ref(l.End)
		for _, cu := range l.Cursors {
			ref(cu.Init)
		}
	}
	ref(k.Rows)
	ref(k.Clamp)
	ref(k.LiveParts)
	ref(k.TileBase)
	ref(k.TileLast)
	ref(k.TileFirst)
	for _, b := range k.Bufs {
		ref(b.Base)
		ref(b.Offset)
		for _, x := range b.Dims {
			ref(x)
		}
	}
	for _, a := range k.Args {
		ref(a.Node)
	}
	if p := k.Positions; p != nil {
		walk(p.First)
		walk(p.End)
		for _, x := range p.Live {
			walk(x)
		}
		for _, x := range p.Pos {
			walk(x)
		}
		ref(p.Span)
		ref(p.Part)
		ref(p.Parts)
	}
	if reached == len(k.Nodes) {
		return
	}
	at := make([]int, len(k.Nodes))
	// The live nodes move down in the kernel's own array, which no other
	// kernel holds. Their axes are another matter: a node copied from another
	// shares its axes with it, so they are written into one new array.
	axes := 0
	for i := range k.Nodes {
		if nd := &k.Nodes[i]; live[i] && (nd.Op == OpLoad && nd.Ax != nil || nd.Op == OpMMA) {
			axes += len(nd.Ax)
		}
	}
	ax := make([]int, 0, axes)
	nodes := k.Nodes[:0]
	for i := range k.Nodes {
		at[i] = -1
		if live[i] {
			at[i] = len(nodes)
			nodes = append(nodes, k.Nodes[i])
		}
	}
	clear(k.Nodes[len(nodes):])
	for i := range nodes {
		renumber(&nodes[i], at, &ax)
	}
	k.Nodes = nodes
	for i := range k.Stores {
		s := &k.Stores[i]
		if s.Barrier || s.Run {
			continue
		}
		renumberStore(s, at)
	}
	re := func(x int) int {
		if x > 0 {
			return at[x-1] + 1
		}
		return x
	}
	for i := range k.Loops {
		l := &k.Loops[i]
		l.Count, l.Span, l.Elem, l.End = re(l.Count), re(l.Span), re(l.Elem), re(l.End)
		for j := range l.Cursors {
			l.Cursors[j].Init = re(l.Cursors[j].Init)
		}
	}
	k.Rows, k.Clamp, k.LiveParts = re(k.Rows), re(k.Clamp), re(k.LiveParts)
	k.TileBase, k.TileLast, k.TileFirst = re(k.TileBase), re(k.TileLast), re(k.TileFirst)
	for i := range k.Bufs {
		k.Bufs[i].Base, k.Bufs[i].Offset = re(k.Bufs[i].Base), re(k.Bufs[i].Offset)
		for j := range k.Bufs[i].Dims {
			k.Bufs[i].Dims[j] = re(k.Bufs[i].Dims[j])
		}
	}
	for i := range k.Args {
		k.Args[i].Node = re(k.Args[i].Node)
	}
	for i := range k.Lines {
		k.Lines[i].Load = at[k.Lines[i].Load]
	}
	if k.Seq != nil {
		var seq []Entry
		if kept := k.Seq[:0]; len(k.Seq) > 0 {
			for _, st := range k.Seq {
				if st.Kind == EntryNode {
					if at[st.I] < 0 {
						continue
					}
					st.I = at[st.I]
				}
				kept = append(kept, st)
			}
			if len(kept) > 0 {
				seq = kept
			}
		}
		k.Seq = seq
	}
	if q := k.Quarter; q != nil {
		if at[q.Sum] < 0 || at[q.Rest] < 0 || at[q.Turn] < 0 || at[q.Part] < 0 {
			k.Quarter = nil
		} else {
			k.Quarter = &Quarter{Sum: at[q.Sum], Rest: at[q.Rest], Turn: at[q.Turn], Part: at[q.Part], Bound: q.Bound}
		}
	}
	if p := k.Positions; p != nil {
		q := *p
		q.First, q.End = at[p.First], at[p.End]
		q.Live, q.Pos = nil, nil
		if len(p.Live) > 0 {
			q.Live = make([]int, len(p.Live))
		}
		if len(p.Pos) > 0 {
			q.Pos = make([]int, len(p.Pos))
		}
		for i, x := range p.Live {
			q.Live[i] = at[x]
		}
		for i, x := range p.Pos {
			q.Pos[i] = at[x]
		}
		q.Span, q.Part, q.Parts = re(p.Span), re(p.Part), re(p.Parts)
		k.Positions = &q
	}
}

// insertLoop puts l at index at, the loops from at on one later.
func (n *Kernel) insertLoop(at int, l Loop) int {
	sh := func(x int) int {
		if x >= at {
			return x + 1
		}
		return x
	}
	for i := range n.Loops {
		n.Loops[i].Parent = sh(n.Loops[i].Parent)
		if n.Loops[i].Of > 0 {
			n.Loops[i].Of = sh(n.Loops[i].Of-1) + 1
		}
	}
	l.Parent = sh(l.Parent)
	if l.Of > 0 {
		l.Of = sh(l.Of-1) + 1
	}
	n.Loops = append(n.Loops[:at:at], append([]Loop{l}, n.Loops[at:]...)...)
	for i := range n.Nodes {
		nd := &n.Nodes[i]
		switch {
		case nd.Op == OpIter || nd.Op == OpFold:
			nd.At = sh(nd.At)
		case nd.Op == OpLoad && nd.At > 0:
			nd.At = sh(nd.At-1) + 1
		}
	}
	for i := range n.Stores {
		if n.Stores[i].At >= 0 {
			n.Stores[i].At = sh(n.Stores[i].At)
		}
	}
	if p := n.Positions; p != nil && p.Loop >= 0 {
		q := *p
		q.Loop = sh(p.Loop)
		n.Positions = &q
	}
	for i := range n.Seq {
		if e := &n.Seq[i]; e.Kind == EntryLoop || e.Kind == EntryEnd {
			e.I = sh(e.I)
		}
	}
	return at
}

// Homes is, for each node, the innermost loop whose trips change it: an
// iteration's loop, a cursor's load's loop, a sum's loop for the nodes of
// the sum's step, and for a sum read after its loop the loop around it.
// -1 for a node no loop changes.
func (n *Kernel) Homes() []int {
	nn := len(n.Nodes)
	// step is the loop of the sum whose step a node is made in, -1 for
	// none; the first sum to reach a node keeps it.
	step := make([]int, nn)
	for i := range step {
		step[i] = -1
	}
	// known is reachesFold(i, f) for the fold f being walked, each node's
	// answer kept under the walk's mark gen (gen<<2 | 1 no, gen<<2 | 2 yes;
	// another walk's mark unknown): the nodes below the folds are acyclic.
	var known []uint32
	var gen uint32
	for f := range n.Nodes {
		nd := &n.Nodes[f]
		if nd.Op != OpFold {
			continue
		}
		if known == nil {
			known = make([]uint32, nn)
		}
		gen++
		var reaches func(i int) bool
		reaches = func(i int) bool {
			if i == f {
				return true
			}
			if r := known[i]; r>>2 == gen {
				return r&3 == 2
			}
			known[i] = gen<<2 | 1
			if x := n.Nodes[i]; x.Op == OpFold {
				// Another sum of the loop, read in this one's step, is read
				// as it runs: what reads it is made in the trip too.
				if x.At == nd.At {
					known[i] = gen<<2 | 2
				}
				return known[i]&3 == 2
			}
			var buf [3]int
			for _, a := range n.args(i, &buf) {
				if reaches(a) {
					known[i] = gen<<2 | 2
					return true
				}
			}
			return false
		}
		var walk func(i int)
		walk = func(i int) {
			if i == f || step[i] >= 0 {
				return
			}
			if n.Nodes[i].Op == OpFold || !reaches(i) {
				return
			}
			step[i] = nd.At
			var buf [3]int
			for _, a := range n.args(i, &buf) {
				walk(a)
			}
		}
		walk(nd.A)
	}
	out := make([]int, nn)
	done := make([]bool, nn)
	inner := func(a, b int) int {
		switch {
		case a < 0:
			return b
		case b < 0:
			return a
		case n.within(a, b):
			return a
		}
		return b
	}
	var home func(i int) int
	home = func(i int) int {
		if done[i] {
			return out[i]
		}
		done[i], out[i] = true, -1
		nd := &n.Nodes[i]
		h := -1
		switch {
		case nd.Op == OpIter:
			h = nd.At
		case nd.Op == OpFold:
			h = n.Loops[nd.At].Parent
		case nd.Op == OpLoad && nd.At > 0:
			h = nd.At - 1
		}
		if c := step[i]; c >= 0 {
			h = inner(h, c)
		}
		if nd.Op != OpFold {
			var buf [3]int
			for _, a := range n.args(i, &buf) {
				h = inner(h, home(a))
				if x := n.Nodes[a]; x.Op == OpFold && x.Running {
					h = inner(h, x.At)
				}
			}
		}
		out[i] = h
		return h
	}
	for i := range n.Nodes {
		home(i)
	}
	return out
}

// depth is the length of the longest chain of operations node i is made
// from, a sum and a leaf 0; an fma multiplying an fma only it reads (a
// Horner step) adds none, as it needs no register more. A node made
// reports (where made is given) is a leaf too. uc is each node's readers
// (useCounts).
func (n *Kernel) depth(i int, memo map[int]int, made func(int) bool, uc []int) int {
	if made != nil && made(i) {
		return 0
	}
	if d, ok := memo[i]; ok {
		return d
	}
	memo[i] = 0
	nd := n.Nodes[i]
	if nd.Op == OpFold || arity(nd.Op) == 0 {
		return 0
	}
	d := 0
	var buf [3]int
	for _, a := range n.args(i, &buf) {
		step := 1
		if nd.Op == OpFma && n.Nodes[a].Op == OpFma && uc[a] == 1 && a != nd.C {
			step = 0
		}
		d = max(d, n.depth(a, memo, made, uc)+step)
	}
	memo[i] = d
	return d
}

// evalOrder is the slots of node nd's operands (operand's j) in the order its
// code evaluates them: the deeper first, the earlier of two alike, an fma's
// addend the earliest; a Horner step's accumulator before all. It appends to
// out, so a caller with a few slots on its stack allocates nothing.
func (n *Kernel) evalOrder(nd *Node, memo map[int]int, made func(int) bool, uc []int, out []int) []int {
	if nd.Op == OpFma {
		for x := range 2 {
			if v := operand(nd, x); n.Nodes[v].Op == OpFma && uc[v] == 1 {
				if x == 0 {
					return append(out, 0, 2, 1)
				}
				return append(out, 1, 2, 0)
			}
		}
		out = append(out, 2, 0, 1)
	} else {
		for j := range operandLen(nd) {
			out = append(out, j)
		}
	}
	for i := 1; i < len(out); i++ {
		for j := i; j > 0 && n.depth(operand(nd, out[j]), memo, made, uc) > n.depth(operand(nd, out[j-1]), memo, made, uc); j-- {
			out[j], out[j-1] = out[j-1], out[j]
		}
	}
	return out
}

// takeTo is where one step of a loop's takes puts a take's value.
type takeTo uint8

const (
	// takeOwn writes the take's register.
	takeOwn takeTo = iota
	// takePark stores the value in a spill slot: a take not yet emitted
	// still reads the take's register.
	takePark
	// takeUnpark loads a parked value into the take's register, once no take
	// left reads it.
	takeUnpark
)

// takeStep is one step of a loop's takes: take I, an index into the loop's
// cursors, to where To says, through spill slot Slot where parked.
type takeStep struct {
	I, Slot int
	To      takeTo
}

// takeOrder is loop c's takes in the steps a lowering emits them; false
// where they cannot be. The register binder reads a loop's takes as one
// assignment -- every source (a copy's pointer, an offset base, a sheet's
// term) read before any copy is written -- so a take whose register another
// take still reads goes after that take, and where takes each write what
// another reads, one is parked in a spill slot the binding left free until
// its register's readers have read it. Every slot taken is the stack guard's
// limit (spillSlots), the one place it fails.
func (n *Kernel) takeOrder(c int) ([]takeStep, bool) {
	l := n.Loops[c]
	var pend []int
	for i, cu := range l.Cursors {
		if cu.Take {
			pend = append(pend, i)
		}
	}
	read := func(i int) bool {
		d := n.takeWrites(l.Cursors[i])
		for _, o := range pend {
			if o != i && d > 0 && n.takeReads(l.Cursors[o], d) {
				return true
			}
		}
		return false
	}
	out := make([]takeStep, 0, len(pend))
	var parked []takeStep
	slot := n.spillsUsed()
	for len(pend) > 0 || len(parked) > 0 {
		if j := slices.IndexFunc(parked, func(p takeStep) bool { return !read(p.I) }); j >= 0 {
			out = append(out, takeStep{I: parked[j].I, Slot: parked[j].Slot, To: takeUnpark})
			parked = slices.Delete(parked, j, j+1)
			continue
		}
		to := takeOwn
		pick := slices.IndexFunc(pend, func(i int) bool { return !read(i) })
		if pick < 0 {
			pick = slices.IndexFunc(pend, func(i int) bool { return !n.takeZeroes(l.Cursors[i]) })
			if slot++; pick < 0 || slot > spillSlots {
				return nil, false
			}
			to = takePark
		}
		st := takeStep{I: pend[pick], To: to}
		if to == takePark {
			st.Slot = slot
			parked = append(parked, st)
		}
		out = append(out, st)
		pend = slices.Delete(pend, pick, pick+1)
	}
	return out, true
}

// takeZeroes reports whether take cu only zeroes an offset register.
func (n *Kernel) takeZeroes(cu Cursor) bool {
	return cu.Ptr > 0 && n.Ptrs[cu.Ptr-1].Off > 0
}

// spillsUsed is the highest spill slot the binding gave a value or a copy:
// the slots past it are free for the whole kernel.
func (n *Kernel) spillsUsed() int {
	s := 0
	for _, nd := range n.Nodes {
		s = max(s, nd.Spill)
	}
	for _, p := range n.Ptrs {
		s = max(s, p.Spill)
	}
	return s
}

// takeWrites is the register (1 + its number) take cu writes, 0 for a copy
// that lives in a spill slot.
func (n *Kernel) takeWrites(cu Cursor) int {
	switch {
	case cu.Ptr > 0 && n.Ptrs[cu.Ptr-1].Off > 0:
		return n.Ptrs[cu.Ptr-1].Off
	case cu.Ptr > 0 && n.Ptrs[cu.Ptr-1].Spill > 0:
		return 0
	case cu.Ptr > 0:
		return n.Ptrs[cu.Ptr-1].Reg
	}
	return n.Bufs[cu.Buf].Reg
}

// takeReads reports whether take cu reads register r (1 + its number): its
// source pointer's, an offset base's, or its term's. An offset's take only
// zeroes it.
func (n *Kernel) takeReads(cu Cursor, r int) bool {
	if cu.Ptr > 0 && n.Ptrs[cu.Ptr-1].Off > 0 {
		return false
	}
	if cu.Init > 0 {
		if nd := n.Nodes[cu.Init-1]; nd.Spill == 0 && nd.Reg == r {
			return true
		}
	}
	if cu.From == 0 {
		return n.Bufs[cu.Buf].Reg == r
	}
	p := n.Ptrs[cu.From-1]
	if p.Off > 0 {
		base := n.Bufs[p.Buf].Reg
		if p.From > 0 {
			base = n.Ptrs[p.From-1].Reg
		}
		return p.Off == r || base == r
	}
	return p.Spill == 0 && p.Reg == r
}
