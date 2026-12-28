package composer

import (
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
)

// Prefetch carries an indirection's table reads from trip to trip: a load a
// loop's trip changes, of the trip alone, that another load's index reads
// is loaded for the first trip before the loop and for the next one in each
// trip; a kernel of a kind in Except is left as it is. With Staged set it
// carries instead, in a kernel of a kind in Staged alone, every load of
// device memory the trip of a loop every thread takes together reads, the
// last trip's next its own: what a trip stages into workgroup memory is in
// registers before the trip ahead of it multiplies. A sum over a weight
// matrix a split can still cut is left to it: a carried load is a second
// fold of its loop.
type Prefetch struct {
	Staged, Except []PrimKind
}

func (Prefetch) Name() string { return "prefetch" }

func (p Prefetch) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p Prefetch) Kernel(n *Kernel, d Device) ([]*Kernel, bool, error) {
	plain := len(p.Staged) == 0 && !slices.Contains(p.Except, n.Kind) && !cuttable(n)
	if !plain && !slices.Contains(p.Staged, n.Kind) || !n.prefetches(!plain) {
		return nil, false, nil
	}
	m := n.clone()
	ok := false
	if plain {
		ok = m.prefetch()
	} else {
		ok = m.prefetchStaged()
	}
	if !ok {
		return nil, false, nil
	}
	return []*Kernel{m}, true, nil
}

func cuttable(n *Kernel) bool {
	_, _, ok := sums(n)
	return ok && !n.Work && readsMatrix(n)
}

// prefetches reports whether prefetch (prefetchStaged where staged) would
// carry a load: the first it carries is decided by the kernel as it stands,
// so a kernel it carries none of is not copied to find that out.
func (n *Kernel) prefetches(staged bool) bool {
	var feeds []bool
	if !staged {
		feeds = n.feedsLoads()
	}
	for c, l := range n.Loops {
		if n.iterOf(c) < 0 || staged && (!l.Uniform || l.Spread || l.Trip < 2) {
			continue
		}
		for i := range n.Nodes {
			if n.prefetchLoad(i, c, staged, feeds) {
				return true
			}
		}
	}
	return false
}

// feedsLoads is the nodes a load's index reads, through other loads' indices.
func (n *Kernel) feedsLoads() []bool {
	feeds := make([]bool, len(n.Nodes))
	for i := range n.Nodes {
		if nd := &n.Nodes[i]; nd.Op == OpLoad {
			for a := range n.Reads(nd) {
				n.mark(a, feeds)
			}
		}
	}
	return feeds
}

// prefetchLoad reports whether load i is carried from trip to trip of loop c:
// a load a trip changes, of the trip alone, that feeds another load's index
// (staged: that is not in workgroup memory).
func (n *Kernel) prefetchLoad(i, c int, staged bool, feeds []bool) bool {
	nd := &n.Nodes[i]
	if nd.Op != OpLoad {
		return false
	}
	if staged && n.Bufs[nd.Buf].Kind == BufShared || !staged && (i >= len(feeds) || !feeds[i]) {
		return false
	}
	return n.Varies(i, c) && n.addressOfIteration(nd, c)
}

func (n *Kernel) prefetch() bool {
	feeds := n.feedsLoads()
	changed := false
	for c := range n.Loops {
		it := n.iterOf(c)
		if it < 0 {
			continue
		}
		for i := range n.Nodes {
			nd := n.Nodes[i]
			if !n.prefetchLoad(i, c, false, feeds) {
				continue
			}
			first := n.copyOf(i, map[int]int{it: n.u32(0)})
			next := n.copyOf(i, map[int]int{it: n.bin(OpAdd, ir.U32, it, n.u32(1))})
			f := n.add(Node{Op: OpFold, At: c, Type: nd.Type, A: next, B: first})
			n.redirect(i, f, f)
			changed = true
		}
	}
	return changed
}

func (n *Kernel) prefetchStaged() bool {
	changed := false
	for c, l := range n.Loops {
		it := n.iterOf(c)
		if it < 0 || !l.Uniform || l.Spread || l.Trip < 2 {
			continue
		}
		ahead := n.bin(OpMin, ir.U32, n.bin(OpAdd, ir.U32, it, n.u32(1)), n.u32(l.Trip-1))
		for i := range n.Nodes {
			nd := n.Nodes[i]
			if !n.prefetchLoad(i, c, true, nil) {
				continue
			}
			first := n.copyOf(i, map[int]int{it: n.u32(0)})
			next := n.copyOf(i, map[int]int{it: ahead})
			f := n.add(Node{Op: OpFold, At: c, Type: nd.Type, A: next, B: first})
			n.redirect(i, f, f)
			changed = true
		}
	}
	return changed
}

// mark marks node i and what it reads, through loads' indices.
func (n *Kernel) mark(i int, seen []bool) {
	if seen[i] {
		return
	}
	seen[i] = true
	nd := &n.Nodes[i]
	if nd.Op == OpFold {
		return
	}
	for a := range n.Reads(nd) {
		n.mark(a, seen)
	}
}

// ofIteration reports whether node i reads no fold of loop c and no
// iteration but c's and those of the loops around it: what a copy of it
// before loop c can read.
func (n *Kernel) ofIteration(i, c int) bool {
	nd := n.Nodes[i]
	switch nd.Op {
	case OpFold:
		return !n.within(nd.At, c)
	case OpIter:
		return n.within(c, nd.At)
	}
	for a := range n.Reads(&nd) {
		if !n.ofIteration(a, c) {
			return false
		}
	}
	return true
}

// addressOfIteration reports whether load nd's address reads no fold of
// loop c.
func (n *Kernel) addressOfIteration(nd *Node, c int) bool {
	for a := range n.Reads(nd) {
		if !n.ofIteration(a, c) {
			return false
		}
	}
	return true
}
