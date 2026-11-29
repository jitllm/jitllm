package composer

import "github.com/jitllm/jitllm/composer/ir"

// AxisJam gives each lane up to Run consecutive elements of a phase's axis
// wider than a warp whose loop holds a reduction over positions alone -- a
// decode attention's weighted sum of the values: the axis loop takes a
// trip for every Run of its elements, and the reduction's folds and the
// axis loop's stores a copy for each element of a trip. A lane then reads
// its elements' words of a position side by side, where the lowering reads
// them as one access, and the position's weight once for all of them.
type AxisJam struct {
	Run int
}

func (AxisJam) Name() string { return "axisjam" }

func (p AxisJam) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	if p.Run < 2 || d.Lanes < 2 {
		return ks, nil
	}
	return eachKernel(p.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) {
		if !k.Work || k.Running != nil {
			return nil, false, nil
		}
		m := k.clone()
		changed := false
		for c := range m.Loops {
			l := m.Loops[c]
			if l.Parent >= 0 || l.Range || l.Bound != Unbound || l.Count != 0 || l.Trip <= d.Lanes {
				continue
			}
			inner := m.innerLoops(c)
			if len(inner) != 1 || !m.Loops[inner[0]].Range || m.hasInner(inner[0]) || m.storesAt(inner[0]) || len(m.foldsOf(inner[0])) == 0 {
				continue
			}
			E := 1
			for E*2 <= p.Run && l.Trip%(E*2*d.Lanes) == 0 {
				E *= 2
			}
			if E < 2 {
				continue
			}
			if m.jamAxis(c, inner[0], E) {
				changed = true
			}
		}
		if !changed {
			return nil, false, nil
		}
		m.compact()
		return []*Kernel{m}, true, nil
	})
}

// jamAxis runs loop c E elements a trip, inner loop in's folds and c's
// stores a copy an element. It reports false, k unchanged, where something
// but c's stores reads the folds or c's iteration.
func (k *Kernel) jamAxis(c, in, E int) bool {
	U := ir.U32
	its := k.itersOf(c)
	folds := k.foldsOf(in)
	old := map[int]bool{}
	for _, i := range its {
		old[i] = true
	}
	for _, f := range folds {
		old[f] = true
	}
	seen := map[int]bool{}
	for _, s := range k.Stores {
		if s.At == c && (s.Tile || s.Ptr != 0 || s.Touch) {
			return false
		}
		if s.Barrier || s.Run || s.At == c {
			continue
		}
		for _, a := range k.storeArgs(&s) {
			if k.readsIn(*a, old, seen) {
				return false
			}
		}
	}
	for _, l := range k.Loops {
		for _, x := range []int{l.Count, l.Span, l.Elem, l.End} {
			if x > 0 && k.readsIn(x-1, old, seen) {
				return false
			}
		}
	}
	it := k.add(Node{Op: OpIter, At: c, Type: U})
	subs := make([]map[int]int, E)
	for e := range subs {
		at := k.bin(OpAdd, U, k.bin(OpMul, U, it, k.u32(E)), k.u32(e))
		sub := map[int]int{}
		for _, o := range its {
			sub[o] = at
		}
		for _, f := range folds {
			sub[f] = k.add(k.Nodes[f])
		}
		subs[e] = sub
	}
	for _, sub := range subs {
		memo := map[int]int{}
		for _, f := range folds {
			a := k.copyMemo(k.Nodes[f].A, sub, memo)
			b := k.copyMemo(k.Nodes[f].B, sub, memo)
			nf := sub[f]
			k.Nodes[nf].A, k.Nodes[nf].B = a, b
		}
	}
	var out []Store
	for _, s := range k.Stores {
		if s.At != c || s.Barrier || s.Run {
			out = append(out, s)
			continue
		}
		for _, sub := range subs {
			memo := map[int]int{}
			ns := s
			ns.Val = k.copyMemo(s.Val, sub, memo)
			if s.Ax != nil {
				ns.Ax = nil
				for _, a := range s.Ax {
					ns.Ax = append(ns.Ax, k.copyMemo(a, sub, memo))
				}
			} else {
				ns.Ix = k.copyMemo(s.Ix, sub, memo)
			}
			out = append(out, ns)
		}
	}
	k.Stores = out
	k.Loops[c].Trip /= E
	return true
}

// readsIn reports whether node i is or reads a node of set, through the
// steps of the folds it reads.
func (k *Kernel) readsIn(i int, set, seen map[int]bool) bool {
	if set[i] {
		return true
	}
	if seen[i] {
		return false
	}
	seen[i] = true
	nd := k.Nodes[i]
	for _, a := range k.Operands(&nd) {
		if k.readsIn(*a, set, seen) {
			return true
		}
	}
	return false
}
