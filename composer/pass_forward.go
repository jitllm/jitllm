package composer

// Forward replaces a workgroup kernel's read of what it stored earlier at
// the element's end, at the same place of the same buffer, with the stored
// value.
type Forward struct{}

func (Forward) Name() string { return "forward" }

func (p Forward) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return eachKernel(p.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) {
		if !k.Work {
			return nil, false, nil
		}
		m := k.clone()
		changed := false
		var w loadWalk
		for i, s := range m.Stores {
			if s.Barrier || s.Run || s.At != -1 {
				continue
			}
			for j := i + 1; j < len(m.Stores); j++ {
				t := m.Stores[j]
				if t.Barrier || t.Run {
					continue
				}
				o := m.Bufs[s.Buf].Operand
				if m.Bufs[t.Buf].Operand == o && m.samePlace(s, t) {
					break
				}
				for _, root := range m.storeArgs(&t) {
					for _, l := range m.loadsFrom(*root, o, &w) {
						if m.placeOf(l, s) {
							m.redirect(l, s.Val, s.Val)
							changed = true
						}
					}
				}
			}
		}
		if !changed {
			return nil, false, nil
		}
		return []*Kernel{m}, true, nil
	})
}

// loadWalk is a walk's buffers, kept by its caller across the walks of one
// pass. loadsFrom is called once a fold an operand inside a pass's loops,
// and allocated a seen array of every node, a stack and a result on each
// call: it was a quarter of a form's allocations. One set serves them all,
// because no caller holds a result past its own loop and nothing a caller
// runs inside that loop walks again. Allocation in a pass is not only its
// own cost -- the collector's concurrent mark runs on the cores the pass is
// using, which is why composing wider bought so much less than it looked.
type loadWalk struct {
	out, stack []int
	seen       []bool
}

// reset readies w for a walk of n nodes from root.
func (w *loadWalk) reset(n, root int) {
	if cap(w.seen) < n {
		w.seen = make([]bool, n)
	} else {
		w.seen = w.seen[:n]
		clear(w.seen)
	}
	w.out, w.stack = w.out[:0], append(w.stack[:0], root)
}

// loadsFrom is the loads of operand o node root reads.
func (k *Kernel) loadsFrom(root int, o Operand, w *loadWalk) []int {
	w.reset(len(k.Nodes), root)
	out, seen, stack := w.out, w.seen, w.stack
	var buf [3]int
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[i] {
			continue
		}
		seen[i] = true
		nd := &k.Nodes[i]
		if nd.Op == OpLoad && k.Bufs[nd.Buf].Operand == o {
			out = append(out, i)
		}
		// Pushed last first, so the walk visits them in order: the loads
		// come out as a recursive walk found them.
		ops := k.args(i, &buf)
		for j := len(ops) - 1; j >= 0; j-- {
			stack = append(stack, ops[j])
		}
	}
	// Back to w, so the next walk of this pass starts at the capacity this
	// one reached.
	w.out, w.stack = out, stack
	return out
}

// placeOf reports whether load l reads where store s writes.
func (k *Kernel) placeOf(l int, s Store) bool {
	nd := k.Nodes[l]
	if s.Ax != nil {
		if len(nd.Ax) != len(s.Ax) {
			return false
		}
		for i := range s.Ax {
			if !k.same(nd.Ax[i], s.Ax[i]) {
				return false
			}
		}
		return true
	}
	return nd.Ax == nil && k.same(nd.A, s.Ix)
}

func (k *Kernel) samePlace(s, t Store) bool {
	if (s.Ax == nil) != (t.Ax == nil) || len(s.Ax) != len(t.Ax) {
		return false
	}
	if s.Ax == nil {
		return k.same(s.Ix, t.Ix)
	}
	for i := range s.Ax {
		if !k.same(s.Ax[i], t.Ax[i]) {
			return false
		}
	}
	return true
}

// same reports whether nodes a and b of k compute the same value: the
// same node, or the same operation of the same operands.
func (k *Kernel) same(a, b int) bool {
	if a == b {
		return true
	}
	x, y := k.Nodes[a], k.Nodes[b]
	if x.Op != y.Op || x.Type != y.Type || x.Imm != y.Imm || x.At != y.At || x.Buf != y.Buf ||
		x.Op == OpFold || x.Op == OpLoad || x.Op == OpExchange || x.Op == OpGroupSum || x.Op == OpGroupMax {
		return false
	}
	if x.Op == OpConst || x.Op == OpCoord || x.Op == OpIter || x.Op == OpThread {
		return x.A == y.A
	}
	// args fills a buffer of this frame's and returns a slice of it, where
	// Operands returns a fresh []*int every call. same is recursive, so
	// that was an allocation an edge: it was 22% of a form's allocations
	// outright and the largest share of Operands' own 39%.
	var xb, yb [3]int
	xa, ya := k.args(a, &xb), k.args(b, &yb)
	if len(xa) != len(ya) {
		return false
	}
	for i := range xa {
		if !k.same(xa[i], ya[i]) {
			return false
		}
	}
	return true
}
