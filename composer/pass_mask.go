package composer

import "github.com/jitllm/jitllm/composer/ir"

// Mask zeroes what a loop over positions reads past the live span of a
// buffer the kernel wrote, where its binding gives a position to another
// thread than the loop that wrote it: such a place holds what no trip of
// this step wrote. The buffer is workgroup memory, or a storage the kernel
// both writes and reads, as it is where no pass staged it.
type Mask struct{}

func (Mask) Name() string { return "mask" }

func (p Mask) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return eachKernel(p.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) {
		if !k.Work {
			return nil, false, nil
		}
		m := k.clone()
		changed := false
		var lw loadWalk
		// A load several folds read (one position's weight, read for each
		// element a lane holds) is masked once.
		masked := map[int]bool{}
		for c, l := range m.Loops {
			if !l.Range || l.Span == 0 {
				continue
			}
			for b := range m.Bufs {
				w, ok := m.writer(b, c)
				if !ok || sameThreads(m.Loops[w].Bound, l.Bound) {
					continue
				}
				for _, f := range m.foldsOf(c) {
					for _, ld := range m.loadsFrom(m.Nodes[f].A, m.Bufs[b].Operand, &lw) {
						nd := m.Nodes[ld]
						if masked[ld] || !m.holds(nd.Buf, b) || len(nd.Ax) < 2 {
							continue
						}
						// The position is the last axis, under the clamp a
						// staging put on it.
						j := nd.Ax[len(nd.Ax)-1]
						if m.Nodes[j].Op == OpMin {
							j = m.Nodes[j].A
						}
						live := m.add(Node{Op: OpLess, Type: ir.Pred, A: j, B: l.Span - 1})
						v := m.add(nd)
						masked[v] = true
						m.Nodes[ld] = Node{Op: OpSelect, Type: nd.Type, A: live, B: v, C: m.f32(0)}
						changed = true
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

// writer is the last loop before loop c that stores into buffer b,
// workgroup memory or the kernel's output.
func (k *Kernel) writer(b, c int) (int, bool) {
	if k.Bufs[b].Kind == BufIn {
		return 0, false
	}
	w := -1
	for _, s := range k.Stores {
		if s.Run && s.At == c || !s.Barrier && !s.Run && s.At == c {
			break
		}
		if !s.Barrier && !s.Run && s.Buf == b && s.At >= 0 {
			w = s.At
		}
	}
	return w, w >= 0
}

// holds reports whether a load from buffer l reads what buffer b holds: b
// itself, or the input binding of the storage b writes.
func (k *Kernel) holds(l, b int) bool {
	return l == b || k.Bufs[b].Kind == BufOut && k.Bufs[l].Kind == BufIn && k.Bufs[l].Operand == k.Bufs[b].Operand
}

// sameThreads reports whether two bindings give a position the same thread.
func sameThreads(a, b Bound) bool {
	thread := func(x Bound) bool { return x == BoundRuns || x == BoundSpread }
	return thread(a) == thread(b)
}
