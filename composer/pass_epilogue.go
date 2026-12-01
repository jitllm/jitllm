package composer

import "slices"

// Epilogue runs a map in the workgroup kernel before it where the kernel's
// last step writes each element of the map's space whole -- a store of the
// kernel's own, after every barrier, at the element's coordinates -- and the
// map reads that output only at its own element: the map's value computed
// from the stored value where the store is, its stores the kernel's, and
// the kernel's own store kept only where a later kernel reads it. A kernel
// CallRows would refuse is not made: a map binding the history runs on its
// own rather than in a workgroup kernel that combines across threads.
type Epilogue struct{}

func (Epilogue) Name() string { return "epilogue" }

func (p Epilogue) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	out := append([]*Kernel(nil), ks...)
	for i := 0; i+1 < len(out); i++ {
		w, m := out[i], out[i+1]
		tail, ok := epilogueOf(w, m)
		if !ok {
			continue
		}
		o := w.Bufs[tail[0].Buf].Operand
		f := w.clone()
		var add []Store
		for _, last := range tail {
			leaf := func(_ int, nd Node) (int, bool) {
				switch {
				case nd.Op == OpCoord:
					return last.Ax[nd.A], true
				case nd.Op == OpLoad && m.Bufs[nd.Buf].Operand == o:
					return last.Val, true
				}
				return 0, false
			}
			for _, s := range m.Stores {
				ns := Store{Buf: f.bufLike(m.Bufs[s.Buf]), At: -1, Val: copyInto(f, m, s.Val, leaf)}
				if s.Ax != nil {
					for _, a := range s.Ax {
						ns.Ax = append(ns.Ax, copyInto(f, m, a, leaf))
					}
				} else {
					ns.Ix = copyInto(f, m, s.Ix, leaf)
				}
				add = append(add, ns)
			}
		}
		if soleReader(out, m, o) {
			f.Stores = f.Stores[:len(f.Stores)-len(tail)]
		}
		f.Stores = append(f.Stores, add...)
		f.Name = w.Name + "+" + m.Name
		f.Passes = append(append([]string(nil), w.Passes...), p.Name())
		f.compact()
		if f.callRowsRefuses() {
			continue
		}
		out[i] = f
		out = append(out[:i+1], out[i+2:]...)
	}
	return out, nil
}

// epilogueOf is the stores of workgroup kernel w after its last barrier,
// each an element of the operand map m reads, where m is one the epilogue
// runs in w: one a thread, or each of the rows and outputs a thread holds
// (groupSplitRows), the map run once for each.
func epilogueOf(w, m *Kernel) ([]Store, bool) {
	n := lastSteps(w)
	if !w.Work || m.Work || n == 0 || !epilogueCandidate(w, m) {
		return nil, false
	}
	tail := w.Stores[len(w.Stores)-n:]
	for _, s := range tail {
		if s.Run || s.At != -1 || s.Ax == nil || w.Bufs[s.Buf].Operand != w.Bufs[tail[0].Buf].Operand {
			return nil, false
		}
	}
	return tail, true
}

// epilogueCandidate says map m reads what kernel w stores last, at its own
// coordinates and over w's store's shape: the map the epilogue runs in w
// once w is a workgroup kernel.
func epilogueCandidate(w, m *Kernel) bool {
	if m.Kind != PrimMap || len(m.Loops) != 0 || m.Part != w.Part || len(w.Stores) == 0 {
		return false
	}
	last := w.Stores[len(w.Stores)-1]
	if last.Ax == nil {
		return false
	}
	o := w.Bufs[last.Buf].Operand
	return slices.Equal(w.Bufs[last.Buf].Shape, m.Space) && readsOwn(m, o) && !w.reads(o)
}

// lastSteps is the stores of k after its last barrier: more than one where
// each of its threads writes several rows or outputs (groupSplitRows).
func lastSteps(k *Kernel) int {
	n := 0
	for i := len(k.Stores) - 1; i >= 0 && !k.Stores[i].Barrier; i-- {
		n++
	}
	return n
}

// readsOwn reports whether map m reads o, and only at its own coordinates.
func readsOwn(m *Kernel, o Operand) bool {
	any := false
	for _, nd := range m.Nodes {
		if nd.Op != OpLoad || m.Bufs[nd.Buf].Operand != o {
			continue
		}
		if len(nd.Ax) != len(m.Space) {
			return false
		}
		for a, x := range nd.Ax {
			if m.Nodes[x].Op != OpCoord || m.Nodes[x].A != a {
				return false
			}
		}
		any = true
	}
	return any
}
