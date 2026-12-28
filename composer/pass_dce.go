package composer

import "slices"

// DeadStores drops the stores that no kernel of the part reads: of a
// decomposition's temporaries, and of the graph's values it does not hand
// back -- a norm's float row once its consumers read the int8 form a
// producer makes from the row's inputs.
type DeadStores struct{}

func (DeadStores) Name() string { return "deadstores" }

func (p DeadStores) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return p.applySide(ks, d, side{})
}

func (p DeadStores) applySide(ks []*Kernel, d Device, sd side) ([]*Kernel, error) {
	read := map[Operand]bool{}
	for _, k := range ks {
		for i, ok := range k.Live() {
			if nd := &k.Nodes[i]; ok && nd.Op == OpLoad {
				read[k.Bufs[nd.Buf].Operand] = true
			}
		}
		for _, l := range k.Loops {
			for _, c := range l.Cursors {
				read[k.Bufs[c.Buf].Operand] = true
			}
		}
	}
	return eachKernelPar(p.Name(), ks, sd, func(k *Kernel) ([]*Kernel, bool, error) {
		var keep []Store
		for _, s := range k.Stores {
			if !s.Barrier && !s.Run {
				if o := k.Bufs[s.Buf].Operand; (o.Temp || o.Kind == OperandValue && !o.Out) && !read[o] && k.Bufs[s.Buf].Kind != BufShared {
					continue
				}
			}
			keep = append(keep, s)
		}
		if len(keep) == len(k.Stores) {
			return nil, false, nil
		}
		if !slices.ContainsFunc(keep, func(s Store) bool { return !s.Barrier }) {
			return nil, true, nil
		}
		m := k.clone()
		m.Stores = keep
		return []*Kernel{m}, true, nil
	})
}

// Live is the nodes k's stores and loop counts reach, by node.
func (k *Kernel) Live() []bool {
	seen := make([]bool, len(k.Nodes))
	var stackBuf [64]int
	stack := stackBuf[:0]
	var buf [3]int
	walk := func(root int) {
		stack = append(stack[:0], root)
		for len(stack) > 0 {
			i := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if seen[i] {
				continue
			}
			seen[i] = true
			stack = append(stack, k.args(i, &buf)...)
		}
	}
	for i := range k.Stores {
		if s := &k.Stores[i]; !s.Barrier && !s.Run {
			for a := range k.storeReads(s) {
				walk(a)
			}
		}
	}
	for _, l := range k.Loops {
		if l.Count > 0 {
			walk(l.Count - 1)
		}
		for _, cu := range l.Cursors {
			if cu.Init > 0 {
				walk(cu.Init - 1)
			}
		}
	}
	return seen
}
