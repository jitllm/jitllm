package composer

import (
	"sort"

	"github.com/jitllm/jitllm/composer/ir"
)

// HalfWords reads a binary16 or a bfloat16 picked from a word of halves as
// the half itself where the half's index is one value: the low half of word
// W shifted right by S, where S is 16 times the low bit of a value whose
// upper bits W counts, is the half at that value's index of the same
// storage read as halves. Rows that share a word their scales are packed
// in then read their halves side by side; a word whose two halves the
// same row holds is left as it is.
type HalfWords struct{}

func (HalfWords) Name() string { return "halfwords" }

func (p HalfWords) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return eachKernel(p.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) {
		var m *Kernel
		var g *alg
		for i := range k.Nodes {
			x, brain, ok := k.pickedHalf(i)
			if !ok || x.Op != OpShr {
				continue
			}
			word, shift := x.A, x.B
			ld := k.Nodes[word]
			if ld.Op != OpLoad || ld.Type != ir.U32 || ld.Ax != nil || ld.At > 0 || ld.Ptr > 0 || k.Bufs[ld.Buf].Half || k.Bufs[ld.Buf].Kind != BufIn {
				continue
			}
			if m == nil {
				m = k.clone()
				g = newAlg(m)
			}
			idx := g.times(g.of(ld.A), lin{"": 2})
			half, ok := g.bit16(g.of(shift))
			if !ok {
				continue
			}
			idx.add(half, 1)
			// The bit must merge into the word's index: its value the one
			// the word counts pairs of.
			merged := g.merged(idx)
			kept := false
			for m := range half {
				_, kept = merged[m]
			}
			if kept {
				continue
			}
			b := m.halfView(ld.Buf, brain)
			m.Nodes[i] = Node{Op: OpLoad, Type: ir.F32, Buf: b, A: g.buildIterLast(merged)}
		}
		if m == nil {
			return nil, false, nil
		}
		m.compact()
		return []*Kernel{m}, true, nil
	})
}

// buildIterLast is l built with the iteration of a loop holding no other
// added last where l adds it once, the form Vectorize reads as consecutive.
func (g *alg) buildIterLast(l lin) int {
	ms := make([]string, 0, len(l))
	for m := range l {
		ms = append(ms, m)
	}
	sort.Strings(ms)
	for _, m := range ms {
		ids := monoIDs(m)
		if l[m] != 1 || len(ids) != 1 || g.atoms[ids[0]].field {
			continue
		}
		it := g.atoms[ids[0]].node
		if nd := g.k.Nodes[it]; nd.Op != OpIter || len(g.k.innerLoops(nd.At)) > 0 {
			continue
		}
		rest := lin{}
		for _, r := range ms {
			if r != m {
				rest[r] = l[r]
			}
		}
		return g.k.bin(OpAdd, ir.U32, g.build(rest), it)
	}
	return g.build(l)
}

// pickedHalf is the value node i widens to a float from its low sixteen
// bits: a binary16's, or a bfloat16's bits shifted up sixteen (brain).
func (k *Kernel) pickedHalf(i int) (x Node, brain, ok bool) {
	nd := k.Nodes[i]
	switch {
	case nd.Op == OpWidenHalf:
		return k.Nodes[nd.A], false, true
	case nd.Op == OpBitcast && nd.Type == ir.F32:
		sh := k.Nodes[nd.A]
		if sh.Op != OpShl || sh.Type != ir.U32 || !k.isConst(sh.B, 16) {
			return Node{}, false, false
		}
		lo := k.Nodes[sh.A]
		if lo.Op != OpAnd || lo.Type != ir.U32 || !k.isConst(lo.B, 0xffff) {
			return Node{}, false, false
		}
		return k.Nodes[lo.A], true, true
	}
	return Node{}, false, false
}

// bit16 is s/16 where s is 16 times one bit: a constant 0 or 16, or a
// field of one bit times 16.
func (g *alg) bit16(s lin) (lin, bool) {
	if c, ok := s.constant(); ok {
		return lin{"": c / 16}, c == 0 || c == 16
	}
	if len(s) != 1 {
		return nil, false
	}
	for m, v := range s {
		ids := monoIDs(m)
		if v != 16 || len(ids) != 1 {
			return nil, false
		}
		if a := g.atoms[ids[0]]; !a.field || a.mask != 1 {
			return nil, false
		}
		return lin{m: 1}, true
	}
	return nil, false
}

// halfView is buffer b's storage read as binary16 elements, or bfloat16
// ones (brain): its extent counts its own elements, so it reaches the bytes
// its source does.
func (k *Kernel) halfView(b int, brain bool) int {
	src := k.Bufs[b]
	n := int(src.bytes() / 2)
	for i, x := range k.Bufs {
		if x.Operand == src.Operand && x.Kind == src.Kind && x.Half && x.BF16 == brain {
			k.Bufs[i].Extent = max(x.Extent, n)
			return i
		}
	}
	v := src
	v.Half, v.BF16, v.Elem, v.Shape, v.Extent = true, brain, ir.F32, nil, n
	return k.buf(v)
}
