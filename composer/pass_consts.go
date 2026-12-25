package composer

import (
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
)

// Consts places a kernel's float constants, zero aside, and the integer
// constants it holds in vectors in a block of words its call points to,
// each read from its word where a vector reads it: a device's instructions
// take no float immediate, and a load of the block is what a binding short
// of registers reads again where the constant is used (rematerialize),
// which an immediate is not. Each lane's index is that many words, one
// table for every read of it. The tables come first, then the integer
// words, then the float words, each in the order the code first reads
// them, each store's value evaluated its deeper operand first.
// A kernel whose constants are the words of Shared reads Shared instead,
// and a constant a block of fixed words the kernel reads holds is read
// from that block.
type Consts struct {
	Shared []uint32
}

func (Consts) Name() string { return "consts" }

func (p Consts) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return eachKernel(p.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) {
		vw := k.VectorWords()
		var at []int
		seen := map[int]bool{}
		memo := map[int]int{}
		uc := k.useCounts()
		var walk func(i int)
		walk = func(i int) {
			if seen[i] {
				return
			}
			seen[i] = true
			nd := k.Nodes[i]
			switch {
			case nd.Op == OpConst && nd.Type == ir.F32 && uint32(nd.Imm) != 0,
				nd.Op == OpConst && vw[i] && nd.Imm != 0, nd.Op == OpLanes:
				at = append(at, i)
				return
			}
			var slots [4]int
			for _, j := range k.evalOrder(&nd, memo, nil, uc, slots[:0]) {
				walk(operand(&nd, j))
			}
		}
		for _, s := range k.Stores {
			if !s.Barrier && !s.Run {
				walk(s.Val)
			}
		}
		m, at := k.fromTables(at)
		if len(at) == 0 {
			if m == k {
				return nil, false, nil
			}
			return []*Kernel{m}, true, nil
		}
		if s, ok := m.shared(p.Shared, at); ok {
			return []*Kernel{s}, true, nil
		}
		if m == k {
			m = k.clone()
		}
		b := m.buf(Buf{Kind: BufIn, Elem: ir.F32, Operand: Operand{Kind: OperandConsts, Name: k.Name + ".consts"}})
		rank := func(i int) int {
			switch nd := m.Nodes[i]; {
			case nd.Op == OpLanes:
				return 0
			case nd.Type != ir.F32:
				return 1
			}
			return 2
		}
		slices.SortStableFunc(at, func(x, y int) int { return rank(x) - rank(y) })
		slot := map[uint32]int{}
		tables := map[int64]int{}
		for _, i := range at {
			nd := m.Nodes[i]
			if nd.Op == OpLanes {
				if w, ok := tables[nd.Imm]; ok {
					m.Nodes[i] = Node{Op: OpLoad, Type: nd.Type, Buf: b, A: m.u32(w), Imm: nd.Imm, Hint: nd.Hint, Share: nd.Share}
					continue
				}
				w := len(m.Bufs[b].Words)
				tables[nd.Imm] = w
				for j := range nd.Imm {
					m.Bufs[b].Words = append(m.Bufs[b].Words, uint32(j))
					if _, ok := slot[uint32(j)]; !ok {
						slot[uint32(j)] = w + int(j)
					}
				}
				m.Nodes[i] = Node{Op: OpLoad, Type: nd.Type, Buf: b, A: m.u32(w), Imm: nd.Imm, Hint: nd.Hint, Share: nd.Share}
				continue
			}
			v := uint32(nd.Imm)
			w, ok := slot[v]
			if !ok {
				w = len(m.Bufs[b].Words)
				slot[v] = w
				m.Bufs[b].Words = append(m.Bufs[b].Words, v)
			}
			ld := Node{Op: OpLoad, Type: nd.Type, Buf: b, A: m.u32(w), Hint: nd.Hint, Share: nd.Share}
			if nd.Type == ir.F32 {
				m.Nodes[i] = ld
				continue
			}
			l := m.add(ld)
			for r := range k.Nodes {
				if !k.readsConstLoad(r, vw) {
					continue
				}
				m.mapOperands(&m.Nodes[r], func(x int) int {
					if x == i {
						return l
					}
					return x
				})
			}
		}
		return []*Kernel{m}, true, nil
	})
}

// fromTables reads each constant of at that an input of fixed words holds
// from that input: the kernel, a copy where it read one, and the constants
// left.
func (k *Kernel) fromTables(at []int) (*Kernel, []int) {
	m, left := k, []int(nil)
	for _, i := range at {
		nd := k.Nodes[i]
		b, w := -1, -1
		if nd.Op == OpConst {
			for x, bf := range k.Bufs {
				if bf.Kind != BufIn || bf.Words == nil || bf.Operand.Kind == OperandConsts {
					continue
				}
				for j, v := range bf.Words {
					if v == uint32(nd.Imm) {
						b, w = x, j
						break
					}
				}
				if b >= 0 {
					break
				}
			}
		}
		if b < 0 {
			left = append(left, i)
			continue
		}
		if m == k {
			m = k.clone()
		}
		ld := Node{Op: OpLoad, Type: nd.Type, Buf: b, A: m.u32(w), Hint: nd.Hint, Share: nd.Share}
		if nd.Type == ir.F32 {
			m.Nodes[i] = ld
			continue
		}
		l := m.add(ld)
		vw := k.VectorWords()
		for r := range k.Nodes {
			if !k.readsConstLoad(r, vw) {
				continue
			}
			m.mapOperands(&m.Nodes[r], func(x int) int {
				if x == i {
					return l
				}
				return x
			})
		}
	}
	return m, left
}

// shared reads constants at from block, where they are block's words.
func (k *Kernel) shared(block []uint32, at []int) (*Kernel, bool) {
	if block == nil {
		return nil, false
	}
	word := map[uint32]int{}
	for w := len(block) - 1; w >= 0; w-- {
		word[block[w]] = w
	}
	read := map[uint32]bool{}
	for _, i := range at {
		v := uint32(k.Nodes[i].Imm)
		if _, ok := word[v]; !ok || k.Nodes[i].Op != OpConst {
			return nil, false
		}
		read[v] = true
	}
	if len(read) != len(word) {
		return nil, false
	}
	m := k.clone()
	b := m.buf(Buf{Kind: BufIn, Elem: ir.F32, Shared: true, Words: append([]uint32(nil), block...), Operand: Operand{Kind: OperandConsts, Name: "shared.consts"}})
	for _, i := range at {
		nd := m.Nodes[i]
		m.Nodes[i] = Node{Op: OpLoad, Type: nd.Type, Buf: b, A: m.u32(word[uint32(nd.Imm)]), Hint: nd.Hint, Share: nd.Share}
	}
	return m, true
}

// readsConstLoad reports whether node r reads a word constant from the
// consts' input: a vector word, a float, or a predicate made in vector
// registers. A compare of words in the general registers keeps its
// constant, or a constant it shares with a vector compare would pull it and
// the words it compares into vector registers.
func (k *Kernel) readsConstLoad(r int, vw map[int]bool) bool {
	nd := k.Nodes[r]
	switch {
	case nd.Op == OpLoad:
		return false
	case vw[r] || nd.Type == ir.F32:
		return true
	}
	return nd.Type == ir.Pred && nd.Op != OpLess && nd.Op != OpEq
}
