package composer

import (
	"math/bits"

	"github.com/jitllm/jitllm/composer/ir"
)

// Periods runs a loop of sums a whole period of its iteration a trip,
// where the loop indexes by the iteration's low bits and the rest apart --
// a block's sub-blocks, each with its own scale picked from words the block
// shares: the iteration masked to under 2^n, shifted right by n, or its
// remainder or quotient by 2^n, makes the period 2^n, at most Most. Each
// trip then steps the sums once for each position of the period, in order
// (Unroll's unrollBy), and the period's position is a constant in each, so
// what was picked by the low bits is a fixed word and offset. A loop that
// gathers a table's entries at its lanes' own indices (a grid's codes) runs
// a period up to Gathered: its fields' addresses are scalar arithmetic a
// trip, which a constant position removes, where a loop of loads alone
// keeps its trip short. A form the registers refuse gives that up first
// (Kernel.Unstretched), before its rows a call.
type Periods struct {
	Most, Gathered int
}

func (Periods) Name() string { return "periods" }

func (p Periods) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p Periods) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	var m *Kernel
	for c := range k.Loops {
		l := k.Loops[c]
		if l.Count > 0 || l.Lanes > 0 || l.Range || l.Trip < 2 || k.hasInner(c) || k.storesAt(c) || len(k.foldsOf(c)) == 0 {
			continue
		}
		most := p.Most
		if p.Gathered > most && !k.Unstretched && k.gathersIn(c) {
			most = p.Gathered
		}
		u := k.period(c, most)
		if u < 2 || l.Trip%u != 0 {
			continue
		}
		if m == nil {
			m = k.clone()
		}
		m.unrollBy(c, u)
		m.Stretched = m.Stretched || u > p.Most
	}
	if m == nil {
		return nil, false, nil
	}
	m.compact()
	return []*Kernel{m}, true, nil
}

// gathersIn reports whether loop c's trips gather.
func (k *Kernel) gathersIn(c int) bool {
	for _, i := range k.bodyOf(c) {
		if k.Nodes[i].Op == OpGather {
			return true
		}
	}
	return false
}

// period is the longest period, a power of two at most most, that loop c's
// iteration is read by: masked, shifted right, or divided by a power of
// two, the iteration scaled first by a power of two (a bit offset of a
// block's sub-block) and offset by words loop c does not move, or not;
// 1 for none.
func (k *Kernel) period(c, most int) int {
	scaled := map[int]int{}
	for _, it := range k.itersOf(c) {
		scaled[it] = 0
	}
	for i, nd := range k.Nodes {
		if nd.Type != ir.U32 {
			continue
		}
		switch nd.Op {
		case OpMul, OpShl:
			s, ok := scaled[nd.A]
			n, pow := k.powerOfTwo(nd.B)
			if nd.Op == OpShl {
				b := k.Nodes[nd.B]
				n, pow = int(b.Imm), b.Op == OpConst && b.Imm > 0 && b.Imm < 31
			}
			if ok && pow {
				scaled[i] = s + n
			}
		case OpAdd:
			if s, ok := scaled[nd.A]; ok && !k.Varies(nd.B, c) {
				scaled[i] = s
			} else if s, ok := scaled[nd.B]; ok && !k.Varies(nd.A, c) {
				scaled[i] = s
			}
		}
	}
	u := 1
	for _, nd := range k.Nodes {
		s, ok := scaled[nd.A]
		if !ok {
			continue
		}
		b := k.Nodes[nd.B]
		if b.Op != OpConst || b.Imm <= 0 {
			continue
		}
		var n int64
		switch nd.Op {
		case OpAnd:
			if b.Imm&(b.Imm+1) == 0 {
				n = b.Imm + 1
			}
		case OpShr:
			if b.Imm < 31 {
				n = 1 << b.Imm
			}
		case OpRem, OpDiv:
			if b.Imm&(b.Imm-1) == 0 {
				n = b.Imm
			}
		}
		n >>= s
		if n > 1 && n <= int64(most) && int(n) > u {
			u = int(n)
		}
	}
	return 1 << (bits.Len(uint(u)) - 1)
}
