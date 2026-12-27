package composer

import "github.com/jitllm/jitllm/composer/ir"

// Displace reads a load at index x+c, c a constant, at x and c elements
// past it (Node.Imm), the access's displacement: the sum is not made, and
// no register holds it from where it is made to the load. A host's
// addressing adds the displacement in the access (x86's disp32, arm64's
// unsigned offset). The kernel's constants (Consts) and a vector of indices
// are left as they are, and so is an index whose sum may wrap: the u32 x+c
// wraps where x+c past it, in the address's 64 bits, does not. x is taken
// where its bound (below) and c stay under 2^32, or where it is made only of
// counts, places and words with no difference and no constant past 2^31 in
// a sum or product (counted): no wrap made it, so its value is the index's
// less c, and the index reads inside a buffer of fewer than 2^32 elements.
type Displace struct{}

func (Displace) Name() string { return "displace" }

func (p Displace) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (Displace) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	words := k.VectorWords()
	var m *Kernel
	bound, seen := map[int]uint64{}, map[int]bool{}
	for i, nd := range k.Nodes {
		if nd.Op != OpLoad || nd.Ax != nil || nd.Imm != 0 || words[nd.A] || k.Bufs[nd.Buf].Word > 0 || k.Bufs[nd.Buf].Operand.Kind == OperandConsts {
			continue
		}
		x, c, ok := k.addConst(nd.A)
		if !ok || c >= 1<<20 || words[x] || k.below(x, bound)+uint64(c) > 1<<32-1 && !k.counted(x, seen) {
			continue
		}
		if m == nil {
			m = k.clone()
		}
		m.Nodes[i].A, m.Nodes[i].Imm = x, int64(c)
	}
	if m == nil {
		return nil, false, nil
	}
	m.forgetUses()
	return []*Kernel{m}, true, nil
}

// counted reports whether u32 node i is made of counts (iterations, a
// call's coordinates and parameters, threads, lengths), words a buffer
// holds and constants, by sums, products, shifts, quotients, remainders,
// masks, minima and maxima, with no difference and no constant of 2^31 or
// more in a sum or product: a value no wrap made, where its operands made
// none. seen memoizes it.
func (k *Kernel) counted(i int, seen map[int]bool) bool {
	if v, ok := seen[i]; ok {
		return v
	}
	seen[i] = false
	nd := k.Nodes[i]
	v := false
	if nd.Type == ir.U32 {
		switch nd.Op {
		case OpConst:
			v = uint32(nd.Imm) < 1<<31
		case OpIter, OpCoord, OpParam, OpThread, OpLength, OpSpan, OpLoad:
			v = true
		case OpAdd, OpMul, OpMin, OpMax, OpOr:
			v = k.counted(nd.A, seen) && k.counted(nd.B, seen)
		case OpShl, OpShr, OpDiv, OpRem, OpAnd:
			// The right operand counts, places or masks: it makes no wrap.
			v = k.counted(nd.A, seen)
		}
	}
	seen[i] = v
	return v
}
