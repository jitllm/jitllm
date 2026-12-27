package composer

// Displace reads a load at index x+c, c a constant, at x and c elements
// past it (Node.Imm), the access's displacement: the sum is not made, and
// no register holds it from where it is made to the load. A host's
// addressing adds the displacement in the access (x86's disp32, arm64's
// unsigned offset). The kernel's constants (Consts) and a vector of indices
// are left as they are.
type Displace struct{}

func (Displace) Name() string { return "displace" }

func (p Displace) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (Displace) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	words := k.VectorWords()
	var m *Kernel
	for i, nd := range k.Nodes {
		if nd.Op != OpLoad || nd.Ax != nil || nd.Imm != 0 || words[nd.A] || k.Bufs[nd.Buf].Word > 0 || k.Bufs[nd.Buf].Operand.Kind == OperandConsts {
			continue
		}
		x, c, ok := k.addConst(nd.A)
		if !ok || c >= 1<<20 || words[x] {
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
