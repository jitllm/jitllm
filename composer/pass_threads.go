package composer

// Threads binds a kernel's elements to threads, Group a workgroup, where
// nothing has bound them yet.
type Threads struct {
	Group int
}

func (Threads) Name() string { return "threads" }

func (p Threads) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p Threads) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	if k.Group > 0 {
		return nil, false, nil
	}
	k.Group = p.Group
	return []*Kernel{k}, true, nil
}
