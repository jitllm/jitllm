package sched

// HostFree is the host memory free now and the most this process could ever
// be given, as a MemWatch reads them; 0 where the platform cannot say.
func HostFree() (free, total uint64) {
	w := NewMemWatch()
	defer w.Close()
	return w.Read()
}

// BudgetLeaving is Budget with keep of the host's memory left free (a share
// is of the total HostFree reports): the same eight tenths, of what is free less the floor. A floor never raises
// the budget, and a floor the host's free memory does not cover leaves the
// smallest budget there is, one byte, since zero is "unknown" to every caller.
func (g GCPlan) BudgetLeaving(keep Mem) uint64 {
	b := g.Budget()
	if keep.Zero() {
		return b
	}
	free, total := HostFree()
	return g.budgetLeaving(b, free, total, keep)
}

// budgetLeaving is BudgetLeaving over a budget and the host's free and total
// memory read once, by the caller.
func (g GCPlan) budgetLeaving(b, free, total uint64, keep Mem) uint64 {
	floor := keep.Of(total)
	if keep.Zero() || free == 0 || floor == 0 {
		return b
	}
	s := uint64(1)
	if free > floor {
		s = max((free-floor)/10*8, 1)
	}
	if cap := g.Cap(); cap > 0 && cap < s {
		s = cap
	}
	if b == 0 {
		return s
	}
	return min(b, s)
}
