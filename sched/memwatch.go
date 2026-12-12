package sched

// HostFree is the host memory free now and the most this process could ever
// be given, as a MemWatch reads them; 0 where the platform cannot say.
func HostFree() (free, total uint64) {
	w := NewMemWatch()
	defer w.Close()
	return w.Read()
}

// BudgetLeaving is Budget with floor bytes of the host's memory left free:
// the same eight tenths, of what is free less the floor. A floor never raises
// the budget, and a floor the host's free memory does not cover leaves the
// smallest budget there is, one byte, since zero is "unknown" to every caller.
func (g GCPlan) BudgetLeaving(floor uint64) uint64 {
	b := g.Budget()
	if floor == 0 {
		return b
	}
	free, _ := HostFree()
	if free == 0 {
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
