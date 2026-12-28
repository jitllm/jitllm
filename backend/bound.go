package backend

import "github.com/jitllm/jitllm/composer/ir"

// unbound reports whether k, a build of which spilled spill bytes a thread
// under its launch bound (ir.Kernel.Resident, .minnctapersm), is compiled
// again without it: the bound holds a thread's registers to what one wave
// of the grid leaves it, which is the composer's choice of a wave, and a
// spill is device memory every trip reads. A kernel with a grid barrier
// keeps its bound: its grid's residency rests on it (RULE 13).
func unbound(k *ir.Kernel, spill int) bool {
	return spill > 0 && k.Resident > 0 && !k.GridSync()
}

// withoutBound is k without its launch bound.
func withoutBound(k *ir.Kernel) *ir.Kernel {
	free := *k
	free.Resident = 0
	return &free
}
