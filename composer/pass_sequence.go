package composer

import "slices"

// ConstRuns loads, outside every loop, the constants of a run of
// operations that each read one constant just before the run.
type ConstRuns struct{}

func (ConstRuns) Name() string { return "construns" }

func (p ConstRuns) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p ConstRuns) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return refineKernel(k, (*Kernel).constRuns)
}

// ConstSiblings loads, outside every loop, a constant one operation reads
// before the values that operation's reader reads beside it.
type ConstSiblings struct{}

func (ConstSiblings) Name() string { return "constsiblings" }

func (p ConstSiblings) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return applyKernels(p, ks, d)
}

func (p ConstSiblings) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return refineKernel(k, (*Kernel).constsBeforeSiblings)
}

// CursorOrder orders each loop's cursors: a buffer it stores to through its
// own address first, then in the order its code first reaches them.
type CursorOrder struct{}

func (CursorOrder) Name() string { return "cursororder" }

func (p CursorOrder) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p CursorOrder) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return refineKernel(k, (*Kernel).orderCursors)
}

// refineKernel is k with f applied to a copy of its sequence and cursors,
// recorded where that changed either.
func refineKernel(k *Kernel, f func(*Kernel)) ([]*Kernel, bool, error) {
	if k.Seq == nil {
		return nil, false, nil
	}
	m := k.clone()
	f(m)
	changed := !slices.Equal(m.Seq, k.Seq)
	for c := range m.Loops {
		changed = changed || !slices.Equal(m.Loops[c].Cursors, k.Loops[c].Cursors)
	}
	if !changed {
		return nil, false, nil
	}
	return []*Kernel{m}, true, nil
}

// ZerosPerLoop makes a float zero read in several loops in each of them,
// where it is first read there.
type ZerosPerLoop struct{}

func (ZerosPerLoop) Name() string { return "zerosperloop" }

func (p ZerosPerLoop) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p ZerosPerLoop) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return refineKernel(k, (*Kernel).zerosPerLoop)
}

// CopiesAside copies aside each value a later value of its Share label
// overwrites while it is still read.
type CopiesAside struct{}

func (CopiesAside) Name() string { return "copiesaside" }

func (p CopiesAside) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p CopiesAside) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return refineKernel(k, (*Kernel).copiesAside)
}

// FoldsAside copies aside a vector fold read in its loop after its step is
// made: the step takes the fold's register, so a reader after it would see
// the next trip's value (a counter whose step another value of the trip
// reads, as a top k's place and the place after it).
type FoldsAside struct{}

func (FoldsAside) Name() string { return "foldsaside" }

func (p FoldsAside) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p FoldsAside) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return refineKernel(k, (*Kernel).foldsAside)
}

// LateWords loads each address word only accesses after every loop read
// where the first of them is, in a kernel with no tile pass.
type LateWords struct{}

func (LateWords) Name() string { return "latewords" }

func (p LateWords) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p LateWords) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return refineKernel(k, (*Kernel).lateWords)
}
