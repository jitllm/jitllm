package sched

// Range is blocks [Lo, Hi) of a model's block space.
type Range struct{ Lo, Hi int }

// Order is the blocks a prompt runs, as ranges of the block space in the
// order it runs them, each range's rows read by a range after it. The last
// is the range every token runs again, so past it the order goes round that
// range alone: a model with no input of rows has one range, and its order is
// the cyclic scan (NextUse).
type Order []Range

// At is a pass's place in an order: range K, block Cur of it the block
// being run, Cur one before the range's first where none of it has run.
type At struct{ K, Cur int }

// Start is the place of a pass that has run nothing: before the first block
// of the range every token runs. An empty order has no place.
func (o Order) Start() At {
	if len(o) == 0 {
		return At{K: -1}
	}
	r := o[len(o)-1]
	return At{K: len(o) - 1, Cur: r.Lo - 1}
}

// Enter is where a call running blocks from lo puts the pass at at: on in
// at's range where lo comes after the block it ran, else the first range
// after it holding lo, else at's own range run again, else the first range
// before it -- the next prompt. ok is false where no range holds lo: the
// call runs blocks the order does not state.
func (o Order) Enter(at At, lo int) (At, bool) {
	holds := func(k int) bool { return k >= 0 && k < len(o) && lo >= o[k].Lo && lo < o[k].Hi }
	if holds(at.K) && lo > at.Cur {
		return At{at.K, lo - 1}, true
	}
	for k := at.K + 1; k < len(o); k++ {
		if holds(k) {
			return At{k, lo - 1}, true
		}
	}
	if holds(at.K) {
		return At{at.K, lo - 1}, true
	}
	for k := range min(max(at.K, 0), len(o)) {
		if holds(k) {
			return At{k, lo - 1}, true
		}
	}
	return o.Start(), false
}

// Locate is the place of a pass about to run block li: in the last range
// holding it, the one a token runs again where it is one of its blocks.
func (o Order) Locate(li int) At {
	for k := len(o) - 1; k >= 0; k-- {
		if li >= o[k].Lo && li < o[k].Hi {
			return At{k, li}
		}
	}
	return o.Start()
}

// NextUse is how many blocks the order runs from at before it reaches li:
// the blocks after at's in its range, then each later range's, then round
// the last range. Never where the rest of the order does not reach li --
// a block of a range already run and not run again, or of none.
func (o Order) NextUse(li int, at At) int {
	if at.K < 0 || at.K >= len(o) {
		return Never
	}
	if r := o[at.K]; li > at.Cur && li < r.Hi {
		return li - at.Cur
	}
	d := o[at.K].Hi - at.Cur
	for _, r := range o[at.K+1:] {
		if li >= r.Lo && li < r.Hi {
			return d + li - r.Lo
		}
		d += r.Hi - r.Lo
	}
	if r := o[len(o)-1]; li >= r.Lo && li < r.Hi {
		return d + li - r.Lo
	}
	return Never
}

// EndUse is how many blocks the order runs from at before the last range
// ends: when what reads that range's last block -- the output head -- runs
// next.
func (o Order) EndUse(at At) int {
	if at.K < 0 || at.K >= len(o) {
		return Never
	}
	d := o[at.K].Hi - at.Cur
	for k := at.K + 1; k < len(o); k++ {
		d += o[k].Hi - o[k].Lo
	}
	return d
}
