package ir

// SharedInPlace is Validate's in-place refusal over parameters that are bound
// to one buffer: buf[p] names the buffer parameter p is bound to, and two
// parameters naming one buffer are one buffer to the refusal. A grid barrier
// and a dependency task end a phase, as they do in Validate, and so does a
// workgroup barrier where the launch is one workgroup (oneGroup): every
// thread then waits for every write before it. It reports the first pair,
// read through r and written through w in one phase, r != w; one parameter
// read and written is Validate's to refuse.
func (k *Kernel) SharedInPlace(buf []int, oneGroup bool) (r, w int, found bool) {
	n := min(len(buf), maxParams)
	var loaded, stored [maxParams]bool
	check := func() (int, int, bool) {
		for a := range n {
			for b := range n {
				if a != b && buf[a] == buf[b] && loaded[a] && stored[b] {
					return a, b, true
				}
			}
		}
		return 0, 0, false
	}
	for _, o := range k.Ops {
		switch o.Kind {
		case OpBarrier, OpGridBarrier, OpDepTask:
			if o.Kind == OpBarrier && !oneGroup {
				continue
			}
			if r, w, ok := check(); ok {
				return r, w, true
			}
			loaded, stored = [maxParams]bool{}, [maxParams]bool{}
		case OpLoad, OpLoadV:
			if p := k.paramOf(o.Args[0]); p >= 0 && p < n {
				loaded[p] = true
			}
		case OpStore, OpStoreV:
			if p := k.paramOf(o.Args[0]); p >= 0 && p < n {
				stored[p] = true
			}
		}
	}
	return check()
}
