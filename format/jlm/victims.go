package jlm

// victims is a view's resident expert pages in the order EvictsBefore takes
// them, least recently used first and then the lower page: a binary heap on
// (used, page), so a page-in finds its victim among the few smallest pages
// rather than reading every page of the file.
type victims struct {
	h  []int32
	at []int32 // a page's place in h plus one; 0 where it is not in h
	// open is first's frontier, kept so that a search allocates nothing.
	open []int32
	// visited counts the pages a victim search has read (Frames.Visited).
	visited int64
}

func (v *victims) less(used []uint64, a, b int32) bool {
	return used[a] < used[b] || used[a] == used[b] && a < b
}

// add puts page i, one of n, in the heap; where it is in already, its place
// follows its use.
func (v *victims) add(used []uint64, n, i int) {
	if v.at == nil {
		v.at = make([]int32, n)
	}
	if v.at[i] != 0 {
		v.fix(used, i)
		return
	}
	v.h = append(v.h, int32(i))
	v.at[i] = int32(len(v.h))
	v.up(used, len(v.h)-1)
}

// remove takes page i out of the heap, where it is in.
func (v *victims) remove(used []uint64, i int) {
	if i >= len(v.at) || v.at[i] == 0 {
		return
	}
	k, last := int(v.at[i])-1, len(v.h)-1
	v.at[i] = 0
	if k != last {
		v.h[k] = v.h[last]
		v.at[v.h[k]] = int32(k + 1)
	}
	v.h = v.h[:last]
	if k < last {
		v.up(used, v.down(used, k))
	}
}

// fix moves page i to where its use puts it, where it is in.
func (v *victims) fix(used []uint64, i int) {
	if i >= len(v.at) || v.at[i] == 0 {
		return
	}
	v.up(used, v.down(used, int(v.at[i])-1))
}

func (v *victims) up(used []uint64, k int) int {
	for k > 0 {
		p := (k - 1) / 2
		if !v.less(used, v.h[k], v.h[p]) {
			break
		}
		v.swap(k, p)
		k = p
	}
	return k
}

func (v *victims) down(used []uint64, k int) int {
	for n := len(v.h); ; {
		m := 2*k + 1
		if m >= n {
			return k
		}
		if r := m + 1; r < n && v.less(used, v.h[r], v.h[m]) {
			m = r
		}
		if !v.less(used, v.h[m], v.h[k]) {
			return k
		}
		v.swap(k, m)
		k = m
	}
}

func (v *victims) swap(a, b int) {
	v.h[a], v.h[b] = v.h[b], v.h[a]
	v.at[v.h[a]], v.at[v.h[b]] = int32(a+1), int32(b+1)
}

// first is f's first expert victim, -1 where every one is pinned: the
// heap's pages read smallest first, a page's children only once it is
// passed over, so a search reads the pinned pages it meets and their
// children rather than the file. Callers hold f.mu.
func (v *victims) first(f *Frames) int {
	o := v.open[:0]
	if len(v.h) > 0 {
		o = append(o, 0)
	}
	found := -1
	for len(o) > 0 {
		m := 0
		for j := 1; j < len(o); j++ {
			if v.less(f.used, v.h[o[j]], v.h[o[m]]) {
				m = j
			}
		}
		k := o[m]
		o[m] = o[len(o)-1]
		o = o[:len(o)-1]
		v.visited++
		if p := int(v.h[k]); f.retains(p) && !f.pinned(p) {
			found = p
			break
		}
		for c := 2*k + 1; c <= 2*k+2 && int(c) < len(v.h); c++ {
			o = append(o, c)
		}
	}
	v.open = o
	return found
}
