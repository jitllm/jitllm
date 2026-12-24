package composer

// nodeSet is a set of node indices for one walk. A walk of a few nodes holds
// them in the array it was made with and allocates nothing; a larger one
// moves to a map, as a map from the start would have been.
type nodeSet struct {
	small [32]int
	n     int
	big   map[int]struct{}
}

// add puts i in the set and reports whether it was not there.
func (s *nodeSet) add(i int) bool {
	if s.big != nil {
		if _, ok := s.big[i]; ok {
			return false
		}
		s.big[i] = struct{}{}
		return true
	}
	for _, x := range s.small[:s.n] {
		if x == i {
			return false
		}
	}
	if s.n < len(s.small) {
		s.small[s.n] = i
		s.n++
		return true
	}
	s.big = make(map[int]struct{}, 2*len(s.small))
	for _, x := range s.small {
		s.big[x] = struct{}{}
	}
	s.big[i] = struct{}{}
	return true
}

// nodeMap is a map from node to node for one walk, held like a nodeSet.
type nodeMap struct {
	keys, vals [32]int
	n          int
	big        map[int]int
}

// get is what i maps to.
func (m *nodeMap) get(i int) (int, bool) {
	if m.big != nil {
		v, ok := m.big[i]
		return v, ok
	}
	for j, k := range m.keys[:m.n] {
		if k == i {
			return m.vals[j], true
		}
	}
	return 0, false
}

// set maps i to v.
func (m *nodeMap) set(i, v int) {
	if m.big != nil {
		m.big[i] = v
		return
	}
	for j, k := range m.keys[:m.n] {
		if k == i {
			m.vals[j] = v
			return
		}
	}
	if m.n < len(m.keys) {
		m.keys[m.n], m.vals[m.n] = i, v
		m.n++
		return
	}
	m.big = make(map[int]int, 2*len(m.keys))
	for j, k := range m.keys {
		m.big[k] = m.vals[j]
	}
	m.big[i] = v
}
