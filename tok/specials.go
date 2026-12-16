package tok

// specials matches the tokens a vocabulary cuts its text at before anything
// else: at a position, the longest one that starts there, the lowest id
// among tokens of the same text. It is a byte trie, so a match costs a
// lookup per byte it reads, however many tokens share a prefix.
type specials struct {
	// next is node n's child for byte b at n<<8|b; node 0 is the root.
	next map[uint32]int32
	// any and user are the lowest id ending at each node, of any kind and
	// user-defined only; -1 where none does.
	any, user []int32
	// starts says a token starts with the byte.
	starts [256]bool
}

func newSpecials() *specials {
	return &specials{next: map[uint32]int32{}, any: []int32{-1}, user: []int32{-1}}
}

// add takes token id of text, user-defined where user. Ids are added in
// increasing order.
func (s *specials) add(text string, id int32, user bool) {
	if text == "" {
		return
	}
	s.starts[text[0]] = true
	n := int32(0)
	for i := 0; i < len(text); i++ {
		k := uint32(n)<<8 | uint32(text[i])
		c, ok := s.next[k]
		if !ok {
			c = int32(len(s.any))
			s.next[k] = c
			s.any = append(s.any, -1)
			s.user = append(s.user, -1)
		}
		n = c
	}
	if s.any[n] < 0 {
		s.any[n] = id
	}
	if user && s.user[n] < 0 {
		s.user[n] = id
	}
}

// empty reports whether no token was added.
func (s *specials) empty() bool { return len(s.any) == 1 }

// match is the token text starts with and its length, -1 where none does.
// control says whether tokens that are not user-defined count.
func (s *specials) match(text string, control bool) (int32, int) {
	if text == "" || !s.starts[text[0]] {
		return -1, 0
	}
	ends := s.user
	if control {
		ends = s.any
	}
	hit, n := int32(-1), 0
	node := int32(0)
	for i := 0; i < len(text); i++ {
		c, ok := s.next[uint32(node)<<8|uint32(text[i])]
		if !ok {
			break
		}
		node = c
		if id := ends[node]; id >= 0 {
			hit, n = id, i+1
		}
	}
	return hit, n
}
