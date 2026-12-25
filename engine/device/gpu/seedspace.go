package gpu

import (
	"cmp"
	"slices"

	"github.com/jitllm/jitllm/backend"
)

// SeededPage is one expert page a placement filled the page space with:
// block Block's expert Expert, with the use count that ranked it.
type SeededPage struct {
	Block, Expert int
	Uses          uint32
}

// fillSpaceFromUses fills the free slots of the card's page space at the end of a
// placement with the experts the sessions' use counts rank first
// (nn.LayerWeights.ExpertUses, as the engine's hotness seeds and measures
// them), so a first prompt finds the hot experts already on the card
// instead of faulting each in. The fill is the step's own (streamBank.fill),
// run over chunks of the ranking, coldest chunk first so the hottest are
// the pages the space's order keeps longest; it takes none of the space's
// occupied slots, so what a running step holds stays. Callers hold g.mu.
func (g *devTier) fillSpaceFromUses() {
	sp := g.space
	if sp == nil || !g.SeedSpace || g.dev == nil {
		return
	}
	left, free := make([]int, len(sp.cls)), 0
	for i, c := range sp.cls {
		for s := c.free.head; s >= 0 && left[i] < c.n; s = sp.next[s] {
			left[i]++
		}
		free += left[i]
	}
	if free == 0 {
		return
	}
	type cand struct {
		li, e int
		uses  uint32
	}
	var cs []cand
	for li, l := range g.layers {
		if l == nil || l.stream == nil || l.stream.sp != sp {
			continue
		}
		st := l.stream
		uses := g.usesOf(li, st.nExpert)
		for e, u := range uses {
			if u > 0 && st.slotOf[e] < 0 {
				cs = append(cs, cand{li, e, u})
			}
		}
	}
	if len(cs) == 0 {
		return
	}
	slices.SortStableFunc(cs, func(a, b cand) int { return cmp.Compare(b.uses, a.uses) })
	kept := cs[:0]
	for _, c := range cs {
		if ci := g.layers[c.li].stream.cls; left[ci] > 0 {
			left[ci]--
			kept = append(kept, c)
		}
	}
	cs = kept
	// Coldest first: the hottest pages are the last taken, so the most
	// recently used.
	slices.Reverse(cs)
	hits, misses, host := g.StreamCacheHits, g.StreamCacheMisses, g.HostExpertPages
	g.dev.Session(func(s backend.Session) {
		for i := 0; i < len(cs); {
			l := g.layers[cs[i].li]
			st := l.stream
			k := max(len(st.sel), 1)
			j := i + 1
			for j < len(cs) && cs[j].li == cs[i].li && j-i < k {
				j++
			}
			held := st.sel
			chunk := make([]uint32, 0, j-i)
			for _, c := range cs[i:j] {
				chunk = append(chunk, uint32(c.e))
			}
			st.sel = chunk
			err := st.fill(g, s, l, st.nExpert)
			st.sel = held
			if err != nil {
				st.forget()
				return
			}
			for _, c := range cs[i:j] {
				g.SeededPages++
				g.SeedOrder = append(g.SeedOrder, SeededPage{Block: c.li, Expert: c.e, Uses: c.uses})
			}
			i = j
		}
	})
	// The fill counts what it read as a step's misses; these were a
	// placement's.
	g.StreamCacheHits, g.StreamCacheMisses, g.HostExpertPages = hits, misses, host
}

// usesOf is block li's use counts summed over the sessions that offered it
// (nn.LayerWeights.ExpertUses), n experts wide; nil where none did.
func (g *devTier) usesOf(li, n int) []uint32 {
	var sum []uint32
	for _, bs := range g.hostFns {
		h, ok := bs[li]
		if !ok || len(h.uses) != n {
			continue
		}
		if sum == nil {
			sum = make([]uint32, n)
		}
		for e, u := range h.uses {
			sum[e] += u
		}
	}
	return sum
}
