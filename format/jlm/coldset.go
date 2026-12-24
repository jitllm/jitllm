package jlm

// coldK is the expert pages a scan for the coldest keeps (coldSet).
const coldK = 64

// coldSet is coldest's candidates among the cache's expert pages: the coldK
// coldest at its last scan, and every expert page added since that went in
// below the last of them. An expert page's heat and use only grow until a
// Halve, so a page the set left out stays behind its bound, and the coldest
// expert is the coldest member still at or below the bound; with none left
// there, the cache scans again. bounded is false where the scan took every
// expert page the cache held.
type coldSet struct {
	ok, bounded bool
	m           []coldPage
	bound       coldPage
	// scans counts the scans (CacheStats.ColdScans), widest the most
	// members a choice read.
	scans, widest int64
}

// coldPage is an expert page of the cache and its key at a scan.
type coldPage struct {
	k *frameCore
	i int
	h uint64
	e Evictable
}

// colder is whether a page of heat h ordered e goes before one of hb, eb.
func colder(h uint64, e Evictable, hb uint64, eb Evictable) bool {
	return h < hb || h == hb && EvictsBefore(e, eb)
}

// expertKey is expert page p of o's key now. Callers hold c.mu.
func expertKey(o *frameCore, p int) (uint64, Evictable) {
	return o.heatOf(p), Evictable{Expert: true, Used: o.cUsed[p], ID: p}
}

// scan takes the coldK coldest expert pages the cache holds, a heap with
// the warmest of them on top. Callers hold c.mu.
func (s *coldSet) scan(c *PageCache) {
	s.scans++
	s.m, s.ok, s.bounded = s.m[:0], true, false
	for _, o := range c.cores {
		for p := o.nBlockPages(); p < len(o.inCache); p++ {
			if !o.inCache[p] || o.cLeaving[p] {
				continue
			}
			h, e := expertKey(o, p)
			x := coldPage{o, p, h, e}
			switch {
			case len(s.m) < coldK:
				s.m = append(s.m, x)
				s.up(len(s.m) - 1)
			case colder(h, e, s.m[0].h, s.m[0].e):
				s.bounded = true
				s.m[0] = x
				s.down(0)
			default:
				s.bounded = true
			}
		}
	}
	if s.bounded {
		s.bound = s.m[0]
	}
}

func (s *coldSet) up(k int) {
	for k > 0 {
		p := (k - 1) / 2
		if !colder(s.m[p].h, s.m[p].e, s.m[k].h, s.m[k].e) {
			return
		}
		s.m[k], s.m[p] = s.m[p], s.m[k]
		k = p
	}
}

func (s *coldSet) down(k int) {
	for n := len(s.m); ; {
		w := 2*k + 1
		if w >= n {
			return
		}
		if r := w + 1; r < n && colder(s.m[w].h, s.m[w].e, s.m[r].h, s.m[r].e) {
			w = r
		}
		if !colder(s.m[k].h, s.m[k].e, s.m[w].h, s.m[w].e) {
			return
		}
		s.m[k], s.m[w] = s.m[w], s.m[k]
		k = w
	}
}

// added takes expert page p of o, new to the cache, into the set where it
// goes before the bound. Callers hold c.mu.
func (s *coldSet) added(o *frameCore, p int) {
	if !s.ok {
		return
	}
	h, e := expertKey(o, p)
	if !s.bounded || colder(h, e, s.bound.h, s.bound.e) {
		s.m = append(s.m, coldPage{o, p, h, e})
	}
	// Past twice coldK the next choice scans again, so a choice reads at
	// most that many: a scan for each coldK pages taken in.
	if len(s.m) > 2*coldK {
		s.ok = false
	}
}

// coldestExpert is the coldest expert page the cache may pick, skip left
// out. Callers hold c.mu.
func (s *coldSet) coldestExpert(c *PageCache, skipK *frameCore, skipI int) (k *frameCore, i int, heat uint64, e Evictable, ok bool) {
	for range 2 {
		if !s.ok {
			s.scan(c)
		}
		s.widest = max(s.widest, int64(len(s.m)))
		for _, x := range s.m {
			o, p := x.k, x.i
			if !o.inCache[p] || o.cLeaving[p] || o == skipK && p == skipI {
				continue
			}
			h, pe := expertKey(o, p)
			if s.bounded && colder(s.bound.h, s.bound.e, h, pe) {
				continue
			}
			if !ok || colder(h, pe, heat, e) {
				k, i, heat, e, ok = o, p, h, pe, true
			}
		}
		if ok || !s.bounded {
			return k, i, heat, e, ok
		}
		s.ok = false
	}
	return k, i, heat, e, ok
}
