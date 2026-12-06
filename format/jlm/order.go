package jlm

// Evictable is a resident page as the eviction order reads it, whichever
// device's pager holds it: the host's frames (Frames.evictOne) or a card's
// page space.
type Evictable struct {
	// Expert says the page is an expert page (one per mixture block and
	// expert), not a block page.
	Expert bool
	// Used is how recently an expert page was used, larger the more recent:
	// a tick, or for a pager over the cyclic scan (a card's page space) its
	// age in its block's own uses subtracted from the largest tick, so the
	// block the scan ran longest ago is not the oldest for that alone.
	Used uint64
	// Far is how far ahead the page's block is used next on the cyclic scan
	// of the blocks, larger the further (sched.NextUse): the most recently
	// run is the one used furthest ahead. A pager that does not know it
	// leaves it 0.
	Far int
	// ID orders a tie, lower first, so the choice does not depend on the
	// order a pager walks its pages in.
	ID int
}

// EvictsBefore is the order a model's pages leave a device in, every pager's:
// it reports whether a goes before b. An expert page goes before a block
// page, the least recently used first (Used): routing is not a scan (the
// next token reuses many of the same experts) and LRU replayed on real
// routing hits most of the time. Pages as recent as each other go by the
// scan, the one whose block is used furthest ahead first (Far). Block pages
// are the working set every token scans and go last, the one used furthest
// ahead first, which on the cyclic scan is Belady's optimum where LRU is
// pessimal.
func EvictsBefore(a, b Evictable) bool {
	switch {
	case a.Expert != b.Expert:
		return a.Expert
	case a.Expert && a.Used != b.Used:
		return a.Used < b.Used
	case a.Far != b.Far:
		return a.Far > b.Far
	}
	return a.ID < b.ID
}
