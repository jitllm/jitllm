package jlm

// Evictable is a resident page as the eviction order reads it, whichever
// device's pager holds it: the host's frames (Frames.evictOne) or a card's
// page space.
type Evictable struct {
	// Expert says the page is an expert page (one per mixture block and
	// expert), not a block page.
	Expert bool
	// Used is the tick of an expert page's last use.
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
// it reports whether a goes before b. An expert page goes before a block page.
// Among expert pages, the block used furthest ahead goes first and, within a
// block, the least recently used: the scan reaches every block's pages in
// turn, so taking the next block's pages (global LRU) is pessimal, while
// routing is not a scan within a block (the next token reuses many of the
// same experts) and LRU replayed on real routing hits most of the time.
// Block pages are the working set every token scans and go last, the one
// used furthest ahead first, which on the cyclic scan is Belady's optimum
// where LRU is pessimal.
func EvictsBefore(a, b Evictable) bool {
	switch {
	case a.Expert != b.Expert:
		return a.Expert
	case a.Far != b.Far:
		return a.Far > b.Far
	case a.Expert && a.Used != b.Used:
		return a.Used < b.Used
	}
	return a.ID < b.ID
}
