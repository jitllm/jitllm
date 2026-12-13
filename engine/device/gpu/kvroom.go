package gpu

import "github.com/jitllm/jitllm/nn"

// KVRoom is how many more positions of attention history the devices can take
// without evicting a page to host memory: in every layer a device's pool holds, the pages
// it has free (the prefix cache's unheld pages among them, which a sequence
// takes back) and the pages the budget lets it grow by, priced at one page of
// every layer at once, and the fewest of any device, since a sequence grows in
// every layer together. page is the pool's positions a page (0 with no pool);
// a sequence takes whole pages, so a caller adding up sequences rounds each up
// to it. A device with no attention layer does not bound it.
//
// It is what a scheduler admits by: rows whose histories fit it all stay on
// the card and step together, where rows past it evict their oldest pages to host memory
// and stream them back every token (kvevict.go) -- correct, and slower by the
// whole history crossing the bus once a step.
func (g *GPU) KVRoom() (positions, page int) {
	positions = -1
	for _, d := range g.devs {
		d.mu.Lock()
		n, p := d.kvRoom()
		d.mu.Unlock()
		if p == 0 {
			continue
		}
		page = p
		if positions < 0 || n < positions {
			positions = n
		}
	}
	return max(positions, 0), page
}

// kvRoom is KVRoom for one device. Callers hold g.mu.
func (g *devTier) kvRoom() (positions, page int) {
	kp := g.kvp
	if kp == nil || len(kp.layers) == 0 {
		return 0, 0
	}
	var per uint64
	free := -1
	for _, l := range kp.layers {
		per += kp.pageBytes(l)
		if n := len(l.free) + len(l.fenced) + l.unheldNamed(); free < 0 || n < free {
			free = n
		}
	}
	g.settleRounding()
	var grow uint64
	if lim, used := g.limit, g.used+g.reserved(); used < lim {
		grow = lim - used
	}
	if g.kvTight {
		// A recorded ceiling goes stale as the card's other tenants and this
		// device's own scratch come and go, and a stale low one admitted one
		// row at a time for a whole wave; the driver's figure does not.
		free, _, err := g.dev.Mem()
		switch {
		case err != nil || free <= kvTightMargin:
			grow = 0
		default:
			grow = min(grow, free-kvTightMargin)
		}
	}
	if g.pool != nil {
		g.pool.mu.Lock()
		switch {
		case g.pool.limit == 0:
		case g.pool.used < g.pool.limit:
			grow = min(grow, g.pool.limit-g.pool.used)
		default:
			grow = 0
		}
		g.pool.mu.Unlock()
	}
	// The one page eviction keeps free to stream through is not room.
	pages := max(free-1, 0) + int(grow/max(per, 1))
	return pages * kp.p, kp.p
}

// kvTightMargin is what KVRoom leaves of the driver's free figure on a tight
// card: the driver's own allocations and a growth's rounding.
const kvTightMargin = 64 << 20

// PromiseKV tells the devices that a scheduler has admitted rows whose
// histories will grow by positions more, page-rounded per row, and that the
// room for them is spoken for: a batched scratch of a width nobody reserved
// is not built into it (prepBatch), so a scratch built after admission does
// not take the pages the admitted rows were promised and send their history
// to host memory. 0 withdraws the promise.
func (g *GPU) PromiseKV(positions int) {
	for _, d := range g.devs {
		d.mu.Lock()
		d.kvPromise = max(positions, 0)
		d.mu.Unlock()
	}
}

// PrewarmKV is nn.KVPrewarmer: every device's pool grows so each of its
// layers has positions positions' worth of free pages, where the device's
// budget has the room as it stands -- nothing is paged out for it, and the
// pages go to no sequence, so another session can take them as it would
// take a page any growth made. A layer it cannot grow is left as it is; the
// first prompt grows it as it always did.
func (g *GPU) PrewarmKV(positions int) {
	for _, d := range g.devs {
		d.prewarmKV(positions)
	}
}

// ExpectKV is nn.KVExpecter for the zero session: a caller that never
// attached.
func (g *GPU) ExpectKV(positions int) { g.expectKV(0, positions) }

// expectKV grows the pools of every device holding a block of session sid
// as PrewarmKV does, keeping nothing ahead past them.
func (g *GPU) expectKV(sid uint64, positions int) {
	var buf [ownersStack]*devTier
	for _, d := range g.owners(sid, buf[:0]) {
		d.expectKV(positions)
	}
}

// expectKV is ExpectKV on one device: every layer's pool grown together.
// Where the room does not hold them all, every layer grows to the most
// positions it does hold, so the prompt's last chunks make their room the way
// a history past the card's does (allocPages), not where some layers took the
// room ahead of the others. It holds back no scratch past the pages (growAhead):
// the prompt's chunks take them all the same, and growing them there instead
// copies every layer at each step.
func (g *devTier) expectKV(positions int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	kp := g.kvp
	if !g.paged || kp == nil || positions <= 0 || kp.p <= 0 {
		return
	}
	pages := (positions + kp.p - 1) / kp.p
	// Past the budget the history takes the headroom the device has free now
	// (lendRoom), as the prompt's own chunks would: once and ahead of them,
	// rather than a copy of every layer at each chunk past the budget.
	fits := func(p int) bool {
		if g.aheadFits(kp, p, 0) {
			return true
		}
		grown, ok := g.aheadBytes(kp, p)
		return ok && g.lendShort(grown) > 0 && g.keepsSlot(grown)
	}
	lo := pages
	if !fits(pages) {
		lo = 0
		for hi := pages; lo+1 < hi; {
			if mid := (lo + hi) / 2; fits(mid) {
				lo = mid
			} else {
				hi = mid
			}
		}
	}
	if lo == 0 {
		return
	}
	// The lend is held until every layer has grown: the first growth alone
	// leaves the budget's own bytes unspent, and a give-back there would
	// leave the last layers no room.
	if !g.aheadFits(kp, lo, 0) {
		grown, _ := g.aheadBytes(kp, lo)
		g.lendRoom(grown)
	}
	g.lendHeld = true
	g.growAhead(min(positions, lo*kp.p), 0)
	g.lendHeld = false
	g.giveLend()
}

// aheadFits reports whether every layer of kp can grow to pages free pages
// (growAhead) in the room there is: the pages grown with the driver's
// rounding. A layer whose old pair cannot stay live beside its new one grows
// through the host (compactViaHost), once, which costs less than the growths
// chunk by chunk it saves. Callers hold g.mu.
func (g *devTier) aheadFits(kp *kvPool, pages int, hold uint64) bool {
	grown, ok := g.aheadBytes(kp, pages)
	return ok && (grown == 0 || g.room(grown+hold) && g.keepsSlot(grown))
}

// aheadBytes is what every layer of kp growing to pages free pages
// (growAhead) adds to the budget, the driver's rounding with it; false where
// a layer would pass the backend's buffer limit. Callers hold g.mu.
func (g *devTier) aheadBytes(kp *kvPool, pages int) (uint64, bool) {
	var grown uint64
	for _, l := range kp.layers {
		need := g.aheadPages(kp, l, pages)
		if len(l.free) >= need {
			continue
		}
		want := max(l.n+need-len(l.free), 2*l.n)
		if want > kp.maxPages(l) {
			return 0, false
		}
		grown += kp.pageBytes(l)*uint64(want-l.n) + g.kvRound(kp, l, want)
	}
	return grown, true
}

// aheadPages is the pages layer l holds for a sequence pages pages long: a
// windowed layer releases what lies behind its window (windowPages).
func (g *devTier) aheadPages(kp *kvPool, l *kvLayerPool, pages int) int {
	if l.win <= 0 || g.KVKeepWindow {
		return pages
	}
	return min(pages, windowHeld(l, kp.p, nn.MaxDevicePrefillChunk))
}

// windowHeld is the most pages windowed layer l holds while a sequence is
// written chunk rows at a time (pagedAppend): a chunk's pages are taken
// before windowPages releases those behind the previous chunk's window and
// its KVWindowSlack, so the span is the window less its own row, the slack
// and two chunks, and a span of n positions starting anywhere in a page
// touches (n-1+p-1)/p+1 pages.
func windowHeld(l *kvLayerPool, p, chunk int) int {
	n := l.win - 1 + nn.KVWindowSlack + 2*chunk
	return (n-1+p-1)/p + 1
}

// prewarmKV is PrewarmKV on one device.
func (g *devTier) prewarmKV(positions int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.growAhead(positions, g.scratch) {
		g.kvAhead = max(g.kvAhead, positions)
	}
}

// growAhead grows each layer's pool to positions positions' worth of free
// pages where the budget has the room and hold bytes past them, reporting
// whether the device holds a paged pool to grow. Callers hold g.mu.
func (g *devTier) growAhead(positions int, hold uint64) bool {
	kp := g.kvp
	if !g.paged || kp == nil || positions <= 0 || kp.p <= 0 {
		return false
	}
	pages := (positions + kp.p - 1) / kp.p
	for _, l := range kp.layers {
		need := g.aheadPages(kp, l, pages)
		if len(l.free) >= need {
			continue
		}
		// At least a doubling, so growKVLayer grows to exactly this and asks
		// for no more room than room() was asked for.
		want := max(l.n+need-len(l.free), 2*l.n)
		// PrewarmKV's room left must also hold another scratch as large as
		// every one built so far (hold): a step's batched scratch is built
		// when the rows arrive, and pages grown ahead and then filled by
		// histories would refuse it every step (an olmoe step on a 4 GB card
		// did). Where that is not left, the pools stay at their first frame.
		grown := kp.pageBytes(l)*uint64(want-l.n) + g.kvRound(kp, l, want)
		if want > kp.maxPages(l) || !g.room(grown+hold) || !g.keepsSlot(grown) {
			continue
		}
		before := l.n
		if err := g.growKVLayerIn(kp, l, want, true); err != nil {
			continue
		}
		g.KVPrewarmPages += l.n - before
	}
	return true
}

// stepFits reports whether n bytes fit beside the history promised to
// admitted rows (promisedBytes) at a step: the pool's free pages go first
// (kvCompact), then the expert page space's slots (shrinkSpace), which a
// step outranks as every charge after placement does -- on a card charged
// past its budget too, where the slots give back the excess. Callers hold
// g.mu, outside a submission.
func (g *devTier) stepFits(n uint64) bool {
	n += g.promisedBytes()
	if g.kvCompact(n, nil) {
		return true
	}
	sp := g.space
	if sp == nil {
		return false
	}
	gone := sp.bytes()
	if n >= gone {
		if !g.room(n - gone) {
			return false
		}
	} else if g.settleRounding(); g.used+g.reserved()+g.slack() > g.limit+(gone-n) {
		return false
	}
	return g.shrinkSpace(n)
}

// promisedBytes is what the promise needs beyond the pool's free pages, at
// one page of every layer a page. Callers hold g.mu.
func (g *devTier) promisedBytes() uint64 {
	kp := g.kvp
	if g.kvPromise <= 0 || kp == nil || len(kp.layers) == 0 || kp.p <= 0 {
		return 0
	}
	var per uint64
	free := -1
	for _, l := range kp.layers {
		per += kp.pageBytes(l)
		if n := len(l.free) + len(l.fenced) + l.unheldNamed(); free < 0 || n < free {
			free = n
		}
	}
	pages := (g.kvPromise + kp.p - 1) / kp.p
	return uint64(max(pages-max(free-1, 0), 0)) * per
}
