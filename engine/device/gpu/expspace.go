package gpu

import (
	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/sched"
)

// spaceAlign is where a plane starts in a slot and how a slot's bytes round:
// 256, the most a Vulkan device's minStorageBufferOffsetAlignment may be, so
// every plane binds as a view.
const spaceAlign = 256

// expSpace is a card's page space for a model's expert pages: one buffer of
// slots stride bytes apart, every slot holding one expert page -- the
// container's unit, one per (mixture block, expert) -- of whichever block
// last missed it, laid out by that block's formats (spaceLayout). A block
// short of a slot takes the one the pages' order gives up first
// (jlm.EvictsBefore, the host's frames' order), whichever block's page that
// is: the space is the model's on the card, not a block's.
//
// Each block reads it through views of its own planes (joinSpace), each
// sheet stride bytes from the last, and its page table (servedPart.pagesIn).
// The slots each block holds are a list in the order they were last used
// (pages), so a miss weighs one page a block, not every slot.
type expSpace struct {
	buf    backend.Buf
	stride int
	owner  []expertPage
	// used is each slot's last use, in its block's own calls
	// (streamBank.calls).
	used []uint64
	// hold is the sweep (serial) of the scan call that last needed each
	// slot, so a miss in that call does not take it (streamBank.scan).
	hold   []uint64
	serial uint64
	// prev and next link each slot into its block's list or the free one.
	prev, next []int32
	free       slotList
	// members is the blocks that joined it (streamBank.join), by block.
	members []*streamBank
	// formed is the sheets its blocks' forms are bounded at: the card's
	// budget in slots of its stride (devTier.formedFor), so a space made
	// again at any size of that stride composes nothing.
	formed int
	// seed says the space was made at a block's offer, a selection and a
	// slot, for its blocks' forms to be composed over: the placement's
	// close sizes it (sizeSpace).
	seed bool
}

// expertPage is the page a slot holds: expert e of the block st streams;
// st nil for a free slot.
type expertPage struct {
	st *streamBank
	e  int32
}

// slotList is a list of a space's slots, oldest use first; -1 ends it.
type slotList struct{ head, tail int32 }

func newExpSpace(n, stride int) *expSpace {
	sp := &expSpace{stride: stride, owner: make([]expertPage, n), used: make([]uint64, n), hold: make([]uint64, n),
		prev: make([]int32, n), next: make([]int32, n), free: slotList{-1, -1}, formed: n, serial: 1}
	for s := range n {
		sp.push(&sp.free, int32(s))
	}
	return sp
}

// slots is how many expert pages the space holds at once.
func (sp *expSpace) slots() int { return len(sp.owner) }

// bytes is what the space holds on the card, charged once whatever number
// of blocks read it.
func (sp *expSpace) bytes() uint64 { return uint64(len(sp.owner)) * uint64(sp.stride) }

func (sp *expSpace) push(l *slotList, s int32) {
	sp.prev[s], sp.next[s] = l.tail, -1
	if l.tail >= 0 {
		sp.next[l.tail] = s
	} else {
		l.head = s
	}
	l.tail = s
}

// pushFront puts s first on l, the next taken.
func (sp *expSpace) pushFront(l *slotList, s int32) {
	sp.prev[s], sp.next[s] = -1, l.head
	if l.head >= 0 {
		sp.prev[l.head] = s
	} else {
		l.tail = s
	}
	l.head = s
}

func (sp *expSpace) unlink(l *slotList, s int32) {
	if p := sp.prev[s]; p >= 0 {
		sp.next[p] = sp.next[s]
	} else {
		l.head = sp.next[s]
	}
	if n := sp.next[s]; n >= 0 {
		sp.prev[n] = sp.prev[s]
	} else {
		l.tail = sp.prev[s]
	}
}

// listOf is the list slot s is on.
func (sp *expSpace) listOf(s int32) *slotList {
	if o := sp.owner[s].st; o != nil {
		return &o.pages
	}
	return &sp.free
}

// touch marks slot s, one of st's, used by st's call in progress.
func (sp *expSpace) touch(st *streamBank, s int32) {
	sp.unlink(&st.pages, s)
	sp.push(&st.pages, s)
	sp.used[s] = st.calls
}

// scanShare is how much of its block's routing the prompt's counts give the
// page in slot s, in millionths: what a page a sweep brought in is kept by,
// all of them below any page decode used.
func (sp *expSpace) scanShare(s int32) uint64 {
	o := sp.owner[s]
	if o.st == nil || o.st.heatSum == 0 || int(o.e) >= len(o.st.heat) {
		return 0
	}
	return uint64(o.st.heat[o.e]) << 20 / o.st.heatSum
}

// scanStamp is the use of a page a scan brought in: older than any a block's
// calls count, so a miss takes it before a page decode used.
const scanStamp = 0

// victim is the slot block st's miss takes: a free slot, else among the
// least recently used page of each block -- of st's own, one this call has
// not touched -- the first in the pages' order. A page's recency is counted
// in its block's own calls, so the block the scan ran longest ago is not the
// oldest for that alone (global LRU takes the next block's pages, which is
// pessimal on the scan); a tie goes to the block the scan reaches furthest
// ahead, counted from the block after st. -1 when every slot is in use.
func (sp *expSpace) victim(st *streamBank) int32 {
	if sp.free.head >= 0 {
		return sp.free.head
	}
	lo, hi := sp.members[0].li, sp.members[len(sp.members)-1].li+1
	v := int32(-1)
	var best jlm.Evictable
	for _, b := range sp.members {
		s := b.pages.head
		if s < 0 || b == st && (sp.used[s] == st.calls || sp.hold[s] == sp.serial) {
			continue
		}
		used := ^uint64(0) - (b.calls - sp.used[s])
		if sp.used[s] == scanStamp {
			used = sp.scanShare(s)
		}
		c := jlm.Evictable{Expert: true, Used: used, Far: sched.NextUse(b.li, st.li+1, lo, hi), ID: int(s)}
		if v < 0 || jlm.EvictsBefore(c, best) {
			v, best = s, c
		}
	}
	if v < 0 {
		// Every block's first page is held or this call's own: a page of its
		// own block behind a held one that the call does not need.
		for s := st.pages.head; s >= 0; s = sp.next[s] {
			if sp.hold[s] != sp.serial && sp.used[s] != st.calls {
				return s
			}
		}
	}
	return v
}

// take gives slot v to expert e of block st, used by the call in progress,
// and reports the block whose page it held (nil for a free slot).
func (sp *expSpace) take(v int32, st *streamBank, e uint32) *streamBank {
	o := sp.owner[v]
	sp.unlink(sp.listOf(v), v)
	if o.st != nil {
		o.st.slotOf[o.e] = -1
		o.st.dsync = false
	}
	st.dsync = false
	sp.owner[v], sp.used[v] = expertPage{st: st, e: int32(e)}, st.calls
	if st.scan {
		sp.used[v], sp.hold[v] = scanStamp, sp.serial
		sp.pushFront(&st.pages, v)
	} else {
		sp.push(&st.pages, v)
	}
	st.slotOf[e] = v
	return o.st
}

// drop frees every slot holding one of st's pages.
func (sp *expSpace) drop(st *streamBank) {
	for s := st.pages.head; s >= 0; s = st.pages.head {
		sp.unlink(&st.pages, s)
		sp.owner[s], sp.used[s] = expertPage{}, 0
		sp.push(&sp.free, s)
	}
	for i := range st.slotOf {
		st.slotOf[i] = -1
	}
	st.dsync = false
}

// spaceLayout is where a block's planes lie in a slot, sh being each
// matrix's plane bytes an expert: plane p of matrix m at off[m][p], each at
// a multiple of spaceAlign, and the bytes its page takes, rounded to one.
func spaceLayout(sh [3][3]int) (off [3][3]int, size int) {
	for m := range sh {
		for p, n := range sh[m] {
			if n == 0 {
				continue
			}
			off[m][p] = size
			size += (n + spaceAlign - 1) &^ (spaceAlign - 1)
		}
	}
	return off, size
}

// MissRates is the rates the steps measured their missed expert pages at,
// in bytes a second: brought to the card by its fills, and run by the
// host of split steps; 0 for one nothing measured.
func (s Stats) MissRates() (upload, host float64) {
	if secs := s.MissUpSecs + s.GateSecs; secs > 0 {
		upload = (s.MissUpBytes + s.GateBytes) / secs
	}
	if s.MissHostSecs > 0 {
		host = s.MissHostBytes / s.MissHostSecs
	}
	return upload, host
}

// freeFor says the space has n slots no page holds.
func (sp *expSpace) freeFor(n int) bool {
	s := sp.free.head
	for ; n > 0 && s >= 0; n-- {
		s = sp.next[s]
	}
	return n <= 0
}

// missUploads says a step whose selection misses union pages of the space,
// rows of them counted once a row, uploads them rather than running them on
// the host: union pages at the upload rate cost no more than rows pages at
// the host's. A prompt chunk's upload serves every row and a decode token's
// serves one. The rates are WithMissRates' where set, else what the steps
// measured, recent steps weighing most (rateEst); a rate nothing measured
// yet is tried first, the upload's before the host's, and a side the
// measured rates refuse is sent a step now and then to be measured again
// (missProbeFrom, missProbeEvery). WithMissFrom replaces them for
// a decode step: it runs on the host from that many pages missed, and
// uploads fewer.
//
// With the rates measured rather than stated, a miss the space has free
// slots for uploads: it evicts nothing, and the page serves every later
// step that selects it, which running it on the host does not -- a space
// whose misses all ran on the host would never fill. The same holds of the
// rates over a host half whose step is cheap: they price what one step
// costs and not what its page is worth to the steps after it, and sent most
// misses to the host, the space stopped filling and decode ran slower.
func (g *devTier) missUploads(sp *expSpace, union, rows int, oneRow bool) bool {
	if from := g.kb.missFrom; from > 0 && oneRow && g.kb.missRates == [2]float64{} && !g.kb.missAlternate {
		return union < from || sp != nil && sp.freeFor(union)
	}
	if (g.kb.missRates == [2]float64{} || g.kb.missAlternate) && sp != nil && sp.freeFor(union) {
		return true
	}
	if g.kb.missAlternate {
		g.missTurn++
		return g.missTurn%2 == 0
	}
	cheaper, known, frozen := g.missCheaper(union, rows)
	if !known {
		return cheaper
	}
	if g.kb.missRates == [2]float64{} && !frozen {
		ph := 0
		if !oneRow {
			ph = 1
		}
		g.missSteps[ph]++
		if n := g.missSteps[ph]; n >= missProbeFrom && (n&(n-1) == 0 || n%missProbeEvery == 0) {
			return !cheaper
		}
	}
	return cheaper
}

// missCheaper says the stated or measured rates price union pages uploaded no
// dearer than rows pages run on the host; known is false where a rate was
// never measured, which is tried first, the upload's before the host's. It
// counts no step, so asking it leaves the probes where they were.
func (g *devTier) missCheaper(union, rows int) (cheaper, known, frozen bool) {
	up, host, frozen := g.missRates()
	if r := g.kb.missRates[0]; r > 0 {
		up = r
	}
	if r := g.kb.missRates[1]; r > 0 {
		host = r
	}
	switch {
	case up <= 0:
		return true, false, frozen
	case host <= 0:
		return false, false, frozen
	}
	return float64(union)/up <= float64(rows)/host, true, frozen
}

// missProbeFrom is the first of the doubling step counts of a phase at
// which missUploads sends a step to the side its measured rates refuse, so
// that side is measured again: a side's first run measures it cold, and
// priced by that one sample it never ran again (a decode whose one host run
// read 4.66 GiB/s uploaded every miss after it at 7.34, its host warm at
// 20). The doubling sends seven of a phase's first thousand steps against
// the cost, and none where the caller states the rates.
const missProbeFrom = 16

// missProbeEvery bounds how far apart the probes get past the doubling's
// first: a side refused on samples taken while it was slow (a host whose
// cores a tenant held) is measured again within that many steps once it is
// not, where the doubling alone left it unmeasured for as many steps as had
// run, the rest of a decode. One step in it runs on the side the rates
// refuse.
const missProbeEvery = 128

// rateEst is a rate in bytes a second over the samples added to it, each
// added after the ones before are weighed down by rateKeep, so the rate is
// what the side measures now: a sample taken while the side was slow
// weighs a quarter after five of a side recovered.
type rateEst struct{ bytes, secs float64 }

// rateKeep is what a rateEst keeps of its samples at each new one.
const rateKeep = 0.75

func (r *rateEst) add(bytes, secs float64) {
	r.bytes = r.bytes*rateKeep + bytes
	r.secs = r.secs*rateKeep + secs
}

// rate is the samples' rate, 0 with none.
func (r rateEst) rate() float64 {
	if r.secs <= 0 {
		return 0
	}
	return r.bytes / r.secs
}

// noteUpload records a fill that brought bytes of missed pages to the card
// in secs: the tier's counts (Stats.MissUpBytes) and the rate missUploads
// prices an upload at.
func (g *devTier) noteUpload(bytes, secs float64) {
	g.MissUpBytes += bytes
	g.MissUpSecs += secs
	g.miss.mu.Lock()
	g.miss.up.add(bytes, secs)
	g.miss.mu.Unlock()
}

// noteHost records a split step's host run of bytes of missed pages in
// secs, as noteUpload records a fill.
func (g *devTier) noteHost(bytes, secs float64) {
	g.MissHostBytes += bytes
	g.MissHostSecs += secs
	g.miss.mu.Lock()
	g.miss.host.add(bytes, secs)
	g.miss.mu.Unlock()
}

// missed is the pages the step's selection misses of the space: union
// distinct experts, rows once each row selects them.
func (st *streamBank) missed() (union, rows int) {
	st.seen = growU32(st.seen, st.nExpert)
	st.mark++
	if st.mark == 0 {
		clear(st.seen)
		st.mark = 1
	}
	for _, e := range st.sel {
		if st.slotOf[e] >= 0 {
			continue
		}
		rows++
		if st.seen[e] != st.mark {
			st.seen[e] = st.mark
			union++
		}
	}
	return union, rows
}

// pageBytes is one expert's page of the bank: its sheets of every plane.
func (st *streamBank) pageBytes() int {
	n := 0
	for _, m := range st.sh {
		for _, b := range m {
			n += b
		}
	}
	return n
}
