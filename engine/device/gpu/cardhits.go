package gpu

import (
	"fmt"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/nn"
)

// A streamed block whose selection the page space holds needs nothing of the
// host: the router's selection indexes the block's own page table on the
// card (cardHits.tab), written from the space's map before the submission
// whenever the map moved, so its codes run straight through, inside a
// chain and a recording. Its selection goes to the device's log instead of
// a readback mid-block, and the block's input rows to another, both read
// once the submission is through: every block whose selection the space
// held is settled there as its fill would have settled it (its pages
// touched, its experts counted); the first whose selection missed, and
// every block after it, computed over pages that were not its experts, so
// the step goes again from that block's input rows the way a block that
// reads its selection back goes, its misses filled. A linear block's state
// moves between two halves, so a block run again reads the half it read the
// first time: the halves the blocks from the missed one on wrote are not
// committed.
//
// The host takes part only on a miss. A step whose selection misses on the
// card pays for the blocks it runs again, so the device runs a step on the
// card only after as many streamed steps in a row missed nothing as it asks
// (Config.CardHits): one at first, twice as many after each step on the card
// that missed, one again after one that did not. A model whose space holds
// too little of its routing rarely makes the run, and so rarely runs a block
// twice.

// cardHits is the device's tables and logs for blocks run on the card: each
// block's page table (tab), selection (sel) and input rows (x), a view each
// at the block's index, and the host's copy of the selection log.
type cardHits struct {
	tab, sel, x    backend.Buf
	tabV, selV, xV []backend.Buf
	tabN, selN, xN int
	host           []uint32
	// miss is the first block of the submission just through whose
	// selection missed, -1 for none; tokMiss says a step's fills missed so
	// far. run is the streamed steps in a row that missed nothing, need
	// the run a step on the card waits for (cardMode).
	miss      int
	tokMiss   bool
	run, need int
}

// cardRound rounds n bytes up to a view's alignment.
func cardRound(n int) int { return (n + spaceAlign - 1) &^ (spaceAlign - 1) }

// cardBufs readies the device's tables and logs for every streamed block
// placed, each block's view as wide as the widest of them asks: made at
// placement, never at a step (cardBlock checks them). A table made again
// drops the recordings over the old one. Callers hold g.mu, outside a
// Session.
func (g *devTier) cardBufs(resid int) {
	h := &g.hits
	tabN, selN, xN := h.tabN, h.selN, max(h.xN, cardRound(4*resid))
	for _, l := range g.layers {
		if l != nil && l.stream != nil {
			tabN = max(tabN, cardRound(4*l.stream.nExpert))
			selN = max(selN, cardRound(4*len(l.stream.sel)))
		}
	}
	n := len(g.layers)
	if h.tab != nil && len(h.tabV) >= n && tabN == h.tabN && selN == h.selN && xN == h.xN {
		return
	}
	if h.tab != nil {
		g.dropGraph()
		g.freeCardHits()
	}
	w := g.scratchWin()
	defer w.close()
	var bufs [3]backend.Buf
	for i, sz := range [3]int{tabN, selN, xN} {
		b, err := g.alloc(n * sz)
		if err != nil {
			for _, f := range bufs[:i] {
				f.Free()
			}
			g.fail("the card's expert tables: " + err.Error())
			return
		}
		bufs[i] = b
	}
	views := [3][]backend.Buf{make([]backend.Buf, n), make([]backend.Buf, n), make([]backend.Buf, n)}
	for i, sz := range [3]int{tabN, selN, xN} {
		for li := range n {
			v, err := backend.View(bufs[i], li*sz, sz)
			if err != nil {
				for _, vs := range views {
					for _, v := range vs {
						if v != nil {
							v.Free()
						}
					}
				}
				for _, b := range bufs {
					b.Free()
				}
				g.fail("the card's expert tables: " + err.Error())
				return
			}
			views[i][li] = v
		}
	}
	*h = cardHits{tab: bufs[0], sel: bufs[1], x: bufs[2], tabV: views[0], selV: views[1], xV: views[2],
		tabN: tabN, selN: selN, xN: xN, host: make([]uint32, n*selN/4), miss: -1, run: h.run, need: h.need}
	g.doorWhy = g.makeDoor(n, selN, tabN)
	for _, l := range g.layers {
		if l != nil && l.stream != nil {
			l.stream.dsync = false
		}
	}
	g.spaceGen++
}

// freeCardHits gives back the device's tables and logs. Callers hold g.mu,
// outside a Session, inside a scratch window.
func (g *devTier) freeCardHits() {
	if g.door != nil {
		g.door.free()
		g.door = nil
	}
	h := &g.hits
	for _, vs := range [3][]backend.Buf{h.tabV, h.selV, h.xV} {
		for _, v := range vs {
			if v != nil {
				v.Free()
			}
		}
	}
	for _, b := range [3]backend.Buf{h.tab, h.sel, h.x} {
		if b != nil {
			b.Free()
		}
	}
	*h = cardHits{miss: -1}
}

// cardMode says the next decode step runs its streamed blocks on the card
// (Config.CardHits, or the session's call deciding it for its runs).
func (g *devTier) cardMode() bool {
	switch {
	case g.cardForce != 0:
		return g.cardForce > 0
	case g.CardHits != 0:
		return g.CardHits > 0
	case g.gateOn():
		return true
	}
	return g.hits.run >= max(g.hits.need, 1)
}

// cardNeedMost bounds the run a step on the card waits for: a space that
// came to hold its routing again is tried within that many steps.
const cardNeedMost = 64

// ran counts a streamed step: missed says its selection missed, onCard that
// it ran on the card.
func (h *cardHits) ran(missed, onCard bool) {
	switch {
	case !missed:
		h.run++
		if onCard {
			h.need = 1
		}
	case onCard:
		h.run, h.need = 0, min(2*max(h.need, 1), cardNeedMost)
	default:
		h.run = 0
	}
}

// cardBlock says streamed block l can run on the card alone in scratch bs:
// its experts in the page space, a decode step of one row reading no row
// table and no history in passes, the device's tables made for it and the
// copy of its input rows formed. Callers hold g.mu.
func (g *devTier) cardBlock(l *layer, li int, bs *blockScratch) bool {
	st := l.stream
	h := &g.hits
	return st != nil && st.cached() && (st.calm() || g.CardHits > 0 || g.cardForce > 0) && len(l.rowTabs) == 0 && l.cut == 0 && bs != nil && bs.rows == 1 && g.rag == nil &&
		!bs.inPasses(l) && g.kb.pageFault != PageFaultStale && li < len(h.tabV) &&
		4*st.nExpert <= h.tabN && 4*len(st.sel) <= h.selN && 4*bs.p.ResidW() <= h.xN && g.rowCopyFormed(bs.p.ResidW(), 1)
}

// cardRange says the streamed blocks of [lo, hi) in scratch bs run on the
// card at the next step: there is one, and each can. Callers hold g.mu.
func (g *devTier) cardRange(lo, hi int, bs *blockScratch) bool {
	if !g.cardMode() {
		return false
	}
	any := false
	for li := lo; li < hi; li++ {
		l := g.layers[li]
		if l == nil || l.stream == nil {
			continue
		}
		if !g.cardBlock(l, li, bs) {
			return false
		}
		any = true
	}
	return any
}

// cardStage writes, before a submission running [lo, hi) on the card, the
// table of each of its streamed blocks whose space's map moved since its
// table was written: each expert's slot, or for one the space does not hold
// a slot of the block's own, so its pair reads bytes laid out as its own.
// Under PageFaultSwap every two experts' slots trade places, written every
// step.
func (g *devTier) cardStage(lo, hi int, w func(backend.Buf, []byte)) {
	swap := g.kb.pageFault == PageFaultSwap
	for li := lo; li < hi; li++ {
		l := g.layers[li]
		if l == nil || l.stream == nil || l.stream.dsync {
			continue
		}
		st := l.stream
		g.cardTable(st, swap)
		w(g.hits.tabV[li], u32b(st.dmap))
		st.dsync = !swap
	}
}

// cardTable writes st's table on the card into st.dmap from the space's map:
// each expert's slot, and for one the space does not hold composer.PageMiss
// where the block's gate fills misses (doorbell.go), else a slot of the
// block's own.
func (g *devTier) cardTable(st *streamBank, swap bool) {
	stand := uint32(max(st.pages.head, 0))
	if g.tokGate {
		stand = composer.PageMiss
	}
	st.dmap = growU32(st.dmap, st.nExpert)
	for e, s := range st.slotOf {
		st.dmap[e] = uint32(s)
		if s < 0 {
			st.dmap[e] = stand
		}
	}
	for e := 0; swap && e+1 < len(st.dmap); e += 2 {
		st.dmap[e], st.dmap[e+1] = st.dmap[e+1], st.dmap[e]
	}
}

// cardRun is block l's step on the card alone (cardBlock): its input rows
// kept in the log, and its codes run through with its selection written to
// its own place in the log and its pages read through its own table.
func (sv *servedPart) cardRun(g *devTier, lc *launcher, bs *blockScratch, inst *partInst, kind nn.Part, l *layer, li int, in, out []backend.Buf) error {
	f, st, h := sv.f, l.stream, &g.hits
	switch {
	case f.split <= 0 || f.rowSplit > 0 || len(f.sweeps) > 0 || f.selN != len(st.sel):
		return fmt.Errorf("tier: block %d's form over banks in pages does not run on the card alone", li)
	case f.own[f.sel].n > h.selN || f.own[f.table].n > h.tabN:
		return fmt.Errorf("tier: block %d's selection of %d bytes and table of %d outgrow the card's logs (%d, %d)",
			li, f.own[f.sel].n, f.own[f.table].n, h.selN, h.tabN)
	}
	cp, err := g.servedRowCopy(bs.p.ResidW(), 1)
	if err != nil {
		return err
	}
	g.chainIn[0], g.chainOut[0] = bs.x, h.xV[li]
	if err := cp.run(g, lc, cp.inst, g.chainIn[:], g.chainOut[:]); err != nil {
		return err
	}
	copy(sv.in[:sv.n], in)
	copy(sv.out[:sv.m], out)
	sel, tab := inst.bufs[f.sel], inst.bufs[f.table]
	inst.bufs[f.sel], inst.bufs[f.table] = h.selV[li], h.tabV[li]
	var ran unitLaunches
	if d := g.door; g.tokGate {
		// The gate after the router, before the experts' codes.
		gk := d.kerns[[2]int{len(st.sel), st.nExpert}]
		ran, err = sv.launchCodes(lc, inst, sv.in[:sv.n], sv.out[:sv.m], 0, f.split)
		switch {
		case err != nil:
		case gk == nil:
			err = fmt.Errorf("tier: block %d has no page gate formed for %d of %d experts", li, len(st.sel), st.nExpert)
		default:
			err = lc.direct(gk, 1, ir.SubgroupLanes, h.selV[li], h.tabV[li], d.gateV[li], d.bellV[li])
		}
		if err == nil {
			var rest unitLaunches
			rest, err = sv.launchCodes(lc, inst, sv.in[:sv.n], sv.out[:sv.m], f.split, len(f.codes))
			ran.add(rest)
		}
	} else {
		ran, err = sv.launchCodes(lc, inst, sv.in[:sv.n], sv.out[:sv.m], 0, len(f.codes))
	}
	inst.bufs[f.sel], inst.bufs[f.table] = sel, tab
	if err != nil {
		return err
	}
	g.Steps.Serve(kind)
	g.MatrixLaunches[kind] += ran.matrix
	g.AttendLaunches[kind] += ran.attend
	g.SplitAttends += ran.split
	g.WholeAttends += ran.whole
	g.SplitGroups += ran.parts
	return nil
}

// cardCheck settles a submission through: the selection log read where a
// segment ran its streamed blocks on the card, each such block's selection
// settled in order up to the first that missed (cardHits.miss), and the
// halves of the linear blocks from that one on left uncommitted. A
// submission that ran its streamed blocks the old way leaves what its fills
// saw as the device's last streamed step.
func (g *devTier) cardCheck(s backend.Session, segs []submitArgs, sid uint64) error {
	h := &g.hits
	h.miss = -1
	onCard, streamed := false, false
	for i := range segs {
		onCard = onCard || segs[i].onCard
		for li := segs[i].lo; li < segs[i].hi && !streamed; li++ {
			streamed = g.layers[li] != nil && g.layers[li].stream != nil
		}
	}
	if !onCard {
		if streamed {
			g.StreamSteps++
			if !h.tokMiss {
				g.CleanSteps++
			}
			h.ran(h.tokMiss, false)
			h.tokMiss = false
		}
		return nil
	}
	if g.tokGate {
		// The selections are in the bell once the output is read (settle).
		return nil
	}
	if err := s.Read(h.sel, u32b(h.host)); err != nil {
		return err
	}
	g.CardReads++
	words := h.selN / 4
	for i := range segs {
		a := &segs[i]
		if !a.onCard {
			continue
		}
		for li := a.lo; li < a.hi && h.miss < 0; li++ {
			l := g.layers[li]
			if l == nil || l.stream == nil {
				continue
			}
			st := l.stream
			sel := h.host[li*words : li*words+len(st.sel)]
			for _, e := range sel {
				if int(e) >= st.nExpert || st.slotOf[e] < 0 {
					h.miss = li
					break
				}
			}
			st.noteMiss(h.miss >= 0)
			if h.miss >= 0 {
				break
			}
			copy(st.sel, sel)
			st.count(g.hostFns[sid][li].uses)
			st.calls++
			for _, e := range st.sel {
				st.sp.touch(st, st.slotOf[e])
			}
			g.StreamCacheHits += len(sel)
			g.CardBlocks++
		}
	}
	h.ran(h.miss >= 0, true)
	g.StreamSteps++
	if h.miss < 0 {
		g.CleanSteps++
		return nil
	}
	g.CardResumes++
	kept := g.flips[:0]
	for _, l := range g.flips {
		if !g.layerFrom(l, h.miss) {
			kept = append(kept, l)
		}
	}
	g.flips = kept
	return nil
}

// layerFrom says l is block lo or a block after it. Callers hold g.mu.
func (g *devTier) layerFrom(l *layer, lo int) bool {
	for li := lo; li < len(g.layers); li++ {
		if g.layers[li] == l {
			return true
		}
	}
	return false
}

// cardResume runs session sid's step again from the block whose selection
// missed, the old way: x is that block's input rows from the log, and runs
// rs the step's, run i in scratch bss[i], those before the missed block
// skipped and the one holding it from it on. Callers hold g.mu, outside a
// Session.
func (g *devTier) cardResume(sid uint64, excl bool, rs []run, bss []*blockScratch, pos int, x []float32, cs nn.RopeTables, head *nn.Head) bool {
	b := g.hits.miss
	g.hits.miss = -1
	if b < 0 || b >= len(g.hits.xV) || len(x) != bss[0].p.ResidW() {
		g.fail(fmt.Sprintf("a step run on the card missed at block %d and has no rows to go again from", b))
		return false
	}
	if err := g.hits.xV[b].Read(f32b(x)); err != nil {
		g.fail("the missed block's input rows: " + err.Error())
		return false
	}
	g.cardForce = -1
	defer g.unforceCard()
	for i, r := range rs {
		if r.hi <= b {
			continue
		}
		lo := max(r.lo, b)
		h := (*nn.Head)(nil)
		if i == len(rs)-1 && head != nil {
			h = head
			g.CardHeads++
		}
		g.useGeom(r.geo)
		g.subs = append(g.subs[:0], submitArgs{})
		if !g.prologue(&g.subs[0], sid, bss[i], lo, r.hi, pos, x, r.tables(cs), h, false) {
			return false
		}
		g.CardRedone += r.hi - lo
		if !g.runSubs(sid, excl, x) {
			return false
		}
	}
	return true
}

// streamsIn says a block of [lo, hi) streams its experts. Callers hold g.mu.
func (g *devTier) streamsIn(lo, hi int) bool {
	for li := lo; li < hi; li++ {
		if l := g.layers[li]; l != nil && l.stream != nil {
			return true
		}
	}
	return false
}

// prewarmCard readies, at placement, what a streamed block run on the card
// needs in scratch bs: the device's tables and logs, and the copy its input
// rows are kept by. Callers hold g.mu.
func (g *devTier) prewarmCard(bs *blockScratch) {
	if bs == nil || bs.rows != 1 {
		return
	}
	g.cardBufs(bs.p.ResidW())
	for _, l := range g.layers {
		if l != nil && l.stream != nil && g.door != nil {
			g.gateFor(l.stream)
		}
	}
	if _, err := g.servedRowCopy(bs.p.ResidW(), 1); err != nil {
		g.fail("the copy of a streamed block's input rows: " + err.Error())
	}
}

// unforceCard leaves the next call's streamed blocks to cardMode's choice.
func (g *devTier) unforceCard() { g.cardForce = 0 }
