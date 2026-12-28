package gpu

import (
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device"
)

// A chain is one submission over runs of blocks in several scratch sets of
// one device (geomsets.go). A model whose blocks attend at more than one
// geometry runs each in its own set, and a token's runs were a submission
// each: the residual read back after one, uploaded before the next, a
// recording replayed per run -- a hybrid alternating three linear blocks
// and one attention block over 48 was 25 of them a token, each a driver
// crossing and a wait. Chained, each run is a segment of one submission:
// every segment's staging is written first, the segments' launches are one
// recording, each segment after the first takes its input rows from the one
// before it by a composed copy on the card, and only the last reads back --
// the head's answer, or x.
//
// A chain is a decode token's (layersChain) or a ragged step's rows
// (rowsChain), every run on one card and every block resident there and
// run whole. Anything else is declined before it runs and the runs go one
// by one, as before.

// chainRec is a chain's recording, keyed by every segment's key in order.
type chainRec struct {
	keys  []graphKey
	rec   backend.Recording
	used  uint64
	parts [device.NumParts]int
}

// layersChain runs session sid's runs rs of this device -- consecutive,
// each in its own scratch set, the last an empty one carrying the head
// where the head runs apart -- as one submission. taken is false where the
// chain was declined before anything ran: the caller then submits the runs
// one by one.
func (g *devTier) layersChain(sid uint64, rs []run, pos int, x []float32, cs device.RopeTables, head *device.Head) (ok, taken bool) {
	v := g.as(sid)
	if v == nil {
		return false, false
	}
	defer v.done()
	ok, taken = v.chainCall(sid, rs, pos, x, cs, head)
	if taken {
		v.dropEmbed()
	}
	return ok, taken
}

// A chain declined is a token paying a submission per run, which is the cost
// of a change of device on one card, so which condition declined it is a fact
// a run has to be able to state: without it "the runs chained" and "the chain
// was never attempted" are the same zero (RULE 10). First match wins.
const (
	chainTakes         = iota // not a decline
	chainOff                  // asked off: NoChain, Persist or PerLayerSubmit
	chainPhase                // the call runs in phases a chain cannot carry
	chainNotAToken            // not a decode token: a ragged step, or rows past one
	chainSetShape             // a run's scratch set is missing or another shape
	chainBlockKind            // a block a chain cannot carry whole
	chainStreamedBlock        // a streamed block not running on the card alone
	chainRowTables            // a block gathering from row tables
	chainCopyUnformed         // the segments' input copy was not formed at placement
	chainRowsUnfit            // a ragged step's rows did not fit the sets
	numChainDeclines
)

// ChainDeclineName is the reason a chain decline is counted under, by its
// index in Stats.ChainDeclines.
func ChainDeclineName(i int) string {
	switch i {
	case chainOff:
		return "asked off"
	case chainPhase:
		return "the call runs in phases"
	case chainNotAToken:
		return "not a decode token"
	case chainSetShape:
		return "a scratch set of another shape"
	case chainBlockKind:
		return "a block a chain cannot carry whole"
	case chainStreamedBlock:
		return "a streamed block not running on the card alone"
	case chainRowTables:
		return "a block gathering from row tables"
	case chainCopyUnformed:
		return "the segments' copy was not formed"
	case chainRowsUnfit:
		return "a ragged step's rows did not fit the sets"
	}
	return "chainable"
}

// chainable reports whether runs rs, the head's pointer head, can be one
// chained submission, run i in scratch bss[i], and names what declined it.
// Callers hold g.mu.
func (g *devTier) chainable(rs []run, bss []*blockScratch, head *device.Head) int {
	if g.NoChain || g.Persist || g.PerLayerSubmit {
		return chainOff
	}
	if len(g.bidir) > 0 || g.winPerRow || g.runPhase != 0 || g.ncPhase != 0 ||
		g.headPg != nil && !g.headPg.in {
		return chainPhase
	}
	for i, r := range rs {
		if r.lo == r.hi && (head == nil || i != len(rs)-1 || r.geo != (geoKey{})) {
			return chainSetShape
		}
		bs := bss[i]
		if bs == nil || bs.rows != bss[0].rows || bs.p.ResidW() != bss[0].p.ResidW() ||
			i > 0 && bs.pleIn != nil && bss[i-1].pleIn == nil {
			return chainSetShape
		}
		// A streamed block chains where it runs on the card alone
		// (cardhits.go): it reads nothing back mid-block.
		if !g.cardMode() && g.streamsIn(r.lo, r.hi) {
			return chainStreamedBlock
		}
		if d := g.blockDecline(r); d != chainTakes {
			return d
		}
		for li := r.lo; li < r.hi; li++ {
			if l := g.layers[li]; l != nil && l.stream != nil && !g.cardBlock(l, li, bs) {
				return chainStreamedBlock
			}
		}
	}
	// The copies a segment takes its input by, formed at placement
	// (prewarmChain): a step forms nothing.
	if !g.rowCopyFormed(bss[0].p.ResidW(), bss[0].rows) ||
		bss[0].pleIn != nil && !g.rowCopyFormed(bss[0].p.SideW, bss[0].rows) {
		return chainCopyUnformed
	}
	return chainTakes
}

// blocksChain reports whether every block of run r may be a chain's segment,
// by what the BLOCK is: the conditions chainable applies that do not read a
// scratch. A streamed block's also asks the scratch it would run in, so
// chainable keeps that one; this is the part a caller can ask before it has
// chosen a scratch at all, to split a device's runs AROUND one that cannot
// chain rather than give the whole group up. It is therefore conservative in
// the safe direction: false means the run certainly cannot be a segment, and
// true leaves chainable the last word.
func (g *devTier) blocksChain(r run) bool { return g.blockDecline(r) == chainTakes }

// blockDecline names what declines run r as a segment by its blocks alone,
// chainTakes where none does.
func (g *devTier) blockDecline(r run) int {
	for li := r.lo; li < r.hi; li++ {
		l := g.layers[li]
		switch {
		case l == nil || !l.ok || l.pg != nil && !l.pg.in || l.nonCausal || l.cut != 0:
			return chainBlockKind
		case len(l.rowTabs) > 0:
			return chainRowTables
		}
	}
	return chainTakes
}

// rowCopyFormed says the lane holds the copy of rows rows of w floats
// formed (servedRowCopy). Callers hold g.mu.
func (g *devTier) rowCopyFormed(w, rows int) bool {
	gr := g.copyGraphs[w]
	if gr == nil {
		return false
	}
	sv, ok := g.served[servedKey{kind: device.PartCopy, graph: gr, rows: rows}]
	return ok && sv != nil
}

// setScratch is set k's decode scratch, the set in use or not. Callers hold
// g.mu.
func (g *devTier) setScratch(k geoKey) *blockScratch {
	if k == g.geoCur {
		return g.bs
	}
	return g.geoSets[k].bs
}

// chainBegin reports whether rs chain as one token, under g.mu, and forces
// the chain's streamed blocks onto the card when they do.
func (g *devTier) chainBegin(rs []run, head *device.Head) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.chainBS = g.chainBS[:0]
	for _, r := range rs {
		g.chainBS = append(g.chainBS, g.setScratch(r.geo))
	}
	why := chainTakes
	switch {
	case g.rag != nil || g.chainBS[0] == nil || g.chainBS[0].rows != 1:
		why = chainNotAToken
	default:
		why = g.chainable(rs, g.chainBS, head)
	}
	if why != chainTakes {
		g.ChainDeclines[why]++
		return false
	}
	// The chain's streamed blocks run on the card, as chainable found:
	// decided once for the call, whatever another session's step settles
	// meanwhile.
	for _, r := range rs {
		if g.streamsIn(r.lo, r.hi) {
			g.cardForce = 1
		}
	}
	return true
}

// chainCall is layersChain in session sid's view.
func (g *devTier) chainCall(sid uint64, rs []run, pos int, x []float32, cs device.RopeTables, head *device.Head) (ok, taken bool) {
	// Grown first: a set the growth rebuilds is freed, and a chain that took
	// its sets before would run in the freed ones.
	if !g.ensureKVCap(sid, pos+1) {
		return false, true
	}
	if !g.chainBegin(rs, head) {
		return false, false
	}
	defer g.unforceCard()
	if g.injectedFail() {
		return false, true
	}
	g.pgRows = g.pagedRows(sid, g.pgRows, 1, 1, pos, nil)
	if !g.pagedAppendRows(sid, g.pgRows) {
		return false, true
	}
	return g.chainRun(sid, rs, pos, x, cs, head), true
}

// chainRun runs the chain of runs rs, run i in scratch g.chainBS[i], once
// its pages are taken. Callers do not hold g.mu.
func (g *devTier) chainRun(sid uint64, rs []run, pos int, x []float32, cs device.RopeTables, head *device.Head) bool {
	lo, hi := rs[0].lo, rs[len(rs)-1].hi
	if head != nil && !g.headHold(hi, lo, hi, true) {
		return false
	}
	if head != nil {
		defer g.headLetGo()
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.recSteps = 0
	// Every block held for the submission, so no other session's page-in
	// sends one away before it reads it.
	for i, r := range rs {
		if !g.holdPages(r.lo, r.hi) {
			for _, o := range rs[:i] {
				g.dropPages(o.lo, o.hi)
			}
			g.fail("a chained block was paged out before its submission")
			return false
		}
	}
	defer func() {
		for _, r := range rs {
			g.dropPages(r.lo, r.hi)
		}
	}()
	for _, r := range rs {
		g.keepMarkHalves(sid, r.lo, r.hi)
	}
	// The input rows gathered where they were promised: a set other than
	// the first run's gathers them in a segment of its own, which leads. A
	// ragged step's are made real (layersOnce).
	lead := g.rag == nil && g.embPend != nil && g.embPend.geo != rs[0].geo
	n := len(rs)
	if lead {
		n++
		g.chainBS = append(g.chainBS, nil)
		copy(g.chainBS[1:], g.chainBS)
		g.chainBS[0] = g.setScratch(g.embPend.geo)
	}
	excl := g.waitTurn(sid, g.rag, lo, hi, g.chainBS...)
	g.prologueHeld = true
	defer func() { g.prologueHeld = false }()
	prev := g.geoCur
	defer g.useGeom(prev)
	if len(g.segBytes) < n {
		g.segBytes = append(g.segBytes, make([]stagingBytes, n-len(g.segBytes))...)
	}
	g.subs = append(g.subs[:0], make([]submitArgs, n)...)
	seg := 0
	if lead {
		g.useGeom(g.embPend.geo)
		g.subs[0].lead = true
		if !g.segPrologue(0, sid, lo, lo, pos, x, cs, nil, false) {
			return false
		}
		seg++
	}
	for i, r := range rs {
		g.useGeom(r.geo)
		h := (*device.Head)(nil)
		if i == len(rs)-1 {
			h = head
		}
		if !g.segPrologue(seg, sid, r.lo, r.hi, pos, x, r.tables(cs), h, seg > 0) {
			return false
		}
		seg++
	}
	g.retireChains(sid)
	t0 := time.Now()
	ok := g.runSubs(sid, excl, x)
	if ok {
		g.noteSubmit(g.chainBS[0].rows, hi-lo, time.Since(t0))
		g.Chains++
		g.ChainRuns += n
	}
	if ok && g.hits.miss >= 0 {
		bss := g.chainBS[len(g.chainBS)-len(rs):]
		ok = g.cardResume(sid, excl, rs, bss, pos, x, cs, head)
	}
	return ok
}

// segPrologue is the prologue of the chain's segment i, its staging bytes
// its own: every segment's are written in the one session, after every
// prologue. Callers hold g.mu.
func (g *devTier) segPrologue(i int, sid uint64, lo, hi, pos int, x []float32, cs device.RopeTables, head *device.Head, chained bool) bool {
	g.subBytes, g.segBytes[i] = g.segBytes[i], g.subBytes
	ok := g.prologue(&g.subs[i], sid, g.chainBS[i], lo, hi, pos, x, cs, head, chained)
	g.subBytes, g.segBytes[i] = g.segBytes[i], g.subBytes
	return ok
}

// chainTake is segment cur's input: the segment before it's rows, x and the
// per-layer inputs, copied on the card by the composer's copy.
func (g *devTier) chainTake(lc *launcher, prev, cur *submitArgs) error {
	sv, err := g.servedRowCopy(cur.p.ResidW(), cur.R)
	if err != nil {
		return err
	}
	g.chainIn[0], g.chainOut[0] = prev.bs.x, cur.bs.x
	if err := sv.run(g, lc, sv.inst, g.chainIn[:], g.chainOut[:]); err != nil {
		return err
	}
	if cur.bs.pleIn == nil || prev.bs.pleIn == nil {
		return nil
	}
	sv, err = g.servedRowCopy(cur.p.SideW, cur.R)
	if err != nil {
		return err
	}
	g.chainIn[0], g.chainOut[0] = prev.bs.pleIn, cur.bs.pleIn
	return sv.run(g, lc, sv.inst, g.chainIn[:], g.chainOut[:])
}

// prewarmChain forms the copies a chain's segments take their input by
// (chainTake) at bs's rows, at placement: a step composes nothing. Callers
// hold g.mu.
func (g *devTier) prewarmChain(bs *blockScratch) {
	if !g.geoUsed || bs == nil || bs.rows < 1 {
		return
	}
	if _, err := g.servedRowCopy(bs.p.ResidW(), bs.rows); err != nil {
		g.fail("a chain's copy: " + err.Error())
	}
	if bs.pleIn != nil {
		if _, err := g.servedRowCopy(bs.p.SideW, bs.rows); err != nil {
			g.fail("a chain's copy: " + err.Error())
		}
	}
}

// recordable reports whether the submission's segments may be recorded
// and replayed: each would be on its own.
func (g *devTier) recordable(segs []submitArgs, streamed bool) bool {
	if g.NoGraph || g.graphOff || g.PerLayerSubmit || streamed || g.blockFaultArmed() {
		return false
	}
	for i := range segs {
		a := &segs[i]
		if a.R > 1 && a.rag == nil || !a.parOK || a.paging || a.bs.pkv != nil && a.bs.pkv.st != nil {
			return false
		}
	}
	return true
}

// chainAt is the lane's recording of a chain of segs' keys, or -1.
func (l *lane) chainAt(segs []submitArgs) int {
	for i := range l.chains {
		if sameKeys(l.chains[i].keys, segs) {
			return i
		}
	}
	return -1
}

// sameKeys says segs are keyed ks, in order.
func sameKeys(ks []graphKey, segs []submitArgs) bool {
	if len(ks) != len(segs) {
		return false
	}
	for j := range segs {
		if ks[j] != segs[j].key {
			return false
		}
	}
	return true
}

// recordingOf is the recording that serves segs.
func (g *devTier) recordingOf(segs []submitArgs) (backend.Recording, bool) {
	if len(segs) == 1 {
		r, ok := g.recs[segs[0].key]
		return r, ok
	}
	if i := g.chainAt(segs); i >= 0 {
		return g.chains[i].rec, true
	}
	return nil, false
}

// keepRecording keeps r, which holds parts, as segs' recording.
func (g *devTier) keepRecording(segs []submitArgs, r backend.Recording, parts [device.NumParts]int) {
	if len(segs) == 1 {
		if g.recs == nil {
			g.recs = make(map[graphKey]backend.Recording)
		}
		if g.recParts == nil {
			g.recParts = map[graphKey][device.NumParts]int{}
		}
		g.recs[segs[0].key] = r
		g.recParts[segs[0].key] = parts
		return
	}
	ks := make([]graphKey, len(segs))
	for j := range segs {
		ks[j] = segs[j].key
	}
	g.chains = append(g.chains, chainRec{keys: ks, rec: r, parts: parts})
}

// forgetRecording drops segs' recording, which its caller has retired.
func (g *devTier) forgetRecording(segs []submitArgs) {
	if len(segs) == 1 {
		delete(g.recs, segs[0].key)
		return
	}
	if i := g.chainAt(segs); i >= 0 {
		g.chains = append(g.chains[:i], g.chains[i+1:]...)
	}
}

// replayed marks segs' recording used now and returns the parts it holds.
func (g *devTier) replayed(segs []submitArgs) [device.NumParts]int {
	g.recTick++
	if len(segs) == 1 {
		if g.recUsed == nil {
			g.recUsed = map[graphKey]uint64{}
		}
		g.recUsed[segs[0].key] = g.recTick
		return g.recParts[segs[0].key]
	}
	if i := g.chainAt(segs); i >= 0 {
		g.chains[i].used = g.recTick
		return g.chains[i].parts
	}
	return [device.NumParts]int{}
}

// retireChains retires, before a chain of g.subs misses its recording, the
// lane's recordings of the same chain at another position grain, whose
// score and key counts are the positions', and past the session's bound its
// least recently used. Callers hold g.mu, outside a Session.
func (g *devTier) retireChains(sid uint64) {
	if g.chainAt(g.subs) >= 0 {
		return
	}
	for i := 0; i < len(g.chains); {
		if g.olderChain(g.chains[i].keys) {
			g.stale = append(g.stale, g.chains[i].rec)
			g.chains = append(g.chains[:i], g.chains[i+1:]...)
			continue
		}
		i++
	}
	for {
		mine, lru := 0, -1
		for i := range g.chains {
			if g.chains[i].keys[0].sid != sid {
				continue
			}
			mine++
			if lru < 0 || g.chains[i].used < g.chains[lru].used {
				lru = i
			}
		}
		if mine < maxGraphs {
			break
		}
		g.stale = append(g.stale, g.chains[lru].rec)
		g.chains = append(g.chains[:lru], g.chains[lru+1:]...)
	}
	g.freeStale()
}

// olderChain says ks is g.subs' chain at another position grain.
func (g *devTier) olderChain(ks []graphKey) bool {
	if len(ks) != len(g.subs) {
		return false
	}
	for j := range ks {
		k := ks[j]
		k.scoreN, k.keys = g.subs[j].key.scoreN, g.subs[j].key.keys
		if k != g.subs[j].key {
			return false
		}
	}
	return true
}

// dropChains retires the lane's chain recordings, session sid's or, with
// all, every one. Callers hold g.mu.
func (l *lane) dropChains(sid uint64, all bool) {
	for i := 0; i < len(l.chains); {
		if all || l.chains[i].keys[0].sid == sid {
			l.stale = append(l.stale, l.chains[i].rec)
			l.chains = append(l.chains[:i], l.chains[i+1:]...)
			continue
		}
		i++
	}
}

// gatherRows is submission a's input rows gathered by the composer's form
// (device.ComposedEmbed) into its scratch, from the ids staging wrote.
func (g *devTier) gatherRows(lc *launcher, a *submitArgs) error {
	sv, err := g.servedEmbed(a.gbs, a.R)
	if err != nil {
		return err
	}
	outs, err := a.bs.embedOuts(a.gbs.embStreams(), a.R, a.gbs.embWritesSide())
	if err != nil {
		return err
	}
	return sv.runAs(g, lc, sv.inst, a.pe.kind, nil, outs)
}

// rowsChainFits groups st's runs and readies each run's rows, under g.mu:
// chainTakes when the step chains, failed when grouping failed.
func (g *devTier) rowsChainFits(rs []run, st *ragStep, head *device.Head) (why int, failed bool) {
	sid, n := st.self, len(st.pos)
	g.mu.Lock()
	defer g.mu.Unlock()
	// The step's runs are grouped before any block's recurrent pools are
	// readied for them (prepRecRows reads the sessions they name).
	linear := false
	for _, r := range rs {
		linear = linear || g.linearIn(r.lo, r.hi)
	}
	if linear || st.sid != nil {
		if err := g.groupRuns(sid, st); err != nil {
			g.fail("rows: " + err.Error())
			return chainTakes, true
		}
	}
	prev := g.geoCur
	g.chainBS = g.chainBS[:0]
	fit, pad := true, 0
	for i, r := range rs {
		g.useGeom(r.geo)
		h := (*device.Head)(nil)
		if i == len(rs)-1 {
			h = head
		}
		composed := g.rowsComposed(r.lo, r.hi) || r.lo == r.hi && g.headReserved()
		grp, w := g.pagedCall(r.lo, r.hi, n), g.promptW
		if composed {
			grp = min(grp, max(g.promptW, 1))
		} else {
			w = g.rowsWidth(r.lo, n)
		}
		if grp < n || w > device.MaxPrefillChunk || g.bs == nil || h != nil && (g.bs.head == nil || !g.bs.head.ok) {
			fit = false
			break
		}
		if !composed {
			w = g.batchFor(w)
		}
		if w <= 0 || !g.prepRagged(g.bbs[w], h, n) {
			fit = false
			break
		}
		if g.linearIn(r.lo, r.hi) && !g.prepRecRows(sid, r.lo, r.hi, st) {
			fit = false
			break
		}
		pad += w - n
		g.chainBS = append(g.chainBS, g.bbs[w])
	}
	g.useGeom(prev)
	why = chainRowsUnfit
	if fit {
		why = g.chainable(rs, g.chainBS, head)
	}
	if why != chainTakes {
		g.ChainDeclines[why]++
		return why, false
	}
	g.RowsSteps += len(rs)
	g.RowsPadded += pad
	return chainTakes, false
}

// rowsChain is layersRows over runs rs of this device, a ragged step's rows
// st in each, as one chained submission; taken is false where the step was
// declined before anything ran. Callers hold the view (as) and not g.mu.
func (g *devTier) rowsChain(rs []run, st *ragStep, x []float32, cs device.RopeTables, head *device.Head) (ok, taken bool) {
	pos, sid := st.pos, st.self
	n := len(pos)
	if n < 1 || len(st.slot) != n || g.NoBatch || g.rowsFaulted("noswa") {
		return false, false
	}
	why, failed := g.rowsChainFits(rs, st, head)
	if failed {
		return false, true
	}
	if why != chainTakes {
		return false, false
	}
	g.pgRows = g.pagedRows(sid, g.pgRows, n, n, 0, st)
	if !g.pagedAppendRows(sid, g.pgRows) {
		return false, true
	}
	if head != nil && len(head.Tokens) < n {
		head.Tokens = make([]int32, n)
	}
	g.mu.Lock()
	g.rag = st
	g.mu.Unlock()
	ok = g.chainRun(sid, rs, 0, x, cs, head)
	g.mu.Lock()
	defer g.mu.Unlock()
	g.rag = nil
	if !ok {
		return false, true
	}
	if st.sid != nil {
		g.SessionRows += n
	}
	for _, r := range rs {
		nl := 0
		for li := r.lo; li < r.hi; li++ {
			if l := g.layers[li]; l.linear {
				nl++
			} else if l.mla {
				g.RowsLatent++
			}
		}
		if nl > 0 {
			g.RecChainRows += (n - len(st.runs)) * nl
		}
	}
	return true, true
}
