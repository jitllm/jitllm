package gpu

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/nn"
)

// A non-causal run's set is sized to the call it runs, not to the largest
// call the model states.
//
// A non-causal set (geoNonCausal) runs one call per submission -- a picture's
// patches, a clip's frames, a motion's -- and every kernel it builds bakes its
// row count, so the set is built for a number of rows, runRowCap, which capped
// hands every block plan in the run as its MaxSeq: the scratch, the score rows,
// the shared k/v pair (transientkv.go) and the batched twins all follow it. A
// run's own MaxSeq is the largest input it takes, which a dynamic-resolution
// run puts far past any call a session makes -- 65536 patches on HunyuanOCR. The set used to be built for that at
// placement: 5,669,846,908 bytes of scratch on HunyuanOCR, allocated before
// the budget (2.3 GB on an integrated GPU, host RAM there) was asked, and every
// call ran all 65536 rows for a picture of a thousand.
//
// Placement builds the set for setStartRows rows, or the run's MaxSeq when that
// is smaller (a fixed-grid run's span). ReserveRows -- before a
// picture's blocks run, outside any submission, as ReserveKV is for a
// history -- moves it to the picture's rows rounded up to an eighth of the
// power of two above them (setRowsFor): up when the picture has more rows than the set, after asking the
// budget for the build's bytes, extrapolated from the set it replaces; down
// when setShrinkCalls calls in a row have needed half the set or less, so a
// large picture once does not make every later one run its rows, and calls
// whose sizes alternate (an encoder's questions, short and long) do not
// rebuild the set -- and compile its kernels -- at every call. A picture the budget cannot hold is
// refused with nothing allocated, and the instance takes non-causal blocks to the CPU until
// it fits (engine.Instance.reserveRows): the picture encodes on the host,
// never out of memory. The last non-causal block to leave takes the set with it
// (dropIdleNonCausal), and so does a first block the budget refused.

// setStartRows is the rows a non-causal set is built for at placement, before a
// picture's size is known, and the narrowest width widthFor doubles from. It
// is this code's choice, unmeasured.
const setStartRows = 1024

// setShrinkCalls is how many calls in a row must need half the set or less
// before ReserveRows shrinks it.
const setShrinkCalls = 8

// rowSet is one non-causal set's sizing and the k/v pair its blocks share
// (transientkv.go). cap is the rows the set is built for and max the largest
// grid a block placed in it takes; keys the keys its k/v pairs and score rows
// hold when it is row-chunked (LayersPhase), a picture of keys rows running
// cap rows a call, 0 when it takes a picture whole; small the calls in a row
// it was more than twice what they needed (ReserveRows), which shrinks it at
// setShrinkCalls; first the rows it was first built for, every width a
// picture's set takes doubling from it up to max (widthFor), each formed at
// the placement (prewarmRunWidths); chunk, for a width whose whole set did
// not fit there, the chunk its row-chunked set was formed at; warm the
// largest grid and the count of its blocks the widths were last formed for,
// so a placement that changes neither forms nothing; tkv the pair and
// tkvRefs how many hold it.
type rowSet struct {
	cap, max, keys, small, first int
	chunk                        map[int]int
	warm                         [2]int
	tkv                          *kvPair
	tkvRefs                      int
}

// rowSetOf is set k's sizing, made on first use. Callers hold g.mu.
func (g *devTier) rowSetOf(k geoKey) *rowSet {
	if g.vis == nil {
		g.vis = map[geoKey]*rowSet{}
	}
	v := g.vis[k]
	if v == nil {
		v = &rowSet{}
		g.vis[k] = v
	}
	return v
}

// vs is the sizing of the set in use. Callers hold g.mu.
func (g *devTier) vs() *rowSet { return g.rowSetOf(g.geoCur) }

// runRowSet is the sizing of the device's widest non-causal set that is not a
// decision head's, a zero one for none: what Stats reports and a chunked call
// reads. Callers hold g.mu.
func (g *devTier) runRowSet() *rowSet {
	out := &rowSet{}
	for k, v := range g.vis {
		if k.flags&geoNonCausal != 0 && k.flags&geoNCHead == 0 && v.cap > out.cap {
			out = v
		}
	}
	return out
}

// runSets is the keys of the non-causal sets this device's blocks run in,
// a decision head's aside (it moves with its encoder's). Callers hold g.mu.
func (g *devTier) runSets() []geoKey {
	var out []geoKey
	for _, l := range g.layers {
		if l != nil && l.geo.flags&geoNonCausal != 0 && l.geo.flags&geoNCHead == 0 && !slices.Contains(out, l.geo) {
			out = append(out, l.geo)
		}
	}
	return out
}

// holdsSet reports whether a block of this device runs in set k. Callers
// hold g.mu.
func (g *devTier) holdsSet(k geoKey) bool {
	for _, l := range g.layers {
		if l != nil && l.geo == k {
			return true
		}
	}
	return false
}

// setGrain is the finest step a run's rows move in: a multiple of
// batchGrain, which every batched kernel the set runs divides. The second
// factor of two is this code's choice, halving the widths a small picture can
// take, each its own set of batched twins.
const setGrain = 2 * batchGrain

// setRowsFor is the rows a non-causal set is built for to take a call of n rows:
// n rounded up to an eighth of the power of two at or above it, at least
// setGrain -- at most a quarter more rows than the picture has, and a few
// widths an octave, each its own set of batched twins -- and never past most,
// the run's largest grid.
func setRowsFor(n, most int) int {
	step := setGrain
	for step*8 < n {
		step *= 2
	}
	return min(roundUp(max(n, 1), step), most)
}

// widthFor is the width a picture of n rows takes the set at: its first,
// doubled until it holds n, never past its largest grid. Every one is formed
// at the placement (prewarmRunWidths), so a picture's encode allocates its
// set and composes nothing.
func (v *rowSet) widthFor(n int) int {
	w := max(v.first, 1)
	for w < n && w < v.max {
		w *= 2
	}
	return min(w, v.max)
}

// prewarmRunWidths forms each non-causal set's parts at every width a
// picture's set takes (widthFor), building the set at each in turn and then
// as it was: the composer runs at the placement, and an encode only
// allocates. A width whose whole set does not fit forms the row-chunked set a
// picture of it takes (chunkRun), its chunk kept in the set's chunk.
// Callers hold g.mu.
func (g *devTier) prewarmRunWidths() {
	for _, k := range g.runSets() {
		g.prewarmSetWidths(k)
	}
}

// prewarmSetWidths is prewarmRunWidths for set k. Callers hold g.mu.
func (g *devTier) prewarmSetWidths(k geoKey) {
	home := g.geoCur
	g.useGeom(k)
	defer g.useGeom(home)
	if g.NoPromptPrewarm || g.vs().first == 0 {
		return
	}
	runs := 0
	for _, l := range g.layers {
		if l != nil && l.geo == k {
			runs++
		}
	}
	if g.vs().warm == [2]int{g.vs().max, runs} {
		return
	}
	g.vs().warm = [2]int{g.vs().max, runs}
	if g.bs == nil {
		return
	}
	plan := g.bs.p
	plan.MaxSeq = g.vs().max
	first, keys, why := g.vs().cap, g.vs().keys, g.LastErr
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	back := func() bool {
		g.dropGraph()
		g.vs().keys = 0
		return g.setComposedAt(&plan, first)
	}
	for w := g.vs().first; ; w = min(2*w, g.vs().max) {
		if w != first || keys != 0 {
			g.dropGraph()
			g.vs().keys = 0
			if !g.setComposedAt(&plan, w) || !g.headSetAt(w) {
				if !back() {
					break
				}
				g.chunkRun(w, w)
			}
			g.formTables(g.bs)
		}
		if w >= g.vs().max {
			break
		}
	}
	if (g.vs().cap != first || g.vs().keys != 0) && !back() {
		g.fail(fmt.Sprintf("%s; and the non-causal set at its first %d rows could not be rebuilt after its widths formed: %s",
			why, first, g.LastErr))
		return
	}
	if keys != 0 {
		g.chunkRun(keys, keys)
	}
	g.fail(why)
}

// buildRunScratch builds the set in use's scratch from plan p at runRowCap
// rows. Callers hold g.mu with the non-causal set in use.
func (g *devTier) buildRunScratch(p *nn.LayerPlan) bool {
	cp := g.capped(p)
	rows := cp.MaxSeq
	if g.vs().keys > 0 {
		rows = g.vs().cap // a row-chunked set: chunk rows, every key's width
	}
	g.bs = g.initScratch(&cp, rows)
	return g.bs != nil
}

// runPlanesAt is setPlanes for a set of rows rows whose score rows are
// keys wide: a row-chunked set's (LayersPhase), where keys is the picture's.
func (g *devTier) runPlanesAt(p *nn.LayerPlan, rows, keys int) (int, int64) {
	q := *p
	q.MaxSeq = keys
	_, rc := planeChunk(rows, q.NHead, scoreStride(&q, rows), g.tiles.qtile, g.tiles.atile, g.planeBudget())
	qt, at := g.tiles.qtile, g.tiles.atile
	for rc%qt != 0 {
		qt /= 2
	}
	for rc%at != 0 {
		at /= 2
	}
	ss := scoreStride(&q, rc)
	ar, _ := planeChunk(rc, q.NHead, ss, qt, at, g.planeBudget())
	planes := int64(2)
	if attendSoftcap(q.Graph) != 0 {
		planes = 3
	}
	return rc, planes * int64(ar*q.NHead*ss*4)
}

// planeBytes is what bs's score planes hold.
func planeBytes(bs *blockScratch) int64 {
	n := int64(2)
	if attendSoftcap(bs.p.Graph) != 0 {
		n = 3
	}
	return n * int64(bs.arows*bs.p.NHead*bs.sstride*4)
}

// runKV is every non-causal k/v pair of the non-causal set in use: the shared
// one (the encoder's set's) and any a block holds of its own (transientKV
// could not share). Callers hold g.mu.
func (g *devTier) runKV() []*kvPair {
	var out []*kvPair
	if g.vs().tkv != nil {
		out = append(out, g.vs().tkv)
	}
	for _, l := range g.layers {
		if l == nil || l.geo != g.geoCur {
			continue
		}
		for _, kvp := range l.kv {
			if kvp != nil && !kvp.shared && !kvp.paged {
				out = append(out, kvp)
			}
		}
	}
	return out
}

// runGrowth is what moving the set from old to rows rows adds to the budget,
// the old set freed first: the scratch's bytes extrapolated by the rows from
// what old measured, its score planes priced exactly (they are capped, not
// linear: planeChunk), and the k/v pairs at the new rows. An estimate, asked
// before anything is allocated; the build itself is charged by measurement
// and checked again.
func (g *devTier) runGrowth(old *blockScratch, rows int) int64 {
	return g.runGrowthAt(old, rows, rows)
}

// runGrowthAt is runGrowth for a set of rows rows over keys keys: the
// scratch scales with the rows, the score planes and k/v pairs with the keys.
func (g *devTier) runGrowthAt(old *blockScratch, rows, keys int) int64 {
	p := old.p
	p.MaxSeq = keys
	rc, planes := g.runPlanesAt(&p, rows, keys)
	lin := old.bytes - planeBytes(old)
	need := max(lin, 0)*int64(rc)/int64(max(old.rows, 1)) + planes - old.bytes
	cache, vcache := g.kvCacheBytes(&p, keys)
	for _, kvp := range g.runKV() {
		need += int64(cache+vcache) - int64(kvp.bytes)
	}
	// The non-causal blocks' composed parts the set holds scale with its rows as
	// its scratch does.
	if parts := old.partBytes(); parts > 0 {
		need += parts*int64(rc)/int64(max(old.rows, 1)) - parts
	}
	return need
}

// partBytes is what bs holds of its composed parts: their instances at its
// rows and the arena they share.
func (bs *blockScratch) partBytes() int64 {
	var n int64
	for _, in := range bs.prompt {
		n += int64(in.bytes)
	}
	if a := bs.arena; a != nil {
		for _, m := range a.n {
			n += int64(m)
		}
	}
	return n
}

// ReserveRows makes the set block li runs in able to take a call of n rows
// (nn.RowsReserver): it grows to n, or shrinks to it when it has been twice
// what the calls needed for setShrinkCalls calls in a row, and false -- with
// the set as it was -- is a budget that cannot hold it. A device not holding
// block li as a non-causal block has nothing to size. Blocks entered by one
// block that attend at more than one geometry run a set of each, so every
// one of them is sized. Callers must NOT hold g.mu: a resize drops the
// captured graph and compiles.
func (g *devTier) ReserveRows(li, n int) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	l := g.layers[li]
	if l == nil || l.geo.flags&geoNonCausal == 0 {
		return true
	}
	home := g.geoCur
	defer g.useGeom(home)
	// Block li's set, then every other set entered where it is on this
	// device -- past the history, or a non-causal text model's -- one per
	// geometry its blocks attend at.
	var ks [4]geoKey
	sets := append(ks[:0], l.geo)
	for _, o := range g.layers {
		if o != nil && sameEnters(o.geo, l.geo) && !slices.Contains(sets, o.geo) {
			sets = append(sets, o.geo)
		}
	}
	for _, k := range sets {
		g.useGeom(k)
		if !g.reserveSetRows(n) {
			return false
		}
	}
	return true
}

// geometrySplit says the blocks entered where set k's are run in more than
// one set on this device: they attend at more than one geometry. Callers
// hold g.mu.
func (g *devTier) geometrySplit(k geoKey) bool {
	for _, l := range g.layers {
		if l != nil && sameEnters(l.geo, k) && l.geo != k {
			return true
		}
	}
	return false
}

// reserveSetRows is ReserveRows for the set in use. Callers hold g.mu.
func (g *devTier) reserveSetRows(n int) bool {
	if n > g.vs().max {
		g.fail(fmt.Sprintf("a call of %d rows on a run whose largest grid is %d", n, g.vs().max))
		return false
	}
	want := g.vs().widthFor(n)
	if g.vs().keys == 0 && n <= g.vs().cap && !g.runHeld() {
		// The whole set's composed parts are not held beside the blocks
		// placed: the picture takes a chunked set.
		g.vs().small = 0
		return g.chunkRun(n, want)
	}
	if g.vs().keys == 0 && (want == g.vs().cap || n <= g.vs().cap && 2*want > g.vs().cap) {
		g.vs().small = 0
		return true
	}
	if g.vs().keys == 0 && n <= g.vs().cap {
		if g.vs().small++; g.vs().small < setShrinkCalls {
			return true
		}
	}
	g.vs().small = 0
	// A row-chunked set holds a picture its keys cover, for as long as a
	// whole set still does not fit: tried first, since a picture taken
	// whole is fewer submissions.
	if g.resizeRun(n, want) {
		return true
	}
	if g.vs().keys >= n && g.vs().keys < 2*want {
		return true
	}
	return g.chunkRun(n, want)
}

// RowsChunk is the rows a row-chunked non-causal set takes a call (LayersPhase),
// 0 when the set takes a picture whole. Read after ReserveRows.
func (g *devTier) RowsChunk() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if v := g.runRowSet(); v.keys != 0 {
		return v.cap
	}
	return 0
}

// runKeep is the room a streamed run's set must leave: minSlots of the
// widest block to swap through, 0 for a resident run. Callers hold g.mu.
func (g *devTier) runKeep() int64 {
	for li, l := range g.layers {
		if l != nil && l.geo == g.geoCur && g.stream[li] {
			return int64(minSlots) * int64(g.widest)
		}
	}
	return 0
}

// runWindowed reports a non-causal block that masks keys by row windows, which
// a row-chunked call cannot: the windows are rows of the whole picture.
// Callers hold g.mu.
func (g *devTier) runWindowed() bool {
	for _, l := range g.layers {
		if l != nil && l.geo == g.geoCur && l.windowed {
			return true
		}
	}
	return false
}

// chunkRun builds the non-causal set row-chunked when no whole set for a
// picture of n rows fits: k/v pairs and score rows for want keys, the rest
// of the scratch for a chunk of rows, the widest chunk that fits, halving
// down to setGrain. The run then runs a span block by block in two
// phases a chunk at a time (LayersPhase). Refused for windowed runs, a
// trunk whose decision head holds a set resized with it (geoNCTrunk), a call
// of more than one geometry (each set would have to take the one chunk
// RowsChunk reports), and where even the narrowest chunk does not fit.
// Callers hold g.mu with the set in use.
func (g *devTier) chunkRun(n, want int) bool {
	if g.NoNonCausalChunks || g.runWindowed() || g.geoCur.flags&geoNCTrunk != 0 && g.hasHeadSet() ||
		g.geometrySplit(g.geoCur) {
		return false
	}
	old := g.bs
	if old == nil {
		return false
	}
	keep := g.runKeep()
	plan := old.p
	plan.MaxSeq = g.vs().max
	prevCap, prevKeys, why := g.vs().cap, g.vs().keys, g.LastErr
	// A call takes the chunk its width was formed at (prewarmRunWidths);
	// the placement searches for the widest that fits and keeps it.
	top, formed := g.vs().chunk[want]
	if !g.prewarming && !formed {
		g.failRoom(fmt.Sprintf("%s; and no row-chunked set of %d keys was formed at the placement", why, want))
		return false
	}
	if !formed {
		top = roundUp(want/2, setGrain)
	}
	for c := top; c >= setGrain; c = roundUp(c/2, setGrain) {
		need := g.runGrowthAt(old, c, want) + keep
		if need > 0 && !g.room(uint64(need)) {
			g.reclaim(uint64(need), -1, g.place())
		}
		if !g.room(uint64(max(need, 0))) {
			if c == setGrain {
				break
			}
			continue
		}
		g.dropGraph()
		g.vs().keys = want
		if g.setComposedAt(&plan, c) && (keep == 0 || g.slots() >= minSlots) {
			g.ChunkedSets++
			if g.prewarming {
				if g.vs().chunk == nil {
					g.vs().chunk = map[int]int{}
				}
				g.vs().chunk[want] = c
			}
			return true
		}
		g.vs().keys = prevKeys
		if !g.rebuildAt(&plan, prevCap) {
			g.fail(fmt.Sprintf("%s; and the set's %d rows could not be rebuilt: %s", why, prevCap, g.LastErr))
			return false
		}
		if c == setGrain || !g.prewarming {
			break
		}
	}
	g.failRoom(fmt.Sprintf("%s; and no chunk of %d rows down to %d fits beside the picture's %d keys",
		why, top, setGrain, want))
	return false
}

// resizeRun moves the set in use to want rows for a call of n. Callers
// hold g.mu with the set in use.
func (g *devTier) resizeRun(n, want int) bool {
	old := g.bs
	if old == nil {
		g.fail("a non-causal block with no scratch set")
		return false
	}
	// A streamed run swaps its blocks through the device's slots, so
	// the set may take the room the resident ones hold but must leave
	// minSlots of the widest block to swap through; a set that leaves
	// fewer is refused as before, and the blocks run on the CPU.
	keep := g.runKeep()
	if want > g.vs().cap || g.vs().keys > 0 {
		// Asked before anything is allocated. The step may not fit where the
		// picture's own rows would.
		need := g.runGrowth(old, want) + keep
		// A set that does not fit takes its attention in narrower passes
		// first: the score planes are the part of it that does not scale
		// with the rows' activations, and a pass more is cheap beside a
		// picture the device refuses.
		for need > 0 && !g.room(uint64(need)) && g.planeBudget()/2 >= minPlaneBudget {
			g.planeCap = g.planeBudget() / 2
			need = g.runGrowth(old, want) + keep
		}
		// A streamed block resident in a slot is room: it pages out, and in
		// again when its turn in the call comes (paging is the design). A
		// resident placement's blocks are not victims (victim, streamed).
		if need > 0 && !g.room(uint64(need)) {
			g.reclaim(uint64(need), -1, g.place())
		}
		if !g.room(uint64(max(need, 0))) {
			g.failRoom(fmt.Sprintf("a picture of %d rows: the non-causal set at %d rows needs about %d bytes "+
				"more than it holds, and %d of %d are used", n, want, need, g.used, g.limit))
			return false
		}
	}
	plan := old.p
	plan.MaxSeq = g.vs().max
	prev, prevKeys := g.vs().cap, g.vs().keys
	g.dropGraph()
	g.vs().keys = 0 // a whole set
	if g.setComposedAt(&plan, want) {
		// The estimate is an estimate: what the set really charged must
		// still leave a streamed run its slot, or the first page-in of
		// the call fails the device mid-picture.
		if keep == 0 || g.slots() >= minSlots {
			return g.headSetAt(want)
		}
		g.failRoom(fmt.Sprintf("a picture of %d rows: the non-causal set at %d rows leaves %d block slot(s), "+
			"below the %d a swap needs", n, want, g.slots(), minSlots))
	}
	why := g.LastErr
	// What fitted before fits again, its blocks' composed parts with it: the
	// old rows, or nothing at all, and the caller moves blocks to the CPU.
	g.vs().keys = prevKeys
	if !g.setComposedAt(&plan, prev) {
		g.fail(fmt.Sprintf("%s; and the set's %d rows could not be rebuilt: %s", why, prev, g.LastErr))
		return false
	}
	g.fail(why)
	return false
}

// rebuildAt rebuilds the non-causal set, which is in use, at rows rows from plan
// p (its MaxSeq the run's largest grid): the scratch, the k/v pairs and
// every non-causal block's batched twins. The old set is freed first, so a tight
// budget can hold the new one where it could not hold both; a build the
// budget does not hold is freed again. Callers hold g.mu and dropped the graph.
func (g *devTier) rebuildAt(p *nn.LayerPlan, rows int) bool {
	// The build's own window, closed before the budget is read: the scratch
	// is charged when it settles.
	ok := func() bool {
		defer g.scratchWin().close()
		for w := range g.bbs {
			g.dropBatch(w)
		}
		g.dropScratch(g.bs)
		g.bs = nil
		g.vs().cap = rows
		return g.buildRunScratch(p) && g.setKVAt(p)
	}()
	if ok && g.overBudget() {
		g.failRoom(fmt.Sprintf("the non-causal set at %d rows passes the budget: %d of %d used", rows, g.used, g.limit))
		ok = false
	}
	if !ok && g.bs != nil {
		g.dropScratch(g.bs)
		g.bs = nil
	}
	return ok
}

// runHeld reports that every non-causal block's composed part and its
// instance at the set's rows are held (prewarmNonCausal), forming them where they
// fit. Callers hold g.mu.
func (g *devTier) runHeld() bool {
	for li, l := range g.layers {
		if l != nil && l.nonCausal && g.heldWith(l.geo) && g.prewarmNonCausal(li) != "" {
			return false
		}
	}
	return true
}

// heldWith says a block of set k is held beside the set in use: its own, or
// a decision head's beside the trunk it reads out, which moves with it
// (headSetAt). Callers hold g.mu.
func (g *devTier) heldWith(k geoKey) bool {
	return k == g.geoCur || g.geoCur.flags&geoNCTrunk != 0 && k.flags&geoNCHead != 0
}

// setComposedAt is rebuildAt holding every non-causal block's composed part at
// the set's rows too, as their placement does (prewarmNonCausal): a set whose
// parts the budget does not hold is refused here, so a picture takes a
// chunked set rather than meeting no room at its call. Callers hold g.mu
// and dropped the graph.
func (g *devTier) setComposedAt(p *nn.LayerPlan, rows int) bool {
	if !g.rebuildAt(p, rows) {
		return false
	}
	if !g.runHeld() {
		g.dropScratch(g.bs)
		g.bs = nil
		return false
	}
	return true
}

// setKVAt reallocates every non-causal k/v pair for runRowCap rows, moving its
// charge by the difference. Callers hold g.mu.
func (g *devTier) setKVAt(p *nn.LayerPlan) bool {
	cp := g.capped(p)
	cache, vcache := g.kvCacheBytes(p, cp.MaxSeq)
	for _, kvp := range g.runKV() {
		for _, b := range []*backend.Buf{&kvp.kc, &kvp.vc} {
			if *b != nil {
				(*b).Free()
				*b = nil
			}
		}
		// The pair's bytes stay held for its new size (refundTo): given to
		// the pool, the other device of a shared one spends them before the
		// claim.
		before := g.claimed
		g.refundTo(kvp.bytes, true)
		g.KVBytes -= min(g.KVBytes, kvp.bytes)
		kvp.bytes = 0
		if _, held := g.claim(before + uint64(cache+vcache)); !held {
			g.unclaim(before)
			g.fail(fmt.Sprintf("the non-causal k/v pair at %d rows: %v", cp.MaxSeq, g.shortOf(uint64(cache+vcache))))
			return false
		}
		var err error
		if kvp.kc, err = g.alloc(cache); err == nil && vcache > 0 {
			kvp.vc, err = g.alloc(vcache)
		}
		if err != nil {
			g.unclaim(before)
			g.fail(fmt.Sprintf("the non-causal k/v pair at %d rows: %v", cp.MaxSeq, err))
			return false
		}
		kvp.bytes = uint64(cache + vcache)
		g.charge(kvp.bytes)
		g.unclaim(before)
		g.KVBytes += kvp.bytes
	}
	for _, l := range g.layers {
		if l != nil && l.geo == g.geoCur && l.kvBytes > 0 {
			l.kvBytes = uint64(cache + vcache)
		}
	}
	return true
}

// dropIdleNonCausal frees each non-causal set no block is left in: its last one
// released, or a first one the budget refused after its set was built.
// Callers hold g.mu.
func (g *devTier) dropIdleNonCausal() {
	home := g.geoCur
	for k, v := range g.vis {
		if k.flags&geoNonCausal == 0 || v.cap == 0 || g.holdsSet(k) {
			continue
		}
		g.useGeom(k)
		if g.bs != nil || len(g.bbs) > 0 {
			g.dropGraph()
			for w := range g.bbs {
				g.dropBatch(w)
			}
			g.dropScratch(g.bs)
			g.bs = nil
		}
		v.cap, v.max, v.first, v.chunk, v.warm = 0, 0, 0, nil, [2]int{}
	}
	g.useGeom(home)
}

// hasHeadSet reports a decision head's own non-causal set on this device
// (geoNCHead). Callers hold g.mu.
func (g *devTier) hasHeadSet() bool {
	for _, l := range g.layers {
		if l != nil && l.geo.flags&geoNCHead != 0 {
			return true
		}
	}
	return false
}

// headSetAt moves a decision head's own set to rows rows, as resizeRun
// moved the trunk's it reads out: one call runs both, so both hold its rows.
// A set that is no such trunk (a plain encoder's, one entered past the history) moves
// alone, and a device with no head set has nothing to move. Callers hold
// g.mu and dropped the graph.
func (g *devTier) headSetAt(rows int) bool {
	if g.geoCur.flags&geoNCTrunk == 0 || !g.hasHeadSet() {
		return true
	}
	home := g.geoCur
	defer g.useGeom(home)
	// One set per geometry the head's blocks attend at.
	var ks [4]geoKey
	sets := ks[:0]
	for _, l := range g.layers {
		if l != nil && l.geo.flags&geoNCHead != 0 && !slices.Contains(sets, l.geo) {
			sets = append(sets, l.geo)
		}
	}
	for _, k := range sets {
		g.useGeom(k)
		if g.bs == nil {
			continue
		}
		plan := g.bs.p
		plan.MaxSeq = g.vs().max
		if !g.rebuildAt(&plan, rows) {
			g.fail(fmt.Sprintf("the decision head's set at %d rows: %s", rows, g.LastErr))
			return false
		}
	}
	return true
}

// ReserveRows asks every device (nn.RowsReserver); one not holding block li
// says yes.
func (g *GPU) ReserveRows(li, n int) bool {
	g.resetCause(0, true)
	g.mu.Lock()
	ds := g.devs
	g.mu.Unlock()
	for _, d := range ds {
		if !d.ReserveRows(li, n) {
			return false
		}
	}
	return true
}

// ReserveRows forwards under the session's call locks: a resize rebuilds the
// set another session's call would run in.
func (s *gpuSession) ReserveRows(li, n int) bool {
	defer s.leave(s.enter())
	return s.g.ReserveRows(li, n)
}

// RowsChunk is the rows every device's row-chunked non-causal set takes a call,
// 0 when every set takes a picture whole (nn.RowChunker). Devices that
// disagree report the narrowest: a phase call is cut to it on all of them.
func (g *GPU) RowsChunk() int {
	g.mu.Lock()
	ds := g.devs
	g.mu.Unlock()
	c := 0
	for _, d := range ds {
		if k := d.RowsChunk(); k > 0 && (c == 0 || k < c) {
			c = k
		}
	}
	return c
}

// LayersPhase is Layers over one phase of a row-chunked non-causal block
// (nn.RowChunker): rows [pos, pos+n) of a picture of keys rows. Phase 1
// writes the rows' k and v at their positions and leaves x as it was;
// phase 2 runs their queries over all keys rows' k and v and the rest of
// the blocks, writing their x. Every chunk's phase 1 runs before any
// chunk's phase 2, block by block.
func (g *GPU) LayersPhase(lo, hi, pos, n, keys, phase int, x []float32, cs nn.RopeTables) bool {
	return g.layersPhase(0, lo, hi, pos, n, keys, phase, x, cs)
}

func (g *GPU) layersPhase(sid uint64, lo, hi, pos, n, keys, phase int, x []float32, cs nn.RopeTables) bool {
	g.resetCause(sid, true)
	if phase != 1 && phase != 2 || keys < pos+n {
		return false
	}
	g.mu.Lock()
	ds := g.devs
	g.mu.Unlock()
	set := func(ph, k int) {
		for _, d := range ds {
			d.ncPhaseOf(sid, ph, k)
		}
	}
	set(phase, keys)
	defer set(0, 0)
	return g.layersFor(sid, lo, hi, pos, n, x, cs, nil)
}

// ncPhaseOf sets session sid's phase and key count on d, for a caller not
// holding d.mu.
func (d *devTier) ncPhaseOf(sid uint64, ph, k int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	ss := d.sessOf(sid)
	ss.ncPhase, ss.ncKeys = ph, k
	if ph != 0 {
		d.ChunkedPhases++
	}
}

// RowsChunk and LayersPhase forward under the session's locks.
func (s *gpuSession) RowsChunk() int {
	defer s.leave(s.enter())
	return s.g.RowsChunk()
}

func (s *gpuSession) LayersPhase(lo, hi, pos, n, keys, phase int, x []float32, cs nn.RopeTables) bool {
	ds := s.step()
	defer s.leave(ds)
	s.inputsTo(ds)
	s.g.mu.Lock()
	s.rows.err = ""
	s.g.mu.Unlock()
	return s.g.layersPhase(s.sid, lo, hi, pos, n, keys, phase, x, cs)
}
