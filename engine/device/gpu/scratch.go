package gpu

import (
	"errors"
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/composer"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/nn"
)

// The device's own buffers -- the block scratches, the batched prompt's and
// the ragged step's among them, and the staging -- are charged to the budget
// the blocks use, and the widths the device will run are reserved when its
// first block is placed. A prompt then finds its scratch already there,
// rather than asking a card the blocks have filled for hundreds of
// megabytes and going a row at a time when it is refused.
//
// The charge is MEASURED: a window around everything that builds or frees a
// scratch reads the device's allocation count (backend.AllocCounter), this
// tier's own where the device keeps one (backend.CountedAlloc), before and
// after, and the difference -- less whatever charge and refund moved
// inside the window, which is a weight or a page already priced -- is the
// scratch's. Pricing each buffer by hand is the walk that fell behind every
// field added since (see freeScratch).

// allocated is the bytes this tier's buffers hold, by its own count where
// the device keeps one, else the device's, or 0 on a device that does not
// count them, where scratch is then not charged.
func (g *devTier) allocated() int64 {
	switch {
	case g.ownCnt != nil:
		return int64(g.ownCnt.Allocated())
	case g.cnt != nil:
		return int64(g.cnt.Allocated())
	}
	return 0
}

// ownCount is the device's count of what one tier allocates on it, where
// the device keeps one (backend.CountedAlloc) beside its own count.
func ownCount(d backend.Device, cnt backend.AllocCounter) (backend.CountedAlloc, *backend.Count) {
	owned, ok := d.(backend.CountedAlloc)
	if !ok || cnt == nil {
		return nil, nil
	}
	return owned, &backend.Count{}
}

// newCount is a count of its own for a tier spending the device whose count
// is c, nil where it keeps none.
func newCount(c *backend.Count) *backend.Count {
	if c == nil {
		return nil
	}
	return &backend.Count{}
}

// footprint is what one n-byte buffer costs the card: n rounded up to the
// driver's granularity (backend.AllocCounter.FootprintOf), n where the device
// does not say.
// slack is what buffers not yet made can spend beyond their footprints
// (backend.AllocCounter.Slack), 0 where the device does not say.
func (g *devTier) slack() uint64 {
	if g.cnt != nil {
		return g.cnt.Slack()
	}
	return 0
}

func (g *devTier) footprint(n int) uint64 {
	if g.cnt != nil {
		return g.cnt.FootprintOf(n)
	}
	return uint64(n)
}

// planesFootprint is what a packed q tensor of rows x k costs the budget in
// its three buffers, rounding included.
func (g *devTier) planesFootprint(q layout.Quant, rows, k int) (uint64, error) {
	qs, d, sc, err := layout.PackedWords(q, rows, k)
	if err != nil {
		return 0, err
	}
	return g.planeFootprint(qs) + g.planeFootprint(d) + g.planeFootprint(sc), nil
}

// planeFootprint is one plane of words. An empty plane (Q4_0's and Q8_0's
// scales, say) is still a buffer: the upload hands the kernel a word for it
// (resident, allocBytes) and charges nothing, so what the budget spends on it
// is that word's rounding -- a page less four bytes on a card that rounds to
// 64 KiB, nothing on one that does not.
func (g *devTier) planeFootprint(words int) uint64 {
	if words == 0 {
		return g.footprint(4) - 4
	}
	return g.footprint(words * 4)
}

// settleRounding charges (or refunds) what the driver's page rounding costs
// beyond the bytes asked for (backend.AllocCounter's Footprint less
// Allocated): every buffer's charge, explicit or measured, is its size, and
// the card spends more. It runs after every charge, refund and scratch
// window, so it follows the allocations those account for. Callers hold g.mu.
func (g *devTier) settleRounding() {
	if g.cnt == nil {
		return
	}
	// A piece's free slots are idle room the next small buffer takes, not
	// rounding: a block paged out gives its slots back to the card's room.
	// The tier's own count holds its buffers at their slots.
	d := g.footIdle() - g.allocated() - int64(g.rounding)
	switch {
	case d > 0:
		g.rounding += uint64(d)
		g.used += uint64(d)
		g.poolTake(uint64(d))
	case d < 0:
		n := min(uint64(-d), g.rounding, g.used)
		g.rounding -= n
		g.used -= n
		g.pool.give(n - g.keepFreed(n))
		g.roomGen.Add(1)
	}
}

// scratchWin opens a window, closed by the mark it returns: what the device
// allocated or freed in between, less the explicit charges, is charged to (or
// refunded from) the scratch. Windows nest; only the outermost measures.
// On a shared pool what the window allocates is held before it is made
// (alloc, winTake) and the close spends the hold. Callers hold g.mu.
func (g *devTier) scratchWin() scratchMark {
	g.winDepth++
	if g.winDepth > 1 {
		return scratchMark{g: g, inner: true}
	}
	g.winFoot, g.winX, g.winRound = g.footIdle(), g.explicit, g.rounding
	return scratchMark{g: g, a: g.allocated(), x: g.explicit}
}

// scratchMark is an open window: a value, so a deferred close allocates
// nothing on the paths a step runs every time (prepBatch, prepRagged).
type scratchMark struct {
	g     *devTier
	a, x  int64
	inner bool
}

// close ends the window, settling the outermost one.
func (m scratchMark) close() {
	g := m.g
	g.winDepth--
	if m.inner {
		return
	}
	g.settleScratch(g.allocated() - m.a - (g.explicit - m.x))
	g.settleRounding()
	g.winGive(g.winHeld)
	g.winUp, g.winSlack, g.winOp, g.winOpAt = 0, false, 0, 0
}

// settleScratch moves d bytes into (or out of) the scratch's share of both
// accounts. It does not touch explicit: it is not an explicit charge.
func (g *devTier) settleScratch(d int64) {
	switch {
	case d > 0:
		g.scratch += uint64(d)
		g.used += uint64(d)
		w := min(uint64(d), g.winHeld)
		g.winSpend(w)
		if !g.pool.take(uint64(d)-w) && uint64(d) > w {
			g.ScratchOver++
		}
	case d < 0:
		n := min(uint64(-d), g.scratch, g.used)
		g.scratch -= n
		g.used -= n
		g.pool.give(n)
		g.roomGen.Add(1)
	}
}

// dropScratch frees bs and refunds what it held. Callers hold g.mu.
func (g *devTier) dropScratch(bs *blockScratch) {
	defer g.scratchWin().close()
	if bs != nil {
		for f := range bs.prompt {
			g.dropPromptInst(bs, f)
		}
		g.freeArena(bs)
	}
	freeScratch(bs)
}

// freeArena frees bs's arena and gives its bytes back. Callers hold g.mu,
// with no prompt instance of bs laid on it.
func (g *devTier) freeArena(bs *blockScratch) {
	n := bs.arena.free()
	bs.arena = nil
	g.refund(n)
	g.instBytes -= n
	g.arenaBytes -= n
}

// dropBatch frees the batched scratch of one width.
func (g *devTier) dropBatch(w int) {
	if bs := g.bbs[w]; bs != nil {
		g.dropScratch(bs)
		delete(g.bbs, w)
	}
	if g.promptW == w {
		g.promptW = 0
		g.placeGen.Add(1)
	}
	if g.stepW == w {
		g.stepW = 0
	}
	g.forgetExact(w)
}

// maxExactWidths bounds the exact prompt widths a lane keeps beside its
// reservation. Each is a scratch the budget charged when it was built; the
// bound only stops a stream of prompts of every length from holding a
// scratch per grain width.
const maxExactWidths = 4

// forgetExact removes w from the exact widths kept.
func (g *devTier) forgetExact(w int) {
	for i, x := range g.exactWs {
		if x == w {
			g.exactWs = append(g.exactWs[:i], g.exactWs[i+1:]...)
			return
		}
	}
}

// keepExact builds the exact prompt width w if it is not built and marks it
// the most recently used, giving back the least recently used exact widths
// when the lane holds maxExactWidths or when the budget refuses w beside
// them. It returns the width the chunk runs in (w, or a kept wider width for
// a w given back before), 0 for none. Prompts whose lengths straddle a grain (a stream of 31- to 34-token
// requests runs at 32 and 64 rows) then build each width once, not once per
// crossing. Callers hold g.mu, outside any submission.
func (g *devTier) keepExact(w int) int {
	reserved := w == g.promptW || w == g.stepW
	if g.bbs[w] == nil {
		drop := func() {
			// After every submission that may read it.
			g.quiesce()
			if g.exactDropped == nil {
				g.exactDropped = map[int]bool{}
			}
			g.exactDropped[g.exactWs[0]] = true
			g.dropBatch(g.exactWs[0])
		}
		// A width given back before runs in the narrowest kept wider one:
		// prompts of more lengths than the lane keeps otherwise cycled every
		// scratch, building and dropping one a prompt, and a warm prompt
		// allocated.
		if g.exactDropped[w] {
			c := 0
			for _, x := range g.exactWs {
				if x > w && (c == 0 || x < c) {
					c = x
				}
			}
			if c != 0 {
				g.forgetExact(c)
				g.exactWs = append(g.exactWs, c)
				return c
			}
		}
		for len(g.exactWs) >= maxExactWidths {
			drop()
		}
		for !g.prepBatch(w) {
			if len(g.exactWs) == 0 {
				return 0
			}
			drop()
		}
	}
	if !reserved {
		g.forgetExact(w)
		g.exactWs = append(g.exactWs, w)
	}
	return w
}

// dropAllScratch frees every scratch and the staging: what a device holding
// no block and no head keeps of its own. Callers hold g.mu and drop the graph.
func (g *devTier) dropAllScratch() {
	defer g.scratchWin().close()
	g.dropLanes()
	g.dropLaneScratch()
	g.dropStaging()
}

// dropServing frees what served blocks and a head beside the code a device
// keeps: the sessions' lanes and the staging. lane0's scratches stay, the
// code's parts formed on them. Callers hold g.mu and drop the graph.
func (g *devTier) dropServing() {
	defer g.scratchWin().close()
	g.dropLanes()
	g.dropStaging()
	sets := []*blockScratch{g.bs}
	for _, bb := range g.bbs {
		sets = append(sets, bb)
	}
	for _, s := range g.geoSets {
		sets = append(sets, s.bs)
		for _, bb := range s.bbs {
			sets = append(sets, bb)
		}
	}
	for _, bs := range sets {
		dropHeadInputs(bs)
	}
}

// dropHeadInputs frees bs's input rows' buffers, which move with the head
// (moveHead) and are made again where it is placed.
func dropHeadInputs(bs *blockScratch) {
	if bs == nil {
		return
	}
	for _, b := range []*backend.Buf{&bs.embTok, &bs.embPos, &bs.embCast, &bs.embPLE} {
		if *b != nil {
			(*b).Free()
			*b = nil
		}
	}
	bs.castViews = nil
}

// dropHeadParts forgets the head's parts, which no block's code reads: its
// projection's, its sampling's, its input rows', a prediction entry's and a
// readout's. Callers hold g.mu and drop the graph.
func (g *devTier) dropHeadParts() {
	g.eachLane(func(l *lane) {
		for sk, sv := range l.served {
			if headPart(sk.kind) {
				delete(l.served, sk)
				delete(l.formErr, sk)
				g.dropPart(sv)
			}
		}
	})
}

// headPart says a part of kind k is the head's (dropHeadParts).
func headPart(k nn.Part) bool {
	switch k {
	case nn.PartHead, nn.PartSample, nn.PartEmbed, nn.PartEmbedRows, nn.PartMTP, nn.PartPool:
		return true
	}
	return false
}

// dropStaging frees the staging buffers; the next call that needs them grows
// them again. Callers hold g.mu inside a scratch window.
func (g *devTier) dropStaging() {
	for _, b := range []*backend.Buf{&g.aBuf, &g.axBuf, &g.outBuf, &g.xfBuf, &g.mvPart} {
		if *b != nil {
			(*b).Free()
			*b = nil
		}
	}
	g.aCap, g.axCap, g.outCap, g.xfCap, g.mvPartCap = 0, 0, 0, 0, 0
	g.shapeChanged()
}

// dropLaneScratch frees this view's lane: every set's scratches and the
// lane's staging. Callers hold g.mu inside a scratch window, outside any
// Session.
func (g *devTier) dropLaneScratch() {
	g.dropOtherGeom()
	for w := range g.bbs {
		g.dropBatch(w)
	}
	g.dropScratch(g.bs)
	g.bs = nil
	for _, b := range []*backend.Buf{&g.partBuf, &g.f16Buf} {
		if *b != nil {
			(*b).Free()
			*b = nil
		}
	}
	g.partCap, g.f16Cap = 0, 0
}

// overBudget reports whether what is charged has passed the budget, the
// seats reserved for sessions included (room's test with nothing more).
func (g *devTier) overBudget() bool { return !g.room(0) }

// stepRows is the ragged step width reserved for, 0 for none.
func (g *devTier) stepRows() int {
	if g.StepRows <= 0 {
		return 0
	}
	return roundUp(min(g.StepRows, batchWidth), batchGrain)
}

func roundUp(n, to int) int { return (n + to - 1) / to * to }

// reserveScratch builds, at placement, the batched scratch a prompt chunk and
// a ragged step will run in, so the blocks placed after it are budgeted
// around it. The prompt width is halved until it fits: a narrower chunk is
// a prompt that takes more submissions, where no scratch at all is one that
// goes a row at a time. A step of more rows than the width reserved is
// refused, so the engine keeps its steps under the width (RowsWidth).
//
// need is what the block being placed will charge: the reservation leaves room
// for it, so the first block is never the one the scratch pushes off the card
// -- on a paging device, the one slot every block swaps through.
//
// Callers hold g.mu and have built g.bs.
func (g *devTier) reserveScratch(p *nn.LayerPlan, need uint64) {
	if g.NoScratchReserve || g.bs == nil || p.NonCausal {
		return
	}
	g.reserving = true
	defer func() { g.reserving = false }()
	want := batchWidth
	if g.PromptRows > 0 {
		want = roundUp(min(g.PromptRows, batchWidth), batchGrain)
	}
	// Where the composer serves a ragged step's rows, they run in the
	// reserved width at the step's own count (rowsComposed): the server's
	// step width is a floor on it, not a scratch and a form of its own.
	// Its per-row logits are the reserved width's too, reserved with it, as
	// the tier's own step width reserves them: asked for at the first step
	// they come from a card the blocks filled.
	rowsHead := g.reservesRowsHead()
	if !g.ComposedWidths {
		if rowsHead {
			want = max(want, roundUp(min(g.StepRows, batchWidth), 8))
		}
	} else if sw := g.stepRows(); sw > 0 && g.stepW != sw {
		if g.prepBatch(sw) && g.reserveRowsHead(g.bbs[sw], p) && g.room(need) && g.keepsSlot(0) {
			g.stepW = sw
		} else {
			g.fail(fmt.Sprintf("a %d-row ragged step's scratch does not fit the budget beside the decode scratch (%d of %d bytes charged)",
				sw, g.used, g.limit))
			g.dropBatch(sw)
		}
	}
	// A card that pages its blocks keeps the width placement narrowed it to:
	// a wider one is bought with the slot they swap through.
	if g.promptW >= want || g.promptW > 0 && g.streaming() {
		return
	}
	held := g.promptW
	for w := want; w >= batchGrain; w = w / 2 / batchGrain * batchGrain {
		if g.prepBatch(w) && (!rowsHead || g.reserveRowsHead(g.bbs[w], p)) && g.room(need) {
			g.promptW = w
			g.placeGen.Add(1)
			return
		}
		if w != g.stepW {
			g.dropBatch(w)
		}
	}
	// No width holds the new block beside it: the placed blocks keep the
	// width they held, where leaving none ran their prompts a row a call.
	if held > 0 && g.prepBatch(held) && (!rowsHead || g.reserveRowsHead(g.bbs[held], p)) {
		g.promptW = held
		g.placeGen.Add(1)
	}
}

// reserveRowsHead allocates a ragged step's per-row logits and tokens at
// placement, sized from the plan's vocabulary because the head arrives after
// the blocks (prepRowsHead reuses them once it does). A plan that does not say
// its vocabulary reserves nothing here and builds them at the first step.
func (g *devTier) reserveRowsHead(bs *blockScratch, p *nn.LayerPlan) bool {
	if bs == nil {
		return false
	}
	if p.Vocab <= 0 || bs.ragLogits != nil {
		return true
	}
	defer g.scratchWin().close()
	if need := g.ragOutBytes(bs, p.Vocab, p.NEmbd); !g.room(need) {
		g.fail(fmt.Sprintf("rows: the logits of %d rows need %d bytes, %d of %d used", g.headRows(bs, p.Vocab), need, g.used, g.limit))
		return false
	} else if err := g.winAhead(need); err != nil {
		g.fail(fmt.Sprintf("rows: the logits of %d rows: %v", g.headRows(bs, p.Vocab), err))
		return false
	}
	if err := g.allocRagOut(bs, p.Vocab, p.NEmbd); err != nil {
		freeRagOut(bs)
		g.fail("rows: " + err.Error())
		return false
	}
	return true
}

// headRows is the rows of vocab logits a ragged step's per-row head holds on
// scratch bs: its every row, or as many as HeadRowBytes allows.
func (g *devTier) headRows(bs *blockScratch, vocab int) int {
	n := g.headRowLimit() / (4 * max(vocab, 1))
	if n < bs.rows && n > walkAlign {
		// A multiple of walkAlign rows: a rows walk's chunks start at one
		// (walkCutAt).
		n = n / walkAlign * walkAlign
	}
	return max(1, min(bs.rows, n))
}

// headRowLimit is the bytes a ragged step's per-row logits may hold:
// HeadRowBytes, 64 MiB where it is 0, or less where PrepHead narrowed it.
func (g *devTier) headRowLimit() int {
	limit := g.HeadRowBytes
	if limit <= 0 {
		limit = 64 << 20
	}
	if g.headRowCap > 0 {
		limit = min(limit, g.headRowCap)
	}
	return limit
}

// narrowHeadRows halves the per-row logits a ragged step's head holds, to
// one row of vocab logits at the least, reporting false where it holds one
// already. Callers hold g.mu.
func (g *devTier) narrowHeadRows(vocab int) bool {
	row := 4 * max(vocab, 1)
	limit := g.headRowLimit()
	if limit/row <= 1 {
		return false
	}
	g.headRowCap = max(row, limit/row/2*row)
	return true
}

// allocRagOut allocates bs's per-row logits and tokens for a head of vocab
// rows at headRows' count, and where that is short of the scratch's rows the
// staging a chunk's rows are taken into and the take's request.
func (g *devTier) allocRagOut(bs *blockScratch, vocab, nembd int) error {
	n := g.headRows(bs, vocab)
	var err error
	if bs.ragLogits, err = g.alloc(n * vocab * 4); err != nil {
		return err
	}
	bs.ragVocab, bs.ragRows = vocab, n
	if bs.ragTok, err = g.alloc(n * 4); err != nil {
		return err
	}
	if n < bs.rows {
		bs.headInPlanes = nil
		if bs.headIn, err = g.alloc(n * nembd * bs.p.Streams() * 4); err != nil {
			return err
		}
		if bs.headReq == nil {
			bs.headReq, err = g.alloc(4 * (composer.RequestRows + n))
		}
	}
	return err
}

// ragOutBytes is what allocRagOut allocates for bs at a head of vocab rows.
func (g *devTier) ragOutBytes(bs *blockScratch, vocab, nembd int) uint64 {
	n := g.headRows(bs, vocab)
	b := g.footprint(n*vocab*4) + g.footprint(n*4)
	if n < bs.rows {
		b += g.footprint(n*nembd*bs.p.Streams()*4) + g.footprint(4*(composer.RequestRows+n))
	}
	return b
}

// freeRagOut frees a ragged step's per-row logits and tokens.
func freeRagOut(bs *blockScratch) {
	bs.headInPlanes = nil
	for _, b := range []*backend.Buf{&bs.ragLogits, &bs.ragTok, &bs.headIn, &bs.headReq, &bs.rowWindow, &bs.rowPenalty, &bs.rowWalk, &bs.rowNone, &bs.rowCalls} {
		if *b != nil {
			(*b).Free()
			*b = nil
		}
	}
	for i := range bs.walkCuts {
		bs.walkCuts[i].free()
	}
	bs.walkCuts, bs.walkW, bs.wholeCuts = nil, [2]int{}, 0
	bs.ragVocab, bs.ragRows = 0, 0
	bs.rowWinLog, bs.rowWinSeq = nil, nil
}

// batchFor is the batched scratch a chunk or step of width w runs in: its own
// width's when it is built; else the power of two at or above it, built when
// it fits the budget (prepBatch refuses one that does not); else the narrowest
// built scratch wider than w, which pads. It returns the width to use, 0 for
// none. Callers hold g.mu.
//
// Widths go in powers of two so a step loop whose row count moves every step
// builds a handful of scratches, not one per multiple of eight: on a V100 the
// widths of 64 rows' steps grew the scratch by 2.6 GiB and then, with the KV
// pool grown into the rest, every width after was refused and a 64-row decode
// step ran padded to the 512-row scratch, eight times its rows.
func (g *devTier) batchFor(w int) int {
	if w > 64 && (g.roomFaulted("narrow") || g.roomFaulted("narrow-lie")) {
		g.fail(fmt.Sprintf("a %d-row batched scratch does not fit the budget (roomFault)", w))
		return 0
	}
	if g.bbs[w] != nil && g.prepBatch(w) {
		return w
	}
	b := w
	for b&(b-1) != 0 {
		b += b & -b
	}
	if b <= batchWidth && g.prepBatch(b) {
		return b
	}
	best := 0
	for bw := range g.bbs {
		if bw > w && (best == 0 || bw < best) {
			best = bw
		}
	}
	if best > 0 && g.prepBatch(best) {
		return best
	}
	for _, r := range []int{g.promptW, g.stepW} {
		if r > w && g.prepBatch(r) {
			return r
		}
	}
	return 0
}

// promptComposed reports whether a prompt call over blocks [lo, hi) runs in
// the reserved width, its rows the call's (composer.CallRows): the composer
// serves every block's prompt there (promptServed), so no width is built,
// formed or compiled for the call's length, and a call longer than the
// reserved width runs in chunks of it. A block that is not served is named
// in LastErr. A call over no blocks (the head alone, after the blocks ran
// in calls of their own) forms no block: it runs in the reserved width
// where the device holds one. Callers hold g.mu, outside any submission.
func (g *devTier) promptComposed(lo, hi int) bool {
	if lo >= hi {
		return g.reservedFor(nn.ComposedPrompt) != nil
	}
	return g.rangeComposed(lo, hi, nn.ComposedPrompt)
}

// rowsComposed is promptComposed for a ragged step over blocks [lo, hi): its
// blocks are asked as decode's (nn.ComposedBlock), a prompt's ragged rows as the
// prompt's.
func (g *devTier) rowsComposed(lo, hi int) bool {
	if g.prompt {
		return g.rangeComposed(lo, hi, nn.ComposedPrompt)
	}
	return g.rangeComposed(lo, hi, nn.ComposedBlock)
}

// reservedFor is the reserved width's scratch where calls asked of the
// composer as part run there, nil where they do not.
func (g *devTier) reservedFor(part nn.Parts) *blockScratch {
	bb := g.bbs[g.promptW]
	if g.promptW < 2 || bb == nil || g.ComposedWidths {
		return nil
	}
	return bb
}

// reservesHead is headReserved for a caller not holding g.mu.
func (g *devTier) reservesHead() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.headReserved()
}

// headReserved reports whether the composer serves a head over rows in the
// reserved width, formed there at placement (prewarmComposedHead).
func (g *devTier) headReserved() bool {
	return g.reservedFor(nn.ComposedHead) != nil && g.bs != nil && g.bs.head != nil &&
		g.bs.headsServe(g.bs.hVecs) == nil
}

// rangeComposed reports whether the composer serves, as part, every block of
// [lo, hi) in the reserved width (composedBlock).
func (g *devTier) rangeComposed(lo, hi int, part nn.Parts) bool {
	bb := g.reservedFor(part)
	if bb == nil || lo >= hi {
		return false
	}
	gen, room := g.placeGen.Load(), g.roomGen.Load()
	for li := lo; li < hi; li++ {
		if !g.composedHeld(li, bb, part, gen, room) {
			return false
		}
	}
	return true
}

// composedHeld is composedBlock's answer for block li, held on the block
// (layer.composed) until placeGen moves, and a no also until the device may
// have gained room (roomGen), where an instance that did not fit may now: a
// step asks it every call, for every block, and only a placement changes it.
func (g *devTier) composedHeld(li int, bb *blockScratch, part nn.Parts, gen, room uint64) bool {
	l := g.layers[li]
	if l != nil {
		for _, c := range l.composed {
			if c.set && c.gen == gen && c.part == part && c.as == g.formAs && c.n == bb.rows && (c.why == "" || c.room == room) {
				if c.why != "" {
					g.fail(c.why)
				}
				return c.why == ""
			}
		}
	}
	g.RangeWalks++
	ok := g.composedBlock(li, bb)
	if l == nil {
		return ok
	}
	at := composedAt{set: true, gen: gen, room: room, n: bb.rows, part: part, as: g.formAs}
	if !ok {
		if at.why = g.LastErr; at.why == "" {
			at.why = fmt.Sprintf("block %d is not composed in the reserved width", li)
		}
	}
	l.composed[l.composedNext%len(l.composed)] = at
	l.composedNext++
	return ok
}

// composedBlock reports whether block li's prompt is the composer's at bb's
// rows, naming in LastErr why where it is not.
func (g *devTier) composedBlock(li int, bb *blockScratch) bool {
	l := g.layers[li]
	switch {
	case l == nil || !l.ok:
		g.fail(fmt.Sprintf("block %d is not on the device: a prompt over it runs no reserved width", li))
		return false
	case !g.promptServed(l, li, bb):
		// A step over rows asks this every call (rowsComposed), for every
		// block and width it covers: each reason is formatted once.
		k := [2]int{li, bb.rows}
		why, ok := g.notComposedWhy[k]
		if !ok {
			why = fmt.Sprintf("block %d's prompt is not the composer's at %d rows (%v; %s): its prompts run at their own widths",
				li, bb.rows, g.blockServes(l, li, &bb.p, bb, true), g.LastErr)
			if g.notComposedWhy == nil {
				g.notComposedWhy = map[[2]int]string{}
			}
			g.notComposedWhy[k] = why
		}
		g.fail(why)
		return false
	}
	return true
}

// fitReserved sizes the reserved width from the budget with the composer's
// buffers in it: where the composed instance at the width does not fit
// (instNoRoom), the width is halved, the scratch built again at it and every
// placed block formed there, until one fits. The width a card holds is its
// capacity (Stats.ReservedRows); a call of more rows runs in chunks of it
// and no width is formed for a call's rows. At placement, callers hold g.mu.
func (g *devTier) fitReserved() {
	for {
		bb := g.bbs[g.promptW]
		if bb == nil || !bb.instNoRoom || !g.narrowReserved("the composer's buffers") {
			break
		}
	}
	g.ReservedRows = g.promptW
}

// reservesRowsHead says the reserved width holds a ragged step's per-row
// logits: the step width the caller reserves (Config.StepRows) runs there.
// Callers hold g.mu.
func (g *devTier) reservesRowsHead() bool { return !g.ComposedWidths && g.StepRows > 0 }

// narrowReserved halves the reserved width, builds the scratch again at it
// and forms every placed block there, and reports whether it did; beside
// names what the freed bytes are for. Callers hold g.mu.
//
// A step width the caller reserves (Config.StepRows) narrows with it: the
// alternative is a block declined, and a step of the rows the width holds
// (RowsWidth, which the engine keeps its steps under) runs in it, where a
// block on the CPU costs every token.
func (g *devTier) narrowReserved(beside string) bool {
	floor := batchGrain
	if g.KeepsStepWidth {
		floor = max(batchGrain, g.StepRows)
	}
	return g.narrowReservedTo(beside, floor)
}

// narrowHeadReserved is narrowReserved for an output projection whose caller
// listed no CPU (nn.Head.NoCPU), which narrows the width no further than the
// step width the caller reserves: past it, every prompt chunk pages the
// streamed blocks through the card again, and the projection held whole
// leaves the history no room to grow beside the slots a swap needs
// (TestTwoSessionsStepOnAHalfCard). A projection the card declines runs on
// the host. Callers hold g.mu.
func (g *devTier) narrowHeadReserved(beside string) bool {
	return g.narrowReservedTo(beside, max(batchGrain, g.StepRows))
}

// headNarrower is how h's composed buffers give the reserved width way: as a
// block's do (narrowReserved), or down to the step width where its caller
// listed no CPU (narrowHeadReserved).
func (g *devTier) headNarrower(h *nn.Head) func(beside string) bool {
	if h.NoCPU {
		return g.narrowHeadReserved
	}
	return g.narrowReserved
}

// narrowReservedTo is narrowReserved halving no further than floor rows.
func (g *devTier) narrowReservedTo(beside string, floor int) bool {
	w := g.promptW / 2 / batchGrain * batchGrain
	if w < floor {
		g.fail(fmt.Sprintf("the reserved width of %d rows is the narrowest, and %s do not fit beside it", g.promptW, beside))
		return false
	}
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	// Halved on past a width that does not build: the per-row logits are
	// capped (headRows), so a width's half may need as many bytes as it did.
	held, step := g.promptW, g.stepW == g.promptW
	g.dropBatch(held)
	for ; w >= floor; w = w / 2 / batchGrain * batchGrain {
		if g.prepBatch(w) && (!g.reservesRowsHead() || g.reserveRowsHead(g.bbs[w], &g.bs.p)) {
			break
		}
		g.dropBatch(w)
	}
	if w < floor {
		// The width held is built again in the room it gave: no narrower
		// one building leaves the card the width it had, not none.
		if g.prepBatch(held) {
			g.promptW = held
			if step {
				g.stepW = held
			}
			g.placeGen.Add(1)
			g.promptForms(g.bbs[held])
		}
		g.fail(fmt.Sprintf("no reserved width below %d rows builds beside the blocks placed", held))
		return false
	}
	g.promptW = w
	g.ReservedRows = w
	g.placeGen.Add(1)
	g.narrowSets(w)
	g.promptForms(g.bbs[w])
	// A head placed before the width narrowed formed its row takes at the
	// wider width (takeRows), which no chunk asks for now.
	g.prewarmHeadKernels()
	return true
}

// narrowSets narrows every other causal scratch set that reserved more than
// w rows to w: a prompt runs in chunks of the set in use's reserved width
// (ReservedRows), so the rows a wider set holds past it are room no chunk
// reaches. promptForms then forms each set's blocks at w in their own set.
// A set whose scratch does not build at w keeps none, its prompts formed at
// their own widths. Callers hold g.mu.
func (g *devTier) narrowSets(w int) {
	if !g.geoUsed {
		return
	}
	defer g.useGeom(g.geoCur)
	for _, k := range g.geoKeys() {
		g.useGeom(k)
		if g.bs == nil || g.bs.p.NonCausal || g.promptW <= w {
			continue
		}
		if g.promptW != g.stepW {
			g.dropBatch(g.promptW)
		}
		g.promptW = 0
		if g.prepBatch(w) {
			g.promptW = w
		}
	}
}

// rowsHeld is rowsReserved asked as a question of sizes: a block it finds
// uncomposed is a prompt that runs at its own widths, not a refusal, so it
// leaves LastErr as it was. Callers hold g.mu.
func (g *devTier) rowsHeld() bool {
	// A caller that states no ragged step (Config.StepRows 0) has none to
	// compose for: the per-row head and the sample over its rows are not
	// formed at placement, and a step that arrives is declined.
	if g.StepRows <= 0 {
		return false
	}
	m := g.markErr()
	ok := g.rowsReserved() || g.rowsReservedAtStep()
	g.restoreErr(m)
	return ok
}

// rowsReservedAtStep reports whether every causal block placed on the
// device has its ragged rows in the reserved width once a step stages what
// is its own to stage (errStepCond): the paged history, which no placement
// builds. Its per-row logits are the reserved width's then, and asked for
// at placement: at the step a card its blocks filled has no room for them.
// Callers hold g.mu.
func (g *devTier) rowsReservedAtStep() bool {
	if g.reservedFor(nn.ComposedBlock) == nil {
		return false
	}
	n := 0
	for li, l := range g.layers {
		if l == nil || !l.ok || l.nonCausal {
			continue
		}
		if !g.servedAtStep(l, li) {
			return false
		}
		n++
	}
	return n > 0
}

// servedAtStep is rowsReservedAtStep's question of one block, in its own
// set's reserved width.
func (g *devTier) servedAtStep(l *layer, li int) bool {
	defer g.useGeom(g.enterGeomOf(li))
	bb := g.reservedFor(nn.ComposedBlock)
	if bb == nil {
		return false
	}
	err := g.blockServes(l, li, &bb.p, bb, true)
	return err == nil && g.composedBlock(li, bb) || errors.Is(err, errStepCond)
}

// rowsReserved reports whether every block placed on the device that a
// ragged step can run has its ragged rows in the reserved width
// (rowsComposed): a step of any count of rows up to it builds, forms and
// compiles nothing. A non-causal block takes no ragged rows (layersRows
// refuses it): a tower's blocks run their pictures in their own geometry.
// Callers hold g.mu.
func (g *devTier) rowsReserved() bool {
	n, ok := g.reservedBlocks()
	return ok && n > 0
}

// reservedBlocks counts the causal blocks placed on the device and reports
// whether each has its ragged rows in the reserved width: none placed is
// every one composed. A block of another geometry is asked in its own set's
// reserved width, where a ragged step runs it (rowsComposed over a range of
// one set) and where its set formed it: the set in use may have narrowed
// alone (narrowReserved). Callers hold g.mu.
func (g *devTier) reservedBlocks() (int, bool) {
	gen := g.placeGen.Load()
	if c := g.reservedAt; c.set && c.gen == gen {
		return c.n, true
	}
	if g.reservedFor(nn.ComposedBlock) == nil {
		return 0, false
	}
	n := 0
	for li, l := range g.layers {
		if l == nil || !l.ok || l.nonCausal {
			continue
		}
		ok := true
		g.viewTypes(li, func() { ok = ok && g.composedInSet(li) })
		if !ok {
			return n, false
		}
		n++
	}
	g.reservedAt = composedAt{set: true, gen: gen, n: n}
	return n, true
}

// composedAt is an answer of the reserved width's checks at placement
// generation gen: composedHeld's for a block asked as part at n rows, or
// reservedBlocks' n blocks.
type composedAt struct {
	set       bool
	gen, room uint64
	n         int
	part      nn.Parts
	// as is the history type the answer was asked at (devTier.formAs).
	as int
	// why is composedHeld's reason for a no, "" for a yes; room the roomGen
	// a no was found at.
	why string
}

// composedInSet is composedBlock asked in block li's own set, at that set's
// reserved width. Callers hold g.mu.
func (g *devTier) composedInSet(li int) bool {
	defer g.useGeom(g.enterGeomOf(li))
	bb := g.reservedFor(nn.ComposedBlock)
	if bb == nil {
		g.fail(fmt.Sprintf("block %d's set reserves no width: its prompts run at their own widths", li))
		return false
	}
	return g.composedBlock(li, bb)
}

// prewarmPromptWidths builds, at the end of a placement, the kernels of every
// grain width below the reserved prompt width (layersFor's exact prompt
// scratch), so a prompt of any length compiles nothing: at most
// promptW/batchGrain widths, each built and dropped again, its kernels kept in
// the shape-keyed caches. A device with no reserved width, or the exact width
// switched off, has nothing to warm.
func (g *GPU) prewarmPromptWidths() {
	for _, d := range g.devs {
		d.prewarmWidths()
	}
}

// prewarmWidths is prewarmPromptWidths for a caller not holding g.mu.
func (g *devTier) prewarmWidths() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.prewarmPromptWidths()
}

// prewarmPromptWidths is GPU.prewarmPromptWidths for one device. Callers hold
// g.mu.
func (g *devTier) prewarmPromptWidths() {
	if g.NoPromptPrewarm {
		return
	}
	g.prewarmHeadKernels()
	g.prewarmComposed()
	g.prewarmRunWidths()
	grain := g.promptGrain()
	if g.NoExactPrompt || g.promptW <= grain || g.promptsReserved() {
		return
	}
	// The composer's prompt forms of each width are formed by its walk
	// (promptForms) and stay with their blocks when the scratch is dropped.
	g.prewarming = true
	defer func() { g.prewarming = false }()
	for w := grain; w < g.promptW; w += grain {
		if g.bbs[w] != nil || w == g.stepW {
			continue
		}
		if g.prepBatch(w) {
			g.PromptWidthsWarmed++
		}
		g.dropBatch(w)
	}
}

// prewarmHeadKernels forms the decode scratch's prompt-only part, which a
// first prompt would form otherwise: the row take the folded head reads, at
// every width a chunk runs -- each prompt width the placement warms, the
// reserved one and the step's. PrepHead calls it once the head is resident;
// placement may end before the head is offered. Callers hold g.mu.
func (g *devTier) prewarmHeadKernels() {
	hb := g.bs
	if g.NoPromptPrewarm || hb == nil || hb.head == nil || !hb.head.ok || hb.p.NEmbd != hb.head.k {
		return
	}
	if err := g.foldReqBuf(hb); err != nil {
		g.fail("the folded head's row take: " + err.Error())
		return
	}
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	// Every width a chunk folds its last row at: one row, a step run in
	// another geometry's set; the reserved prompt width
	// and its grains, the ragged step's, and every batched scratch held --
	// where no prompt width fits beside the blocks, a scratch of another
	// width still runs the chunks.
	widths := []int{1, g.promptW, g.stepW}
	if grain := g.promptGrain(); !g.NoExactPrompt && grain > 0 {
		for w := grain; w < g.promptW; w += grain {
			widths = append(widths, w)
		}
	}
	for w := range g.bbs {
		widths = append(widths, w)
	}
	for i, w := range widths {
		widths[i] = g.takeRows(w)
	}
	slices.Sort(widths)
	for i, w := range widths {
		if w < 1 || i > 0 && w == widths[i-1] {
			continue
		}
		if _, err := g.servedRowTake(hb, hb.p.NEmbd, w); err != nil {
			g.fail("the folded head's row take: " + err.Error())
			return
		}
	}
}

// noRoomKey is a batched width of one geometry set.
type noRoomKey struct {
	geo   geoKey
	width int
}

// budgetAt is a device's budget when a batched width did not fit it: the bytes
// charged, the limit and the history promised to admitted rows.
type budgetAt struct{ used, limit, promised uint64 }

// markNoRoom records that the batched width did not fit the budget as it now
// stands. Callers hold g.mu.
func (g *devTier) markNoRoom(width int) {
	if g.noRoom == nil {
		g.noRoom = map[noRoomKey]budgetAt{}
	}
	g.noRoom[noRoomKey{g.geoCur, width}] = budgetAt{g.used, g.limit, g.promisedBytes()}
}

// noRoomFor reports that the batched width was refused for the budget and
// nothing has given room back since: no fewer bytes charged, no higher limit,
// no less history promised. Building it again would compile every kernel of
// the width and allocate its buffers only to drop them, and a step that runs
// at the reserved width (batchFor) did that every step on a card the width
// did not fit. Callers hold g.mu.
//
// A wider width than one refused is refused with it: a scratch grows with its
// rows, and a bidirectional prompt asks for its own length every time (a
// width a prompt), which rebuilt and dropped a scratch per prompt.
func (g *devTier) noRoomFor(width int) bool {
	for k, at := range g.noRoom {
		if k.geo != g.geoCur || k.width > width {
			continue
		}
		if g.used < at.used || g.limit > at.limit || g.promisedBytes() < at.promised {
			delete(g.noRoom, k)
			continue
		}
		return true
	}
	return false
}

// promptsReserved reports whether the device's prompts run in its reserved
// width with their rows the call's, where the composer serves them
// (promptComposed, asked at each call): a placement then warms no other
// width.
func (g *devTier) promptsReserved() bool {
	return g.promptW >= 2 && !g.ComposedWidths
}
