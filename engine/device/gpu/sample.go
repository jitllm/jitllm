package gpu

import (
	"encoding/binary"
	"errors"
	"math"
	"slices"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// The device sampler (nn.Head.SampleK): after the head, the composed walk
// (graph.SampleWalk) draws a top-k draw's token in the token's submission
// -- the penalty, the k best, the cuts and the walk at the caller's uniform
// -- and the token is read back in place of the vocabulary's logits.

// sampleMaxK is the largest k the device serves. It sizes nothing a
// recording names; a larger k reads the row back and the CPU draws.
const sampleMaxK = nn.SampleMaxK

// prepSample readies this lane's buffers for head's sampler, false where its
// k is past the bound or its window is not a row over the vocabulary: the
// call reads the logits back. Callers hold g.mu, outside any Session.
func (g *devTier) prepSample(head *nn.Head) bool {
	n, k := head.W.Rows, head.SampleK
	if k < 1 || k >= n || k > sampleMaxK || !head.SamplePenalty.Off() && len(head.SampleWindow) != n {
		return false
	}
	w := g.scratchWin()
	defer w.close()
	return g.sampleBufs(n)
}

// sampleBufs makes this lane's sampler buffers for a vocabulary of n tokens,
// false where they are another vocabulary's.
func (g *devTier) sampleBufs(n int) bool {
	l := g.lane
	if l.sampleWindow != nil {
		return l.sampleN == n
	}
	sizes := [...]int{4 * n, 4 * len(nn.Penalties{}), 4 * len(nn.Head{}.WalkArgs)}
	var bufs [len(sizes)]backend.Buf
	for i, sz := range sizes {
		b, err := g.alloc(sz)
		if err != nil {
			for _, f := range bufs[:i] {
				f.Free()
			}
			g.fail("the sampler's buffers: " + err.Error())
			return false
		}
		bufs[i] = b
	}
	// Penalties that are off read the window too, times zero: a count the
	// allocator left as NaN would make the row NaN.
	if err := g.zeroBuf(bufs[0], sizes[0]); err != nil {
		for _, f := range bufs {
			f.Free()
		}
		g.fail("the sampler's window: " + err.Error())
		return false
	}
	l.sampleWindow, l.samplePenalty, l.sampleWalk, l.sampleN = bufs[0], bufs[1], bufs[2], n
	l.winLog = nil
	return true
}

// freeSample gives back the lane's sampler buffers.
func (l *lane) freeSample() {
	for _, b := range [...]*backend.Buf{&l.sampleWindow, &l.samplePenalty, &l.sampleWalk} {
		if *b != nil {
			(*b).Free()
			*b = nil
		}
	}
}

// The rows' draws (nn.Head.RowDraws): a ragged step's per-row head ends in
// the composed walk at the step's rows (ragDraws) in place of its greedy
// tokens, each row reading its own penalties, window and walk words, and
// the tokens are read back as the greedy ones are, with the logits of the
// rows the host draws or reads alone.

// prepRowDraws readies scratch bs's rows' sampler buffers for the n wanted
// rows of a ragged step, false where a row's draw is not one the walk or
// the whole row's walk serves (nn.Head.Draws), a walk the rows ask is not
// the head's or not formed at the step's rows, or the buffers do not fit:
// the step's rows then read their logits back. It returns the walks the
// step runs, 0 for none. Callers hold g.mu, outside any Session.
func (g *devTier) prepRowDraws(head *nn.Head, bs, hb *blockScratch, n int) uint8 {
	v := head.W.Rows
	if len(head.RowDraws) < n || v != bs.ragVocab {
		return 0
	}
	forms := uint8(0)
	for _, d := range head.RowDraws[:n] {
		if d.K < 1 || d.K >= v || d.K > sampleMaxK || !d.Penalty.Off() && len(d.Window) != v {
			return 0
		}
		switch d.Form {
		case nn.DrawWalk:
			forms |= drawWalks
		case nn.DrawRow, nn.DrawCut:
			forms |= drawWholes
		default:
			return 0
		}
	}
	formed := func(gr, held *graph.Graph) bool {
		if gr == nil || gr != held {
			return false
		}
		sv, ok := g.served[servedKey{kind: nn.PartSample, graph: gr, rows: bs.ragRows}]
		return ok && sv != nil && !sv.bare
	}
	if forms&drawWalks != 0 && !formed(head.SampleWalk, hb.sampleWalk) ||
		forms&drawWholes != 0 && !formed(head.Draws[nn.DrawRow], hb.wholeWalk) || !g.rowDrawBufs(bs) {
		return 0
	}
	return forms
}

// drawWalks and drawWholes are the walks a ragged step's draw runs
// (prepRowDraws): the walk, the whole row's.
const (
	drawWalks uint8 = 1 << iota
	drawWholes
)

// rowDrawBufs makes bs's rows' sampler buffers, once, false where they do
// not fit.
func (g *devTier) rowDrawBufs(bs *blockScratch) bool {
	if bs.rowWindow != nil {
		return true
	}
	rows, n := bs.ragRows, bs.ragVocab
	sizes := [...]int{4 * rows * n, 4 * rows * len(nn.Penalties{}), 4 * rows * len(nn.RowDraw{}.Walk), 4 * rows, 4}
	need := uint64(0)
	for _, sz := range sizes {
		need += g.footprint(sz)
	}
	if !g.room(need) {
		return false
	}
	defer g.scratchWin().close()
	if g.winAhead(need) != nil {
		return false
	}
	var bufs [len(sizes)]backend.Buf
	for i, sz := range sizes {
		b, err := g.alloc(sz)
		// Penalties that are off read the window too, times zero: a count
		// the allocator left as NaN would make the row NaN.
		if err == nil && i == 0 {
			err = g.zeroBuf(b, sz)
		}
		if err == nil && i == 3 {
			err = b.Write(slices.Repeat(binary.LittleEndian.AppendUint32(nil, uint32(n)), rows))
		}
		if err != nil {
			if b != nil {
				b.Free()
			}
			for _, f := range bufs[:i] {
				f.Free()
			}
			return false
		}
		bufs[i] = b
	}
	bs.rowWindow, bs.rowPenalty, bs.rowWalk, bs.rowNone, bs.rowCalls = bufs[0], bufs[1], bufs[2], bufs[3], bufs[4]
	bs.rowWinLog, bs.rowWinSeq = make([]*nn.WindowLog, rows), make([]uint64, rows)
	return true
}

// stageRowDraws writes the n wanted rows' penalty and walk words, and the
// window of each row whose penalties apply: the counts its log names since
// the card's row was written, where that row holds the same log's window,
// else the whole row.
func (g *devTier) stageRowDraws(bs *blockScratch, head *nn.Head, n int, w func(backend.Buf, []byte), wAt func(backend.Buf, int, []byte)) {
	l := g.lane
	v, np, nw := bs.ragVocab, len(nn.Penalties{}), len(nn.RowDraw{}.Walk)
	b := slices.Grow(l.rowHost[:0], 4*n*(np+nw)+4)
	for _, d := range head.RowDraws[:n] {
		for _, p := range d.Penalty {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(p))
		}
	}
	for _, d := range head.RowDraws[:n] {
		for _, x := range d.Walk {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
		}
	}
	// The whole row's walk runs through the last of its rows, which lead
	// the walks (nn.RowDraw).
	whole := 0
	for r, d := range head.RowDraws[:n] {
		if d.Form != nn.DrawWalk {
			whole = r + 1
		}
	}
	b = binary.LittleEndian.AppendUint32(b, uint32(whole))
	l.rowHost = b
	w(bs.rowPenalty, b[:4*n*np])
	w(bs.rowWalk, b[4*n*np:4*n*(np+nw)])
	w(bs.rowCalls, b[4*n*(np+nw):])
	for r, d := range head.RowDraws[:n] {
		if d.Penalty.Off() {
			continue
		}
		lg, at := d.Log, bs.rowWinSeq[r]
		if lg != nil && bs.rowWinLog[r] == lg && lg.Keeps(at) {
			for m := at; m < lg.Seq; m++ {
				id := int(lg.At(m))
				wAt(bs.rowWindow, 4*(r*v+id), f32b(d.Window[id:id+1]))
			}
			g.SampleWindowBytes += 4 * int64(lg.Seq-at)
		} else {
			wAt(bs.rowWindow, 4*r*v, f32b(d.Window))
			g.SampleWindowBytes += 4 * int64(len(d.Window))
		}
		bs.rowWinLog[r] = lg
		if lg != nil {
			bs.rowWinSeq[r] = lg.Seq
		}
	}
}

// ragDraws writes each of a ragged step's n wanted rows' draw into
// bs.ragTok: the composer's walk at the scratch's rows over the rows' logits
// and their words (stageRowDraws), its rows the call's (headCalls), where
// any row draws by it; then the whole row's walk through the last row that
// draws by it (rowCalls), those rows leading the walks'.
func (g *devTier) ragDraws(lc *launcher, bs, hb *blockScratch, forms uint8, n int) error {
	ins := [...]backend.Buf{bs.ragOut(), bs.rowWindow, bs.rowPenalty, bs.rowWalk, bs.rowNone}
	if forms&drawWalks != 0 {
		sv, err := g.servedSampleAt(hb.sampleWalk, bs.ragRows)
		if err != nil {
			return err
		}
		sv.rows, sv.sl.tables[tableKey(composer.TableCall)] = n, bs.headCalls
		if err := sv.run(g, lc, sv.inst, ins[:4], []backend.Buf{bs.ragTok}); err != nil {
			return err
		}
	}
	if forms&drawWholes == 0 {
		return nil
	}
	sv, err := g.servedSampleAt(hb.wholeWalk, bs.ragRows)
	if err != nil {
		return err
	}
	sv.rows, sv.sl.tables[tableKey(composer.TableCall)] = n, bs.rowCalls
	return sv.run(g, lc, sv.inst, ins[:], []backend.Buf{bs.ragTok})
}

// prepRowWalk forms the walk and the whole row's walk at rows rows
// (ragDraws), at placement: a step forms nothing, and one whose walk did not
// form reads its rows' logits back (prepRowDraws). The walks are a lever
// over the rows' logits, not what runs a block: their buffers take only the
// room the blocks leave (optional), after the card's page space is sized
// (formRowWalks), and a card short of it forms none (RowWalksWithheld).
// Callers hold g.mu.
func (g *devTier) prepRowWalk(rows int) {
	if g.bs == nil || !g.prewarming || g.spaceDue() {
		return
	}
	was := g.optional
	g.optional = true
	defer func() { g.optional = was }()
	for _, gr := range [...]*graph.Graph{g.bs.sampleWalk, g.bs.wholeWalk} {
		if gr == nil {
			continue
		}
		if _, err := g.servedSampleAt(gr, rows); err != nil {
			if errors.As(err, new(partRoomError)) {
				g.RowWalksWithheld++
				g.walksOwed = true
				continue
			}
			g.fail("the composed rows walk: " + err.Error())
		}
	}
}

// formRowWalks forms the rows' walks at every width the head runs rows at
// (prepRowWalk), once the card's page space has taken its room, where the
// caller states ragged steps (Config.StepRows) and so the per-row logits the
// walks read are held. Callers hold g.mu.
func (g *devTier) formRowWalks() {
	bs := g.bs
	if bs == nil || bs.head == nil || g.argmaxOut == nil || g.NoPromptPrewarm || g.StepRows <= 0 {
		return
	}
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	for w, bb := range g.bbs {
		if bb != nil {
			w = g.headRows(bb, bs.head.nrows)
			if bb.ragRows > 0 && bb.ragRows != w {
				g.prepRowWalk(bb.ragRows)
			}
		}
		g.prepRowWalk(w)
	}
}

// dropOptional lets the optional parts go (the rows' walks, prepRowWalk)
// where n bytes do not fit beside them, and reports whether n fits: a block's
// weights, its history or the page space take that room back before any
// block is paged out, streamed or given fewer slots. The whole row's walk
// goes before the sampling walk and the widest before the narrower, each
// only while n does not fit; their rows then draw on the host. Callers hold
// g.mu.
func (g *devTier) dropOptional(n uint64) bool {
	return g.giveOptional(func() bool { return g.room(n) })
}

// giveOptional is dropOptional until fits holds: a peer's optional parts
// give their room to another model's block before any of its blocks page
// out (fromPeer), the rows calls' buffers last (giveRowsCallsFor). Callers
// hold g.mu.
func (g *devTier) giveOptional(fits func() bool) bool {
	return g.giveParts(fits) || g.giveRowsCallsFor(fits)
}

// giveRowsCallsFor gives the rows calls' buffers back (giveRowsCalls) where
// fits does not hold, and says whether it does after. They are remade at the
// next call, so they go only where the room is short past what else gives
// it: a streamed block's page-in pages its victims first (reclaim). Callers
// hold g.mu.
func (g *devTier) giveRowsCallsFor(fits func() bool) bool {
	if fits() {
		return true
	}
	if g.inSub {
		return false
	}
	g.giveRowsCalls()
	return fits()
}

// giveParts is giveOptional over the optional served parts alone. Callers
// hold g.mu.
func (g *devTier) giveParts(fits func() bool) bool {
	if fits() {
		return true
	}
	if g.inSub {
		return false
	}
	var keys []servedKey
	g.eachLane(func(l *lane) {
		for sk, sv := range l.served {
			if sv != nil && sv.optional && !slices.Contains(keys, sk) {
				keys = append(keys, sk)
			}
		}
	})
	whole := func(sk servedKey) bool { return g.bs != nil && sk.graph == g.bs.wholeWalk }
	slices.SortFunc(keys, func(a, b servedKey) int {
		if wa, wb := whole(a), whole(b); wa != wb {
			if wa {
				return -1
			}
			return 1
		}
		return b.rows - a.rows
	})
	for i, sk := range keys {
		if i == 0 {
			g.dropGraph()
		}
		g.eachLane(func(l *lane) {
			if sv := l.served[sk]; sv != nil {
				delete(l.served, sk)
				g.dropPart(sv)
			}
		})
		g.RowWalksWithheld++
		g.walksOwed = true
		if fits() {
			return true
		}
	}
	return false
}
