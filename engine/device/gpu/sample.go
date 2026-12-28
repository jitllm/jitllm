package gpu

import (
	"encoding/binary"
	"errors"
	"math"
	"math/bits"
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
	// The widest rows each walk is formed at (prepRowWalk), the rows'
	// logits' where it fits.
	formed := func(gr, held *graph.Graph) int {
		if gr == nil || gr != held {
			return 0
		}
		for w := g.walkRows(bs.ragRows); w > 0; w = g.narrowerWalk(w) {
			if sv, ok := g.served[servedKey{kind: nn.PartSample, graph: gr, rows: w}]; ok && sv != nil && !sv.bare {
				return w
			}
		}
		return 0
	}
	var ws [2]int
	if forms&drawWalks != 0 {
		if ws[0] = formed(head.SampleWalk, hb.sampleWalk); ws[0] == 0 {
			return 0
		}
	}
	if forms&drawWholes != 0 {
		if ws[1] = formed(head.Draws[nn.DrawRow], hb.wholeWalk); ws[1] == 0 {
			return 0
		}
	}
	if !g.rowDrawBufs(bs) {
		return 0
	}
	for _, w := range ws {
		if w > 0 && n > w && g.walkCutAt(bs, w) == nil {
			return 0
		}
	}
	bs.walkW, bs.wholeCuts = ws, 0
	if ws[1] > 0 {
		bs.wholeCuts = (wholeRows(head, n) + ws[1] - 1) / ws[1]
	}
	g.RowWalkDraws += n
	if ws[0] > 0 && n > ws[0] {
		g.RowWalkChunks += (n + ws[0] - 1) / ws[0]
	}
	if ws[1] > 0 && n > ws[1] {
		g.RowWalkChunks += bs.wholeCuts
	}
	return forms
}

// wholeRows is the rows of a step's n wanted rows the whole row's walk runs
// through: those to the last that draws by it, which lead the walks'
// (nn.RowDraw).
func wholeRows(head *nn.Head, n int) int {
	whole := 0
	for r, d := range head.RowDraws[:n] {
		if d.Form != nn.DrawWalk {
			whole = r + 1
		}
	}
	return whole
}

// walkAlign is the rows a rows walk's chunk starts at a multiple of
// (walkCutAt), so every view of it binds where a backend takes one: four
// rows of words are 16 bytes, of the penalties 48 and of the walk words
// 176, and a row of logits is a multiple of 4 bytes.
const walkAlign = 4

// walkGrain is the fewest rows a rows walk is formed at (narrowerWalk).
const walkGrain = 8

// walkRows is the rows a rows walk is first formed at over per-row logits
// of rows rows: theirs, or RowWalkRows where that is fewer.
func (g *devTier) walkRows(rows int) int {
	if g.RowWalkRows > 0 && g.RowWalkRows < rows && !g.KeepsRowWalkWidth {
		return max(walkAlign, g.RowWalkRows/walkAlign*walkAlign)
	}
	return rows
}

// narrowerWalk is the rows a rows walk is formed at where w does not fit:
// the power of two below w down to walkGrain, 0 past it or where the tier
// keeps the walks at their logits' rows (KeepsRowWalkWidth).
func (g *devTier) narrowerWalk(w int) int {
	if g.KeepsRowWalkWidth || w <= walkGrain {
		return 0
	}
	return max(walkGrain, 1<<(bits.Len(uint(w-1))-1))
}

// walkCut is a rows walk's chunks at w rows (rowWalk): each chunk's first
// row, the walk's inputs and the tokens bound there, and the two words of
// its rows, the walk's and the whole row's walk's, in calls.
type walkCut struct {
	w      int
	calls  backend.Buf
	chunks []walkChunk
}

// walkChunk is one chunk of a walkCut.
type walkChunk struct {
	at                  int
	ins                 [5]backend.Buf
	tok                 [1]backend.Buf
	walkCall, wholeCall backend.Buf
}

// walkCallStride is the bytes between a walkCut's call words: 256, the most
// a backend asks a view's offset to be a multiple of.
const walkCallStride = 256

// free lets the cut's views and its words go; the views leave the buffers
// they bind.
func (c *walkCut) free() {
	for i := range c.chunks {
		ch := &c.chunks[i]
		for _, b := range [...]backend.Buf{ch.ins[0], ch.ins[1], ch.ins[2], ch.ins[3], ch.ins[4], ch.tok[0], ch.walkCall, ch.wholeCall} {
			if b != nil {
				b.Free()
			}
		}
	}
	if c.calls != nil {
		c.calls.Free()
	}
	c.chunks, c.calls = nil, nil
}

// walkCutAt is scratch bs's chunks of w rows over its rows' logits, made the
// first time a step draws more rows than a walk formed at w: chunk c starts
// at c*w, the last where its w rows end with the logits', so every view
// holds the w rows its walk is formed at. Nil where the words do not fit or
// a backend refuses a view's offset: the step's rows then read their logits
// back. Callers hold g.mu, outside any Session.
func (g *devTier) walkCutAt(bs *blockScratch, w int) *walkCut {
	for i := range bs.walkCuts {
		if bs.walkCuts[i].w == w {
			return &bs.walkCuts[i]
		}
	}
	rows, v := bs.ragRows, bs.ragVocab
	if w%walkAlign != 0 || w >= rows || (rows-w)%walkAlign != 0 {
		return nil
	}
	np, nw := len(nn.Penalties{}), len(nn.RowDraw{}.Walk)
	n := (rows + w - 1) / w
	size := 2 * n * walkCallStride
	need := g.footprint(size)
	if !g.room(need) {
		return nil
	}
	defer g.scratchWin().close()
	if g.winAhead(need) != nil {
		return nil
	}
	calls, err := g.alloc(size)
	if err != nil {
		return nil
	}
	cut := walkCut{w: w, calls: calls, chunks: make([]walkChunk, n)}
	view := func(b backend.Buf, off, size int) backend.Buf {
		if err != nil {
			return nil
		}
		var vb backend.Buf
		vb, err = backend.View(b, off, size)
		return vb
	}
	for c := range cut.chunks {
		at := min(c*w, rows-w)
		ch := &cut.chunks[c]
		ch.at = at
		ch.ins = [5]backend.Buf{view(bs.ragOut(), 4*at*v, 4*w*v), view(bs.rowWindow, 4*at*v, 4*w*v),
			view(bs.rowPenalty, 4*at*np, 4*w*np), view(bs.rowWalk, 4*at*nw, 4*w*nw), view(bs.rowNone, 4*at, 4*w)}
		ch.tok[0] = view(bs.ragTok, 4*at, 4*w)
		ch.walkCall = view(calls, 2*c*walkCallStride, 4)
		ch.wholeCall = view(calls, (2*c+1)*walkCallStride, 4)
	}
	if err != nil {
		cut.free()
		return nil
	}
	bs.walkCuts = append(bs.walkCuts, cut)
	return &bs.walkCuts[len(bs.walkCuts)-1]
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
	b := slices.Grow(l.rowHost[:0], 4*n*(np+nw)+4+8*len(bs.walkCuts)*n)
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
	// Each chunk's rows where a walk runs them a chunk at a time (rowWalk):
	// the walk's, from the chunk's first row to the step's last, and the
	// whole row's walk's to its last.
	end := len(b)
	walk, wholeCut := bs.cutOf(bs.walkW[0], n), bs.cutOf(bs.walkW[1], n)
	if walk != nil {
		for c := range (n + walk.w - 1) / walk.w {
			b = binary.LittleEndian.AppendUint32(b, uint32(min(n, c*walk.w+walk.w)-walk.chunks[c].at))
		}
	}
	if wholeCut != nil {
		for c := range bs.wholeCuts {
			at := wholeCut.chunks[c].at
			b = binary.LittleEndian.AppendUint32(b, uint32(min(n, c*wholeCut.w+wholeCut.w, whole)-at))
		}
	}
	l.rowHost = b
	w(bs.rowPenalty, b[:4*n*np])
	w(bs.rowWalk, b[4*n*np:4*n*(np+nw)])
	w(bs.rowCalls, b[4*n*(np+nw):end])
	at := end
	if walk != nil {
		for c := range (n + walk.w - 1) / walk.w {
			wAt(walk.calls, 2*c*walkCallStride, b[at:at+4])
			at += 4
		}
	}
	if wholeCut != nil {
		for c := range bs.wholeCuts {
			wAt(wholeCut.calls, (2*c+1)*walkCallStride, b[at:at+4])
			at += 4
		}
	}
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
	if forms&drawWalks != 0 {
		if err := g.rowWalk(lc, bs, hb.sampleWalk, bs.walkW[0], n, 0, bs.headCalls); err != nil {
			return err
		}
	}
	if forms&drawWholes == 0 {
		return nil
	}
	return g.rowWalk(lc, bs, hb.wholeWalk, bs.walkW[1], n, bs.wholeCuts, bs.rowCalls)
}

// cutOf is bs's chunks of w rows where a step of n rows runs a walk formed
// at w a chunk at a time, nil where it runs it at once.
func (bs *blockScratch) cutOf(w, n int) *walkCut {
	if w == 0 || n <= w {
		return nil
	}
	for i := range bs.walkCuts {
		if bs.walkCuts[i].w == w {
			return &bs.walkCuts[i]
		}
	}
	return nil
}

// rowWalk runs walk gr, formed at w rows, over a step's n wanted rows: at
// once where they are no more than w, its rows' word calls, else a chunk of
// w at a time (walkCutAt), each chunk's rows its own word. wholes is the
// chunks the whole row's walk runs, its rows leading the step's (its five
// inputs), and 0 for the walk, which runs every chunk over four.
func (g *devTier) rowWalk(lc *launcher, bs *blockScratch, gr *graph.Graph, w, n, wholes int, calls backend.Buf) error {
	sv, err := g.servedSampleAt(gr, w)
	if err != nil {
		return err
	}
	k := 4
	if wholes > 0 {
		k = 5
	}
	cut := bs.cutOf(w, n)
	if cut == nil {
		ins := [...]backend.Buf{bs.ragOut(), bs.rowWindow, bs.rowPenalty, bs.rowWalk, bs.rowNone}
		sv.rows, sv.sl.tables[tableKey(composer.TableCall)] = n, calls
		return sv.run(g, lc, sv.inst, ins[:k], []backend.Buf{bs.ragTok})
	}
	chunks := (n + w - 1) / w
	if wholes > 0 {
		chunks = wholes
	}
	for c := range chunks {
		ch := &cut.chunks[c]
		call := ch.walkCall
		if wholes > 0 {
			call = ch.wholeCall
		}
		sv.rows, sv.sl.tables[tableKey(composer.TableCall)] = min(n, c*w+w)-ch.at, call
		if err := sv.run(g, lc, sv.inst, ch.ins[:k], ch.tok[:]); err != nil {
			return err
		}
	}
	return nil
}

// prepRowWalk forms the walk and the whole row's walk over per-row logits of
// rows rows (ragDraws), at placement: a step forms nothing, and one whose
// walk did not form reads its rows' logits back (prepRowDraws). The walks are
// a lever over the rows' logits, not what runs a block: their buffers take
// only the room the blocks leave (optional), after the card's page space is
// sized (formRowWalks). Each is formed at the widest of rows and narrower
// that fits (narrowerWalk), a step of more rows running it a chunk at a
// time, and a card short of the narrowest forms none (RowWalksWithheld).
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
		// The widest that fits of the logits' rows and narrower (walkRows,
		// narrowerWalk): a step drawing more rows runs it a chunk at a time.
		formed := false
		for w := g.walkRows(rows); w > 0 && !formed; w = g.narrowerWalk(w) {
			_, err := g.servedSampleAt(gr, w)
			switch {
			case err == nil:
				formed = true
				if g.RowWalkFormed == 0 || w < g.RowWalkFormed {
					g.RowWalkFormed = w
				}
			case !errors.As(err, new(partRoomError)):
				g.fail("the composed rows walk: " + err.Error())
				formed = true
			}
		}
		if !formed {
			g.RowWalksWithheld++
			g.walksOwed = true
		}
	}
	g.dropNarrowerWalks()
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

// dropNarrowerWalks lets go the rows' walks no step runs: a form narrower
// than the widest formed over the same rows, which a step runs in its place
// (prepRowDraws), and the chunks cut at its rows (walkCutAt). A raise short
// of the room forms a walk narrow; the room back, the widest forms beside
// it, at the raise or at the scratch's next build (prepRowWalk's callers).
// Callers hold g.mu, outside any submission.
func (g *devTier) dropNarrowerWalks() {
	bs := g.bs
	if bs == nil || bs.head == nil {
		return
	}
	run := map[servedKey]bool{}
	widths := map[int]bool{}
	runs := func(rows int) {
		for _, gr := range [...]*graph.Graph{bs.sampleWalk, bs.wholeWalk} {
			if gr == nil {
				continue
			}
			for w := g.walkRows(rows); w > 0; w = g.narrowerWalk(w) {
				sk := servedKey{kind: nn.PartSample, graph: gr, rows: w}
				if sv, ok := g.served[sk]; ok && sv != nil && !sv.bare {
					run[sk], widths[w] = true, true
					break
				}
			}
		}
	}
	for w, bb := range g.bbs {
		runs(w)
		if bb != nil {
			runs(g.headRows(bb, bs.head.nrows))
			if bb.ragRows > 0 {
				runs(bb.ragRows)
			}
		}
	}
	if bs.ragRows > 0 {
		runs(bs.ragRows)
	}
	var keys []servedKey
	g.eachLane(func(l *lane) {
		for sk, sv := range l.served {
			if sv != nil && sv.optional && (sk.graph == bs.sampleWalk || sk.graph == bs.wholeWalk) && !run[sk] && !slices.Contains(keys, sk) {
				keys = append(keys, sk)
			}
		}
	})
	stale := false
	for _, bb := range g.bbs {
		if bb != nil && slices.ContainsFunc(bb.walkCuts, func(c walkCut) bool { return !widths[c.w] }) {
			stale = true
		}
	}
	if len(keys) == 0 && !stale {
		return
	}
	g.dropGraph()
	for _, sk := range keys {
		g.eachLane(func(l *lane) {
			if sv := l.served[sk]; sv != nil {
				delete(l.served, sk)
				g.dropPart(sv)
			}
		})
	}
	for _, bb := range g.bbs {
		if bb == nil {
			continue
		}
		bb.walkCuts = slices.DeleteFunc(bb.walkCuts, func(c walkCut) bool {
			if widths[c.w] {
				return false
			}
			c.free()
			return true
		})
	}
}

// dropOptional lets the optional parts go (the rows' walks, prepRowWalk)
// where n bytes do not fit beside them, and reports whether n fits: a block's
// weights, its history or the page space take that room back before any
// block is paged out, streamed or given fewer slots. The whole row's walk
// goes before the sampling walk and the widest before the narrower, each
// only while n does not fit; their rows then draw on the host. A part let go
// keeps its form, bare (bareServed): forming it again in the room that comes
// back (FormOptional) is its buffers, not a composition. Callers hold g.mu.
func (g *devTier) dropOptional(n uint64) bool {
	return g.giveOptional(func() bool { return g.room(n) })
}

// giveOptional is dropOptional until fits holds: a peer's optional parts
// give their room to another model's block before any of its blocks page
// out (fromPeer). Callers hold g.mu.
func (g *devTier) giveOptional(fits func() bool) bool {
	if fits() {
		return true
	}
	if g.inSub {
		return false
	}
	var keys []servedKey
	g.eachLane(func(l *lane) {
		for sk, sv := range l.served {
			if sv != nil && sv.optional && !sv.bare && !slices.Contains(keys, sk) {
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
		g.bareServed(func(k servedKey) bool { return k == sk })
		g.RowWalksWithheld++
		g.walksOwed = true
		if fits() {
			return true
		}
	}
	return false
}
