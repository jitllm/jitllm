package gpu

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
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
// rows of a ragged step, false where a row's draw is not one the walk
// serves, the walk is not formed at the step's rows, or the buffers do not
// fit: the step's rows then read their logits back. Callers hold g.mu,
// outside any Session.
func (g *devTier) prepRowDraws(head *nn.Head, bs *blockScratch, n int) bool {
	v := head.W.Rows
	if len(head.RowDraws) < n || v != bs.ragVocab {
		return false
	}
	for _, d := range head.RowDraws[:n] {
		if d.K < 1 || d.K >= v || d.K > sampleMaxK || !d.Penalty.Off() && len(d.Window) != v {
			return false
		}
	}
	if sv, ok := g.served[servedKey{kind: nn.PartSample, graph: head.SampleWalk, rows: bs.ragRows}]; !ok || sv == nil {
		return false
	}
	return g.rowDrawBufs(bs)
}

// rowDrawBufs makes bs's rows' sampler buffers, once, false where they do
// not fit.
func (g *devTier) rowDrawBufs(bs *blockScratch) bool {
	if bs.rowWindow != nil {
		return true
	}
	rows, n := bs.ragRows, bs.ragVocab
	sizes := [...]int{4 * rows * n, 4 * rows * len(nn.Penalties{}), 4 * rows * len(nn.RowDraw{}.Walk)}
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
	bs.rowWindow, bs.rowPenalty, bs.rowWalk = bufs[0], bufs[1], bufs[2]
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
	b := slices.Grow(l.rowHost[:0], 4*n*(np+nw))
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
	l.rowHost = b
	w(bs.rowPenalty, b[:4*n*np])
	w(bs.rowWalk, b[4*n*np:])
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
// bs.ragTok: the composer's walk at the scratch's rows over the rows'
// logits and their words (stageRowDraws), its rows the call's (headCalls).
func (g *devTier) ragDraws(lc *launcher, bs, hb *blockScratch, n int) error {
	sv, err := g.servedSampleAt(hb.sampleWalk, bs.ragRows)
	if err != nil {
		return err
	}
	sv.rows, sv.sl.tables[tableKey(composer.TableCall)] = n, bs.headCalls
	return sv.run(g, lc, sv.inst, []backend.Buf{bs.ragOut(), bs.rowWindow, bs.rowPenalty, bs.rowWalk}, []backend.Buf{bs.ragTok})
}

// prepRowWalk forms the walk at rows rows (ragDraws), at placement: a step
// forms nothing, and one whose walk did not form reads its rows' logits
// back (prepRowDraws). Callers hold g.mu.
func (g *devTier) prepRowWalk(rows int) {
	if g.bs == nil || g.bs.sampleWalk == nil || !g.prewarming {
		return
	}
	if _, err := g.servedSampleAt(g.bs.sampleWalk, rows); err != nil {
		g.fail("the composed rows walk: " + err.Error())
	}
}
