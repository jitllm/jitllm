package gpu

import (
	"slices"

	"github.com/jitllm/jitllm/backend"
)

// A streamed block's form is cut where the host acts in the middle of it: the
// selection read back, its experts made resident, the page table written. A
// token holding such a block cannot be recorded whole, and its launches were
// each issued by the host, one driver call apiece. The stretches between the
// cuts hold no host action, so each is recorded as a graph of its own and
// replayed: the cut stays in the host's hands and the launches around it cost
// one call a stretch.
//
// A piece is the launches of one form's codes [lo, hi), as they bind this call:
// each code's groups and every buffer it reads. A recording is kept with
// that binding and replayed when a later call binds alike, so nothing a
// recording bakes in can differ from what an issued launch would have used: a
// call that binds a buffer, a group count or a history length otherwise makes
// a recording of its own, and a lane keeps a few per piece.

// pieceVariants is how many recordings a piece keeps: a linear block's
// recurrent state alternates between two halves, and a history grows into
// another group count at each score grain.
const pieceVariants = 4

// pieceKey names a stretch of one lane's served form, for one session.
type pieceKey struct {
	sv     *servedPart
	sid    uint64
	lo, hi int
}

// pieceRec is a recorded piece with the binding it was recorded at.
type pieceRec struct {
	rec    backend.Recording
	idx    []int
	groups []int
	bufs   []backend.Buf
	used   uint64
}

// pieceSig is the binding of the piece being launched, its slices reused
// call to call.
type pieceSig struct {
	idx    []int
	groups []int
	bufs   []backend.Buf
	n      []int
}

func (p *pieceSig) reset() {
	p.idx, p.groups, p.n = p.idx[:0], p.groups[:0], p.n[:0]
	clear(p.bufs)
	p.bufs = p.bufs[:0]
}

func (p *pieceSig) add(i, groups int, bufs []backend.Buf) {
	p.idx, p.groups = append(p.idx, i), append(p.groups, groups)
	p.bufs = append(p.bufs, bufs...)
}

// matches says r was recorded at this binding.
func (r *pieceRec) matches(p *pieceSig) bool {
	return slices.Equal(r.idx, p.idx) && slices.Equal(r.groups, p.groups) && slices.Equal(r.bufs, p.bufs)
}

// pieceRecorder is the session the launcher issues to, where a piece may be
// recorded: the submission is one a whole-token recording would serve if it
// were not cut, nothing is being captured already and no persistent plan holds
// launches back.
func (g *devTier) pieceRecorder(lc *launcher) (backend.Recorder, bool) {
	if g.capturing || g.pieceOff || g.NoPieces || lc == nil || lc.to == nil || lc.to.s == nil {
		return nil, false
	}
	if ps := lc.to.ps; ps != nil && ps.on {
		return nil, false
	}
	if !g.recordable(g.subs, false) {
		return nil, false
	}
	for i := range g.subs {
		a := &g.subs[i]
		if a.paging || a.bs.pkv != nil && a.bs.pkv.st != nil {
			return nil, false
		}
	}
	return g.recorderOf(lc.to.s)
}

// launchPiece is launchCodes for a stretch of codes the host acts on either
// side of: replayed from a recording of the same binding where the lane has
// one, recorded and replayed where it has none, issued one by one where
// the session cannot record.
func (sv *servedPart) launchPiece(g *devTier, lc *launcher, inst *partInst, in, out []backend.Buf, lo, hi int) (unitLaunches, error) {
	rec, ok := g.pieceRecorder(lc)
	if !ok {
		return sv.launchCodes(lc, inst, in, out, lo, hi)
	}
	sig := &g.pieceSig
	sig.reset()
	var ran unitLaunches
	for i := lo; i < hi; i++ {
		bufs, groups, run, err := sv.bindCode(inst, in, out, i)
		if err != nil {
			return ran, err
		}
		if !run {
			continue
		}
		sig.add(i, groups, bufs)
		sig.n = append(sig.n, len(bufs))
		ran.counted(&sv.f.codes[i], groups)
	}
	if len(sig.idx) == 0 {
		return ran, nil
	}
	key := pieceKey{sv: sv, sid: g.subs[0].key.sid, lo: lo, hi: hi}
	g.pieceTick++
	vs := g.pieceRecs[key]
	for j := range vs {
		if !vs[j].matches(sig) {
			continue
		}
		vs[j].used = g.pieceTick
		if err := rec.Replay(vs[j].rec); err != nil {
			g.stale = append(g.stale, vs[j].rec)
			g.pieceRecs[key] = slices.Delete(vs, j, j+1)
			g.pieceOff = true
			g.PieceDeclined++
			return sv.launchCodes(lc, inst, in, out, lo, hi)
		}
		g.PieceReplays++
		return ran, nil
	}
	return g.capturePiece(sv, lc, rec, key, sig, ran)
}

// capturePiece records sig's launches as a new variant of the piece key names
// and replays it: a capture runs nothing. A session that will not record
// leaves the lane issuing pieces one by one.
func (g *devTier) capturePiece(sv *servedPart, lc *launcher, rec backend.Recorder, key pieceKey, sig *pieceSig, ran unitLaunches) (unitLaunches, error) {
	var ierr error
	g.capturing = true
	r, err := backend.Record(rec, func() {
		at := 0
		for j, i := range sig.idx {
			fc := &sv.f.codes[i]
			if ierr = lc.issue(fc.k, sig.groups[j], fc.width, sig.bufs[at:at+sig.n[j]]...); ierr != nil {
				return
			}
			at += sig.n[j]
		}
	})
	g.capturing = false
	if ierr != nil {
		if r != nil {
			g.stale = append(g.stale, r)
		}
		return ran, ierr
	}
	if err != nil {
		if r != nil {
			g.stale = append(g.stale, r)
		}
		g.pieceOff = true
		g.PieceDeclined++
		return ran, g.reissue(lc, sv, sig)
	}
	if err := rec.Replay(r); err != nil {
		g.stale = append(g.stale, r)
		g.pieceOff = true
		g.PieceDeclined++
		return ran, g.reissue(lc, sv, sig)
	}
	g.PieceCaptures++
	if g.pieceRecs == nil {
		g.pieceRecs = make(map[pieceKey][]pieceRec)
	}
	vs := g.pieceRecs[key]
	if len(vs) >= pieceVariants {
		old := 0
		for j := range vs {
			if vs[j].used < vs[old].used {
				old = j
			}
		}
		g.stale = append(g.stale, vs[old].rec)
		vs = slices.Delete(vs, old, old+1)
	}
	g.pieceRecs[key] = append(vs, pieceRec{rec: r, idx: slices.Clone(sig.idx), groups: slices.Clone(sig.groups),
		bufs: slices.Clone(sig.bufs), used: g.pieceTick})
	return ran, nil
}

// reissue issues sig's launches one by one, for a piece the session would not
// record.
func (g *devTier) reissue(lc *launcher, sv *servedPart, sig *pieceSig) error {
	at := 0
	for j, i := range sig.idx {
		fc := &sv.f.codes[i]
		if err := lc.issue(fc.k, sig.groups[j], fc.width, sig.bufs[at:at+sig.n[j]]...); err != nil {
			return err
		}
		at += sig.n[j]
	}
	return nil
}

// dropPieces retires the lane's piece recordings, session sid's or, with all,
// every one.
func (l *lane) dropPieces(sid uint64, all bool) {
	for k, vs := range l.pieceRecs {
		if !all && k.sid != sid {
			continue
		}
		for _, v := range vs {
			l.stale = append(l.stale, v.rec)
		}
		delete(l.pieceRecs, k)
	}
}
