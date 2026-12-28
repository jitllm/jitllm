package gpu

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device"
)

// A block moving between two devices of one tier: the target takes the block
// (staged ahead, or prepared now), the session's history is copied from the
// source's pages into pages the target allocates, the route switches and the
// source frees the block. The history never passes through the session's cache:
// it goes card to card (backend.PeerCopier) where the backend can, and
// otherwise through a host buffer in chunks, the read of one overlapping the
// write of the last.

// moveChunk is the staged path's buffer: big enough that a transfer runs at
// the link's rate, small enough that two of them are nothing beside a card.
const moveChunk = 16 << 20

// StageBlock is stageBlock for the zero session.
func (g *GPU) StageBlock(li int, to string, p *device.LayerPlan, w *device.LayerWeights, positions int) bool {
	return g.stageBlock(0, li, to, p, w, positions)
}

// retiree is one thing a move left on its source: block li, or the
// projection (li -1).
type retiree struct {
	d  *devTier
	li int
}

// RetireMoved frees, on another goroutine, what the moves since the last call
// left on their sources: the blocks' weights and history there, and a
// projection that followed them. The routes already name the targets, so no
// step reads them; the frees -- a driver free of every tensor, a graph
// dropped -- are a few milliseconds a block, and inside the pause they were
// most of it. Every placement call settles them first. The cards' free
// frames the moves read through go back first (trimFrames).
func (g *GPU) RetireMoved() {
	for _, d := range g.devs {
		d.trimFrames()
	}
	g.mu.Lock()
	list := g.retire
	g.retire = nil
	g.mu.Unlock()
	if len(list) == 0 {
		return
	}
	g.retiring.Add(1)
	go func() {
		defer g.retiring.Done()
		for _, r := range list {
			if r.li < 0 {
				r.d.dropHead()
				continue
			}
			r.d.ReleaseLayers(r.li, r.li+1)
		}
	}()
}

// settle waits for RetireMoved's frees.
func (g *GPU) settle() { g.retiring.Wait() }

// stageBlock prepares block li on the named device -- its weights uploaded,
// its kernels built, this session's history structures made -- without
// routing the block there, so a move's commit (moveBlock) has only the
// history left to copy. It runs while the session keeps stepping on the
// block's current device, and the steps there leave the staged block out
// until the commit routes it (devShared.stagedFor): a target running no
// block, at most a projection in its own scratch, takes no call lock, and one
// running blocks is held between its steps for the block's preparation
// (holdBetweenSteps): prepLayer changes what a submission running outside
// g.mu reads without waiting for it -- a shared block's sessions and their
// recurrent seats (addSessionRec, read by recHeld) among them. The pools grown
// ahead after it need no hold: a growth waits for the submissions in flight
// under g.mu (growKVLayerIn). False means it was not staged; the commit then
// prepares the block itself.
func (g *GPU) stageBlock(sid uint64, li int, to string, p *device.LayerPlan, w *device.LayerWeights, positions int) bool {
	g.settle()
	d, err := g.device(to)
	if err != nil {
		return false
	}
	src, staged := g.stagedAt(sid, li, d)
	if src == d || staged {
		return false
	}
	done, release, ok := g.holdBetweenSteps(d, p.Model, fmt.Sprintf("block %d", li))
	if !ok {
		return false
	}
	defer done()
	if !g.stagePrep(release, sid, li, src, d, p, w) {
		return false
	}
	// The history's pages, grown ahead beside the steps there: the pool's
	// growth copies and drops graphs, a few milliseconds a block at the
	// commit.
	d.prewarmKV(positions)
	g.mu.Lock()
	if g.staged == nil {
		g.staged = map[int]*devTier{}
	}
	g.staged[li] = d
	g.mu.Unlock()
	return true
}

// stagePrep prepares block li on d for session sid under the hold
// holdBetweenSteps took, and lets the hold go (release) whatever the
// preparation does.
func (g *GPU) stagePrep(release func(), sid uint64, li int, src, d *devTier, p *device.LayerPlan, w *device.LayerWeights) bool {
	defer release()
	d.mu.Lock()
	if d.stagedFor == nil {
		d.stagedFor = map[int]uint64{}
	}
	d.stagedFor[li] = sid
	d.mu.Unlock()
	if !d.prepLayer(sid, li, p, w, false) {
		d.mu.Lock()
		delete(d.stagedFor, li)
		d.mu.Unlock()
		return false
	}
	// The cards' peer access, enabled ahead: the commit is left the copy.
	if pc, ok := d.dev.(backend.PeerCopier); ok && src != nil && d.dev.API() == src.dev.API() {
		pc.PeerAccess(src.dev)
	}
	return true
}

// stagedAt is the device running session sid's block li and whether a
// move staged the block on d, for a caller not holding g.mu.
func (g *GPU) stagedAt(sid uint64, li int, d *devTier) (src *devTier, staged bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.at(sid, li), g.staged[li] == d
}

// headStagedOn says d runs a projection already, for a caller not holding
// g.mu.
func (g *GPU) headStagedOn(d *devTier) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.head == d || g.headRouted(d)
}

// stageHead prepares the output projection on the named device as
// stageBlock prepares a block: uploaded beside the session's steps, on a
// device that runs no projection, held between its steps where it runs
// blocks (holdBetweenSteps), so the commit's PrepHeadOn finds it there (devTier.adoptHead)
// instead of uploading inside the pause.
func (g *GPU) stageHead(to string, h *device.Head) bool {
	g.settle()
	d, err := g.device(to)
	if err != nil {
		return false
	}
	if g.headStagedOn(d) {
		return false
	}
	done, release, ok := g.holdBetweenSteps(d, h.Model, "output projection")
	if !ok {
		return false
	}
	defer release()
	defer done()
	if !d.PrepHead(h) {
		return false
	}
	g.mu.Lock()
	g.stagedHead = d
	g.mu.Unlock()
	return true
}

// holdBetweenSteps admits model's offer what to the tier (admit) for a
// staging on d, holding d's call lock exclusively where d runs a block: a
// step there runs before or after the staging, never through it. The call
// lock is taken before the admission, the order every placement call takes
// them in, and a device that came to run something between the look and the
// admission is looked at again under the lock. release lets the call lock go,
// done the admission.
func (g *GPU) holdBetweenSteps(d *devTier, model uint64, what string) (done, release func(), ok bool) {
	stepped := func() bool {
		g.mu.Lock()
		defer g.mu.Unlock()
		return g.holdsCopy(d)
	}
	release = func() {}
	for locked := false; ; locked = true {
		if locked {
			d.busy.Lock()
			release = d.busy.Unlock
		}
		if done, ok = g.admit(model, what); !ok {
			release()
			return nil, nil, false
		}
		if locked || !stepped() {
			return done, release, true
		}
		done()
	}
}

// StageHead is stageHead; it carries no session.
func (g *GPU) StageHead(to string, h *device.Head) bool { return g.stageHead(to, h) }

// Unstage frees what StageBlock prepared for blocks [lo, hi), and the
// projection StageHead prepared, that no move committed: a move abandoned
// before its token boundary, or a block its target then refused.
func (g *GPU) Unstage(lo, hi int) {
	g.settle()
	drop, at, head := g.unstaged(lo, hi)
	for i, d := range drop {
		d.ReleaseLayers(at[i], at[i]+1)
	}
	if head != nil {
		head.dropHead()
	}
	for _, d := range g.devs {
		d.trimFrames()
	}
}

// unstaged forgets the stagings of blocks [lo, hi) and the projection's,
// for a caller not holding g.mu, and returns the copies (drop, block at)
// and the projection no route runs, to free.
func (g *GPU) unstaged(lo, hi int) (drop []*devTier, at []int, head *devTier) {
	g.mu.Lock()
	defer g.mu.Unlock()
	head = g.stagedHead
	g.stagedHead = nil
	if head == g.head || g.headRouted(head) {
		head = nil
	}
	for li := lo; li < hi; li++ {
		if d := g.staged[li]; d != nil {
			delete(g.staged, li)
			if g.own[li] != d && !g.routed(li, d) {
				drop, at = append(drop, d), append(at, li)
			}
		}
	}
	return drop, at, head
}

// TakenStaged is takenStaged for the zero session.
func (g *GPU) TakenStaged() int { return g.takenStaged(0) }

// takenStaged is how many blocks StageBlock prepared that session sid's
// commits then took as they were: routed there by MoveBlock, or placed there
// by an offer (adoptStaged).
func (g *GPU) takenStaged(sid uint64) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.taken[sid]
}

// tookStaged counts one staged block session sid's commit took. Callers hold
// g.mu.
func (g *GPU) tookStaged(sid uint64) {
	if g.taken == nil {
		g.taken = map[uint64]int{}
	}
	g.taken[sid]++
}

// MoveBlock is moveBlock for the zero session.
func (g *GPU) MoveBlock(li int, to string, p *device.LayerPlan, w *device.LayerWeights, pos int) (device.BlockMoved, error) {
	return g.moveBlock(0, li, to, p, w, pos)
}

// commitStaged takes block li's staging on d for the move committing it,
// for a caller not holding d.mu: whether d still holds the staged copy.
func (d *devTier) commitStaged(li int) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	delete(d.stagedFor, li)
	return d.layers[li] != nil
}

// routeMoved routes session sid's block li from src to d once its history
// is there, for a caller not holding g.mu. The source's copy is freed once
// the caller has moved what it is moving (RetireMoved), outside the pause.
func (g *GPU) routeMoved(sid uint64, li int, src, d *devTier, shared, staged bool, p *device.LayerPlan) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.routeTo(sid, li, src, d, !shared)
	g.geo[li] = geoOf(p)
	g.split = g.split || p.MixedGeom
	delete(g.staged, li)
	if staged {
		g.tookStaged(sid)
	}
	if !shared {
		g.retire = append(g.retire, retiree{src, li})
	}
}

// moveBlock moves block li of session sid to the named device, its history
// copied device to device; pos is the session's position. Moved false with
// no error is the target refusing the block, which stays where it was;
// device.ErrNotDirect is a move the tier cannot make, with nothing changed.
func (g *GPU) moveBlock(sid uint64, li int, to string, p *device.LayerPlan, w *device.LayerWeights, pos int) (device.BlockMoved, error) {
	g.settle()
	var out device.BlockMoved
	d, err := g.device(to)
	if err != nil {
		return out, err
	}
	src, staged := g.stagedAt(sid, li, d)
	// The commit runs between the session's tokens: the staged block is the
	// session's from here, whatever the move then does with it.
	if staged {
		staged = d.commitStaged(li)
	}
	if !staged && w == nil {
		return out, device.ErrNotStaged
	}
	if src == nil {
		return out, fmt.Errorf("tier: block %d is on no device", li)
	}
	if src == d {
		out.Moved = true
		return out, nil
	}
	// A copy another session is using stays theirs: the target takes a copy
	// of its own, and this session's route and history go there.
	shared := src.sharesBeyond(li, sid)
	if !staged {
		done, ok := g.admit(p.Model, fmt.Sprintf("block %d", li))
		if !ok {
			return out, nil
		}
		// A block reading a history that stays where it is takes a copy
		// of it on the target, made from the whole of it here at the commit.
		made, err := g.copiesFor(sid, d, li, p)
		if err != nil {
			done()
			return out, err
		}
		took := false
		for _, mayPage := range [2]bool{false, true} {
			if took = d.prepLayer(sid, li, p, w, mayPage); took {
				break
			}
		}
		done()
		if !took {
			g.dropCopies(sid, d, made)
			return out, nil
		}
	}
	// Both paged is what a page copy needs; a device keeping the contiguous
	// cache is moved through the session's cache instead.
	// A target that already held a copy for another session keeps it: only
	// this session's part of it goes when the move does not happen.
	if !src.paged || !d.paged {
		g.leaveCopy(sid, li, d)
		g.mu.Lock()
		delete(g.staged, li)
		g.mu.Unlock()
		g.noteCopies(sid)
		return out, device.ErrNotDirect
	}
	path, n, err := copyHistory(sid, li, src, d, pos)
	if err != nil {
		// The source still holds the block and its history; the target's copy
		// goes.
		g.leaveCopy(sid, li, d)
		g.mu.Lock()
		delete(g.staged, li)
		g.mu.Unlock()
		g.noteCopies(sid)
		return out, err
	}
	g.routeMoved(sid, li, src, d, shared, staged, p)
	// Before the source's pages go: a block there reading this one's history
	// keeps them as its copy, and a copy the target held is its own now.
	if err := g.settleCopies(sid); err != nil {
		return out, err
	}
	if shared {
		g.leaveCopy(sid, li, src)
	}
	out.Moved, out.Path, out.Bytes = true, path, n
	return out, nil
}

// copyHistory copies session sid's history on block li from src's pages into
// pages dst allocates for it. It reports the slowest path any part took and
// the bytes copied. Pages copy raw when both pools page alike; otherwise the
// history is read into the device-independent row layout and written again
// (pagedMigrate), still without the session's cache.
func copyHistory(sid uint64, li int, src, dst *devTier, pos int) (string, uint64, error) {
	sv, dv := src.as(sid), dst.as(sid)
	if sv == nil || dv == nil {
		if sv != nil {
			sv.done()
		}
		if dv != nil {
			dv.done()
		}
		return "", 0, fmt.Errorf("tier: no lane for block %d's history on one of the devices", li)
	}
	defer sv.done()
	defer dv.done()
	// One order for the two locks, whichever way the block moves.
	a, b := sv, dv
	if dst.ord < src.ord {
		a, b = dv, sv
	}
	lockPair(a, b)
	defer unlockPair(a, b)
	path, total := "peer", uint64(0)
	worse := func(p string) {
		rank := map[string]int{device.CPU: 0, "staged": 1, "peer": 2}
		if rank[p] < rank[path] {
			path = p
		}
	}
	skp, dkp := sv.kvPages(), dv.kvPages()
	s := seqID{sid, 0}
	sk, dk := sv.sessKey(sid, li), dv.sessKey(sid, li)
	for h := range skp.blockHists(li) {
		key := histKey(sk, h)
		spl := skp.layers[key]
		if spl == nil || len(spl.owned[s]) == 0 {
			continue
		}
		for o := range spl.owned {
			if o.sid == sid && o.base != 0 {
				return "", 0, device.ErrNotDirect // a batch's rows: the instance moves them
			}
		}
		dpl := dkp.layers[histKey(dk, h)]
		if dpl == nil {
			return "", 0, fmt.Errorf("tier: block %d has no pages on %s", li, label(dst.dev, dst.ord))
		}
		n := spl.positions(pos)
		if h == 0 {
			n = pos
		}
		P := skp.p
		npages := (n + P - 1) / P
		raw := skp.p == dkp.p && spl.geom == dpl.geom &&
			len(spl.home[s]) == 0 && len(spl.owned[s]) >= npages && !slices.Contains(spl.owned[s][:npages], 0)
		if raw {
			if err := dv.rewind(sid, dkp, s, n); err != nil {
				return "", 0, err
			}
			if have := len(dpl.owned[s]); npages > have {
				if err := dv.allocPages(sid, dkp, dpl, s, npages-have); err != nil {
					return "", 0, err
				}
			}
			if err := dv.flushTabs(); err != nil {
				return "", 0, err
			}
			raw = len(dpl.home[s]) == 0 && len(dpl.owned[s]) >= npages && !slices.Contains(dpl.owned[s][:npages], 0)
		}
		if !raw && h > 0 {
			// An entry history moves as its entries, keys then values each
			// (historyMigrate), not as positions of rows.
			ew := dpl.geom.kvRow
			if dpl.geom.vWords(P) > 0 {
				ew *= 2
			}
			e := make([]float32, pos/max(1, dpl.geom.period)*ew)
			if err := sv.historyMigrate(sid, li, h, e, pos, false); err != nil {
				return "", 0, err
			}
			if err := dv.historyMigrate(sid, li, h, e, pos, true); err != nil {
				return "", 0, err
			}
			worse(device.CPU)
			total += uint64(len(e)) * 4
			continue
		}
		if !raw {
			kv := dpl.geom.kvRow
			k, v := make([]float32, n*kv), make([]float32, n*kv)
			if err := sv.pagedMigrate(sid, li, 0, k, v, n, false); err != nil {
				return "", 0, err
			}
			if err := dv.pagedMigrate(sid, li, 0, k, v, n, true); err != nil {
				return "", 0, err
			}
			worse(device.CPU)
			total += uint64(n*kv) * 8
			continue
		}
		kw, vw := spl.geom.kWords(P), spl.geom.vWords(P)
		sids, dids := spl.owned[s][:npages], dpl.owned[s][:npages]
		for _, half := range [2]copyHistoryRow{{dpl.k, spl.k, kw}, {dpl.v, spl.v, vw}} {
			if half.words == 0 {
				continue
			}
			p, err := copyPages(dv, half.d, dids, sv, spl, half.s, sids, half.words)
			if err != nil {
				return "", 0, err
			}
			worse(p)
			total += uint64(npages * half.words * 4)
		}
	}
	if total == 0 {
		path = ""
	}
	return path, total, nil
}

type copyHistoryRow struct {
	d, s  backend.Buf
	words int
}

// copyPages copies pages sids of src's buffer sb (layer pool spl) into pages
// dids of dst's buffer db, words 32-bit words a page. A backend that copies
// between its own devices does it card to card, one call a run of pages
// consecutive on both sides (backend.PeerCopier: "peer" when the cards
// address each other, "staged" when the driver bounces the bytes through the
// host). Otherwise each group of pages is gathered on the source and read in
// one transfer, and written to the target a run at a time, the read of the
// next group beside the writes of the last ("staged").
func copyPages(dst *devTier, db backend.Buf, dids []uint32, src *devTier, spl *kvLayerPool, sb backend.Buf, sids []uint32, words int) (string, error) {
	n := len(sids)
	if pc, ok := dst.dev.(backend.PeerCopier); ok && dst.dev.API() == src.dev.API() {
		path := "peer"
		for j := 0; j < n; {
			r := 1
			for j+r < n && sids[j+r] == sids[j]+uint32(r) && dids[j+r] == dids[j]+uint32(r) {
				r++
			}
			direct, err := pc.CopyPeer(db, int(dids[j])*words*4, src.dev, sb, int(sids[j])*words*4, r*words*4)
			if err != nil {
				return "", err
			}
			if !direct {
				path = "staged"
			}
			j += r
		}
		return path, nil
	}
	group := max(1, moveChunk/(words*4))
	type part struct {
		at   int
		rows []float32
		err  error
	}
	full := make(chan part, 1)
	go func() {
		defer close(full)
		for at := 0; at < n; at += group {
			rows, err := src.readPages(spl, sb, sids[at:min(n, at+group)], words)
			full <- part{at, rows, err}
			if err != nil {
				return
			}
		}
	}()
	var werr error
	for pt := range full {
		if werr != nil {
			continue
		}
		if werr = pt.err; werr != nil {
			continue
		}
		ids := dids[pt.at : pt.at+len(pt.rows)/words]
		for j := 0; j < len(ids) && werr == nil; {
			r := 1
			for j+r < len(ids) && ids[j+r] == ids[j]+uint32(r) {
				r++
			}
			werr = db.WriteAt(int(ids[j])*words*4, f32b(pt.rows[j*words:(j+r)*words]))
			j += r
		}
	}
	return "staged", werr
}
