package gpu

import (
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strings"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// This file is the router: which device gets a block, in what order they are
// asked, and what a change of device costs. It only places; it computes
// nothing. A block is still the unit and the device still declines per block;
// there are simply more devices to offer a block to before the host keeps it.

// order ranks devices fastest first, by the same probe() choose() uses. The
// enumeration order is not good enough: a block placed on the slow device while
// the fast one had room is a loss no later decision undoes, and which backend
// enumerates the faster card first varies by machine. probe times one
// representative decode matvec per device, a few milliseconds each.
//
// TuneOff keeps the given order, for tests that want a deterministic placement
// (and for fakeTier, whose instant answers would order it by noise).
func order(devs []backend.Device, kb knobs) []backend.Device {
	if len(devs) < 2 || kb.tune == TuneOff {
		return devs
	}
	kb.store.Measure(nil, devs, kb.tune == TuneForce)
	_, rates := probe(devs, kb.store)
	idx := make([]int, len(devs))
	for i := range idx {
		idx[i] = i
	}
	// Stable, so devices that time the same -- or that both failed to time at
	// all, which is rates 0 -- keep enumeration order rather than swapping run
	// to run.
	sort.SliceStable(idx, func(a, b int) bool { return rates[idx[a]] > rates[idx[b]] })
	out := make([]backend.Device, len(devs))
	for i, j := range idx {
		out[i] = devs[j]
	}
	if kb.verbose {
		for i, j := range idx {
			fmt.Fprintf(os.Stderr, "jitllm: order %d %-6s %-40s %8.1f Gmac/s\n",
				i, devs[j].API(), devs[j].Name(), rates[j])
		}
	}
	return out
}

// Name is every device in the tier, fastest first.
func (g *GPU) Name() string {
	names := make([]string, 0, len(g.devs))
	for _, d := range g.devs {
		names = append(names, d.dev.Name()+" ["+d.dev.API()+"]")
	}
	return strings.Join(names, " + ")
}

// Bytes is how much device memory the resident weights occupy, over every
// device. Pools() is what says whether two of those numbers are the same bytes.
func (g *GPU) Bytes() uint64 {
	var n uint64
	for _, d := range g.devs {
		n += d.Bytes()
	}
	return n
}

// Err reports the last reason a device operation declined, for diagnostics.
func (g *GPU) Err() string { return g.errOf(&g.rows) }

// errOf is Err for the rows call c: its own reason first.
func (g *GPU) errOf(c *rowsCall) string {
	g.mu.Lock()
	e := c.err
	g.mu.Unlock()
	if e != "" {
		return e
	}
	return g.Stats().LastErr
}

// resetRecSteps zeroes every device's count at the head of a rows call, as
// layersCall does for its own: a step refused before it ran must read zero,
// not the count of whatever call came before it, or a caller deciding whether
// the rows may run again (the server's step loop) would refuse a sound retry.
func (g *GPU) resetRecSteps(sid uint64) {
	for i := 0; ; i++ {
		d := g.dev(i)
		if d == nil {
			return
		}
		d.setRecSteps(sid, 0)
	}
}

// dev is device i, or nil past the last: a walk over the devices that takes
// g.mu per step instead of copying the list, which allocated on every call.
func (g *GPU) dev(i int) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	if i >= len(g.devs) {
		return nil
	}
	return g.devs[i]
}

// RecSteps is how many linear blocks advanced across every device during the
// last Layers or rows call made on the GPU itself (session 0). An instance steps on
// a session of its own and counts there: ask the instance
// (engine.Instance.RecurrenceAdvanced), never this. See devTier.recSteps.
func (g *GPU) RecSteps() int {
	return g.recStepsOf(0)
}

// recStepsOf is RecSteps for session sid: the count is per session, as the
// call it counts is.
func (g *GPU) recStepsOf(sid uint64) int {
	n := 0
	for i := 0; ; i++ {
		d := g.dev(i)
		if d == nil {
			return n
		}
		n += d.recStepsOf(sid)
	}
}

// SetActWindow tells every device which activation amax window this session
// uses, so its host-side quantize matches the CPU tier's byte for byte.
func (g *GPU) SetActWindow(w int) {
	for _, d := range g.devs {
		d.SetActWindow(w)
	}
}

// Close closes every device. A tier whose second device failed to open never
// reaches here; New closes the whole list itself.
func (g *GPU) Close() {
	// A sibling borrows these devices: it lets go of what it placed on them
	// before they close.
	g.ownMu.Lock()
	sibs := g.sibs
	g.sibs = nil
	g.ownMu.Unlock()
	for _, s := range sibs {
		s.Close()
	}
	g.stopWatch()
	g.settle()
	for _, d := range g.devs {
		d.keepMissRates()
		d.pool.leave(d.devShared)
	}
	for _, d := range g.devs {
		d.Close()
	}
	// The arena last: releasing it unmaps the host memory the device buffers
	// were uploaded from, and a queued transfer out of those pages would fault
	// inside the driver. Closing the devices first drains them.
	g.Config.arena.Close()
}

// SetArena sets what the packed arena may retain, in host bytes. Zero, the
// default, retains nothing and every pack is transient. Above zero a block's
// packed bytes outlive the device buffer they were uploaded into, so paging it
// back in is a DMA instead of a repack. Lowering the limit stops growth and does
// not evict, because an entry that is out is a pointer someone holds.
func (g *GPU) SetArena(bytes uint64) { g.Config.arena.SetLimit(bytes) }

// DropArena gives back the host memory holding blocks [lo, hi) in the device
// layout, and returns the bytes freed.
//
// A unified device imports these pages rather than copying them, so unmapping
// them under a resident block would leave its launches reading unmapped memory
// (a fault inside the driver, far from the cause). So a block resident anywhere
// with wrapped weights is paged out first, the same demotion a budget cut makes:
// it keeps its owner and KV history and the next token repacks it.
//
// ReleaseLayers deliberately does not drop the pack: that would turn the next
// page-in into a repack.
func (g *GPU) DropArena(lo, hi int) uint64 {
	var freed uint64
	for li := lo; li < hi; li++ {
		for _, d := range g.devs {
			d.dropImported(li)
		}
		freed += g.Config.arena.Release(li)
	}
	return freed
}

// ArenaStats is what the packed arena has done. Unlike Stats it is not summed
// per device: devices share the arena's entries, and a per-device count would
// count one pack twice.
func (g *GPU) ArenaStats() ArenaStats { return g.Config.arena.Stats() }

// DropStage frees every pack that has not been uploaded, on every device.
func (g *GPU) DropStage() {
	for _, d := range g.devs {
		d.DropStage()
	}
}

// Reserve sizes the per-call scratch on every device (each card needs its own
// staging buffers; a few MiB buys never growing one on the serving path).
//
// False means at least one device could not reserve. That device still works
// through its lazy grow paths, so the caller has nothing to do about it.
func (g *GPU) Reserve(maxRows, maxK int) bool {
	ok := len(g.devs) > 0
	for _, d := range g.devs {
		ok = d.Reserve(maxRows, maxK) && ok
	}
	return ok
}

// PrewarmLayer packs a whole block off the main loop, for the device that would
// be asked for it first.
//
// It guesses, and a wrong guess costs host memory rather than correctness: the
// pack is filed under the device that will upload it, so if that device
// declines when PrepLayer arrives the block is packed again. DropStage frees
// the loser.
func (g *GPU) PrewarmLayer(li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	if g.foreign(p.Model) || len(g.devs) == 0 {
		return false
	}
	return g.firstFor(li).PrewarmLayer(li, p, w)
}

// firstFor is the device block li is offered to first.
func (g *GPU) firstFor(li int) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.devs[g.from(0, li)]
}

// from is the first device block li is offered to for session sid: the one
// holding the highest block below li, where the run of blocks it ends was
// placed, so a device's blocks stay one contiguous run; the first device
// where none is placed. Callers hold g.mu.
func (g *GPU) from(sid uint64, li int) int {
	for j := li - 1; j >= 0; j-- {
		if d := g.at(sid, j); d != nil {
			return max(slices.Index(g.devs, d), 0)
		}
	}
	return 0
}

// PrepLayer is prepLayer for the zero session: a caller that never attached.
func (g *GPU) PrepLayer(li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	return g.prepLayer(0, li, p, w)
}

// placeAt is where prepLayer offers a block: devices [start, end), o the
// one already holding it, old the one a spill leaves (shared when another
// session keeps it there), first when the block prices the plan, paged when
// its experts page.
type placeAt struct {
	start, end           int
	o, old               *devTier
	shared, first, paged bool
}

// placeFrom is prepLayer's devices for block li of session sid.
func (g *GPU) placeFrom(sid uint64, li int, p *nn.LayerPlan, w *nn.LayerWeights) placeAt {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.lockFault("place")
	// A block already on a device is offered there first. The weights are the
	// tier's, not the instance's, so a second instance re-offers blocks the first
	// placed; starting past them would upload duplicates onto the tail card
	// until it filled.
	start, end := g.from(sid, li), len(g.devs)
	o := g.at(sid, li)
	if o != nil {
		// Only there: the session's history for this block goes where its
		// route says. A session o has no room for runs the block on the host;
		// a copy on another card is a placement that names it (prepLayerOn).
		start = slices.Index(g.devs, o)
		end = start + 1
	}
	// A spill's mark lasts until a later device takes the block, the block
	// goes home (ReleaseLayers) or its session offers another block: the
	// model can offer one block twice in an attempt (a mixture's streamed
	// retry), and a mark the first refusal cleared sent the second back onto
	// the card it was leaving -- which the model read as a spill, and
	// relocateUntil spun on it. The mark is the session's that armed it:
	// another session's offer of the block shares it where it is. Nor does
	// an offer that carries no weights follow it (a held block's plan-only
	// offer, made once the spill is over): on a device that does not hold
	// the block it places a block of nothing, which the composer refuses.
	old := g.spillFrom
	switch {
	case old == nil || g.spillSid != sid:
		old = nil
	case g.spillLi == li && carriesWeights(w):
		start, end = slices.Index(g.devs, old)+1, len(g.devs)
	default:
		old = nil
		g.spillFrom = nil
	}
	if o == nil && old == nil && li < len(g.share) && g.share[li] > start {
		start = g.share[li]
	}
	if o == nil && old == nil {
		if i := slices.Index(g.devs, g.left[sid][li]); i >= 0 && i < start {
			start = i
		}
	}
	shared := old != nil && old.sharesBeyond(li, sid)
	// Priced on the second block, not the first: the first block admitted to a
	// device also pays one-time charges (the unpack staging buffer), which
	// overstates the per-block cost and spreads the plan over a device too
	// many. The first two blocks land on the first device under any plan.
	first := g.planN > 1 && g.share == nil && len(g.own) == 1
	// A streamed plan is priced on the first streamed block after the one it
	// measures from, not on a dense lead resident whole: Kimi-K3's block 0
	// priced every base at its own size and the plan fell back to fill-first.
	paged := g.pagesExperts(p)
	g.spreadAll = g.spreadAll || paged && p.PageExperts && g.SpacePages == 0
	if g.spreadAll && g.planN > 1 && !g.streamPlanned {
		first = paged && g.streamSeen > 0
		if paged {
			g.streamSeen++
		}
		if first {
			g.share, g.streamPlanned = nil, true
		}
	}
	return placeAt{start: start, end: end, o: o, old: old, shared: shared, first: first, paged: paged}
}

// prepLayer offers block li to each device in turn and takes the first that
// accepts.
//
// A device's blocks form one contiguous run. The residual never returns to the
// host inside a submission, but two devices cannot pass it between them, so
// every change of device costs a readback and an upload. Contiguous
// runs cost at most (devices - 1) crossings for the whole model; scattering
// blocks would cost more than a second card gives back.
//
// The offer starts at the device holding the block below (from): a device
// that declined is past the run and not asked again, and a release that
// frees a device's blocks starts the next offer there again.
//
// Two passes: the first asks every device whether the block fits, the second,
// only when none has room, lets one of them page. The other order would have
// the fastest card page the whole model through two slots while the next card
// sat empty: the same tokens at a much worse rate.
func (g *GPU) prepLayer(sid uint64, li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	g.settle()
	// A refusal for room says so (nn.FailRoom): the caller may offer the
	// block again once room comes back.
	g.resetCause(sid, true)
	done, ok := g.admit(p.Model, fmt.Sprintf("block %d", li))
	if !ok {
		return false
	}
	defer done()
	at := g.placeFrom(sid, li, p, w)
	for _, mayPage := range [2]bool{false, true} {
		// A mixture block's pages are its base and its experts': no card
		// pages it whole, which reads every expert again where its pages
		// read only the selected ones. Its placement pages its experts
		// (LayerPlan.PageExperts) or marks it streamed whole (Stream).
		if mayPage && !at.paged && g.mixturePages(li, p) {
			return false
		}
		for i := at.start; i < at.end; i++ {
			d := g.devs[i]
			before := d.usedNow()
			made, err := g.copiesFor(sid, d, li, p)
			if err != nil {
				d.refuse(err.Error())
				continue
			}
			if !d.prepLayer(sid, li, p, w, mayPage) {
				g.dropCopies(sid, d, made)
				continue
			}
			g.placed(sid, li, i, d, p, at, before)
			g.noteCopies(sid)
			switch {
			case at.shared:
				g.leaveCopy(sid, li, at.old)
			case at.old != nil:
				at.old.ReleaseLayers(li, li+1)
			}
			// The block that priced the plan was placed before the plan
			// existed; it moves to the device the plan gives it.
			if at.first {
				if to := g.plannedFor(li, i); to >= 0 {
					g.moveLayer(sid, g.devs[to], li, p, w)
				}
			}
			return true
		}
	}
	return false
}

// placed routes block li of session sid to d, the tier's i-th device, which
// took it; a block that prices the plan (at.first) prices it from what d
// used before it (before).
func (g *GPU) placed(sid uint64, li, i int, d *devTier, p *nn.LayerPlan, at placeAt, before uint64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.routeTo(sid, li, at.o, d, at.old != nil && !at.shared)
	g.geo[li] = geoOf(p)
	g.split = g.split || p.MixedGeom
	if at.old != nil {
		g.spillFrom = nil
	}
	if at.first {
		g.priceFrom(d, i, before)
	}
}

// priceFrom prices the plan on the block d, the tier's i-th device, took
// past the bytes it used before. Callers hold g.mu.
func (g *GPU) priceFrom(d *devTier, i int, before uint64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	per := d.used - before
	// The first block also paid the device's fixed costs (the scratch, the
	// session's seat); every device a plan uses pays them once.
	var fixed uint64
	if base := g.planBase[i]; before > base+per && !g.streamPlanned {
		fixed = before - base - per
	}
	g.planShares(per, fixed)
}

// plannedFor is the device the plan gives block li, which the tier's i-th
// device took before the plan existed; -1 when it stays.
func (g *GPU) plannedFor(li, i int) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if li < len(g.share) && g.share[li] != i {
		return g.share[li]
	}
	return -1
}

// plannedRuns is nn.RunPlacer's PlannedRuns for session sid: blocks [lo, hi)
// cut by the device the plan steers each to (share), every block below lo
// that the session runs on a device on its planned one, no spill armed and
// no plan still to price. nil where any of that fails or one device takes
// them all.
func (g *GPU) plannedRuns(sid uint64, lo, hi int) [][2]int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(g.devs) < 2 || lo < 0 || hi > len(g.share) || lo >= hi || g.spillFrom != nil || g.spreadAll && !g.streamPlanned {
		return nil
	}
	for j := range lo {
		if d := g.at(sid, j); d != nil && d != g.devs[g.share[j]] {
			return nil
		}
	}
	var runs [][2]int
	seen := map[int]bool{}
	for li := lo; li < hi; li++ {
		if n := len(runs); n > 0 && g.share[runs[n-1][0]] == g.share[li] {
			runs[n-1][1] = li + 1
			continue
		}
		if seen[g.share[li]] {
			return nil
		}
		seen[g.share[li]] = true
		runs = append(runs, [2]int{li, li + 1})
	}
	if len(runs) < 2 {
		return nil
	}
	return runs
}

// beginRuns is BeginRuns' admission: the tier admits model once for every
// offer of the runs, which hold it until EndRuns, and each card measures
// its links now, before the runs' uploads share them.
func (g *GPU) beginRuns(model uint64) (func(), bool) {
	g.settle()
	done, ok := g.admit(model, "a placement's runs")
	if !ok {
		return nil, false
	}
	ds := g.devices()
	for _, d := range ds {
		d.knowLinks()
	}
	return done, true
}

// prepPlanned is prepLayer for an offer of a run (nn.RunPlacer): block li
// offered to the device the plan steers it to and no other, beside the
// other runs' offers to their own devices. It declines, for the caller to
// offer the block again one at a time, where the plan would change under it
// (a block that would turn the plan streamed), where the session already
// runs the block, and where the block reads another block's history, whose
// copies follow where that block lands.
func (g *GPU) prepPlanned(sid uint64, li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	for _, src := range readsOf(nil, li, p.Graph) {
		if src < li {
			return false
		}
	}
	d := g.plannedOn(sid, li, p)
	if d == nil {
		return false
	}
	d.cause.Store(0)
	if ds := d.sessFor(sid); ds != nil {
		ds.sessCause.Store(0)
	}
	if !d.prepLayer(sid, li, p, w, false) {
		return false
	}
	g.routePlaced(sid, li, nil, d, false, p)
	return true
}

// plannedOn is the device the plan puts block li on for session sid, nil
// where the plan does not place it, for a caller not holding g.mu.
func (g *GPU) plannedOn(sid uint64, li int, p *nn.LayerPlan) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	if li < len(g.share) && g.at(sid, li) == nil && g.spillFrom == nil && !(g.spreadAll && !g.streamPlanned) &&
		!(g.pagesExperts(p) && p.PageExperts && g.SpacePages == 0 && !g.spreadAll) {
		return g.devs[g.share[li]]
	}
	return nil
}

// routePlaced routes session sid's block li, placed on d by plan p, there
// (routeTo), for a caller not holding g.mu.
func (g *GPU) routePlaced(sid uint64, li int, old, d *devTier, own bool, p *nn.LayerPlan) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.routeTo(sid, li, old, d, own)
	g.geo[li] = geoOf(p)
	g.split = g.split || p.MixedGeom
}

// carriesWeights says offer w brings the block's weights, or the device
// binds them (nn.LayerWeights.Bind): an offer a device that does not hold
// the block can place it from.
func carriesWeights(w *nn.LayerWeights) bool {
	return w != nil && (w.Bind != nil || len(w.Mats) > 0)
}

// deviceAt is at for a caller not holding g.mu.
func (g *GPU) deviceAt(sid uint64, li int) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.at(sid, li)
}

// headFor is headOf for a caller not holding g.mu.
func (g *GPU) headFor(sid uint64) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.headOf(sid)
}

// at is the device session sid runs block li on: its own route's, where it
// moved its copy to another card than the block's (route), else the block's.
// Callers hold g.mu.
func (g *GPU) at(sid uint64, li int) *devTier {
	if d := g.route[sid][li]; d != nil {
		return d
	}
	return g.own[li]
}

// headOf is the device holding the projection session sid runs: its own
// route's, where it moved its head while another session's stayed, else the
// tier's. Callers hold g.mu.
func (g *GPU) headOf(sid uint64) *devTier {
	if d := g.headRoute[sid]; d != nil {
		return d
	}
	return g.head
}

// headShared reports whether a session other than sid runs the projection on
// d. Callers hold g.mu.
func (g *GPU) headShared(sid uint64, d *devTier) bool {
	for o := range g.headUsers {
		if o != sid && g.headOf(o) == d {
			return true
		}
	}
	return false
}

// headRouted reports whether a session's own route runs the projection on d.
// Callers hold g.mu.
func (g *GPU) headRouted(d *devTier) bool {
	for _, r := range g.headRoute {
		if r == d {
			return true
		}
	}
	return false
}

// takeHead is useHead for a caller not holding g.mu.
func (g *GPU) takeHead(sid uint64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.useHead(sid)
}

// useHead records session sid as one the projection serves. Callers hold
// g.mu.
func (g *GPU) useHead(sid uint64) {
	if g.headUsers == nil {
		g.headUsers = map[uint64]bool{}
	}
	g.headUsers[sid] = true
}

// routeHead makes d the device session sid runs the projection on, src the
// one it ran it on. Where no other session runs src's, the tier's projection
// moves; otherwise the session takes a route of its own, src's staying for
// the sessions on it. Callers hold g.mu.
func (g *GPU) routeHead(sid uint64, src, d *devTier) {
	g.useHead(sid)
	if g.head == nil || g.head == d || src == g.head && !g.headShared(sid, src) {
		g.head = d
		for o, r := range g.headRoute {
			if r == d || o == sid {
				delete(g.headRoute, o)
			}
		}
		return
	}
	if g.headRoute == nil {
		g.headRoute = map[uint64]*devTier{}
	}
	g.headRoute[sid] = d
}

// routeTo makes d the device session sid runs block li on, src the one it
// ran it on before (nil for none). Where src's copy went with the move
// (moved) and was the block's own, the block moves; otherwise the session
// takes a route of its own, the block's copy staying for the sessions on it.
// Callers hold g.mu.
func (g *GPU) routeTo(sid uint64, li int, src, d *devTier, moved bool) {
	delete(g.left[sid], li)
	if o := g.own[li]; o == nil || o == d || moved && o == src {
		g.own[li] = d
		delete(g.route[sid], li)
		return
	}
	if g.route == nil {
		g.route = map[uint64]map[int]*devTier{}
	}
	r := g.route[sid]
	if r == nil {
		r = map[int]*devTier{}
		g.route[sid] = r
	}
	r[li] = d
}

// dropCopy forgets block li on d, which no longer holds it: a session's
// route there goes, and where it was the block's own copy, a copy another
// session runs on is the block's now. Callers hold g.mu.
func (g *GPU) dropCopy(li int, d *devTier) {
	var next *devTier
	for sid, r := range g.route {
		switch e := r[li]; {
		case e == d:
			delete(r, li)
		case e != nil && next == nil:
			next = e
		}
		if len(r) == 0 {
			delete(g.route, sid)
		}
	}
	if g.own[li] != d {
		return
	}
	if next == nil {
		delete(g.own, li)
		return
	}
	g.own[li] = next
	for sid, r := range g.route {
		if r[li] == next {
			delete(r, li)
		}
		if len(r) == 0 {
			delete(g.route, sid)
		}
	}
}

// leaveCopy lets session sid's history on d's copy of block li go, and the
// copy with it where no other session's history is left there.
func (g *GPU) leaveCopy(sid uint64, li int, d *devTier) {
	if len(d.leaveLayers(sid, li, li+1, true, nil)) == 0 {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.dropCopy(li, d)
}

// dropRoutes forgets session sid's routes once Detach has taken its history:
// a copy it alone ran on goes.
func (g *GPU) dropRoutes(sid uint64) {
	free, heads := g.forgetRoutes(sid)
	for _, f := range free {
		f.d.ReleaseLayers(f.li, f.li+1)
	}
	for _, d := range heads {
		d.dropHead()
	}
}

// forgetRoutes is dropRoutes' forgetting under g.mu: the copies and the
// projections no session runs any more, to free.
func (g *GPU) forgetRoutes(sid uint64) (free []retiree, heads []*devTier) {
	g.mu.Lock()
	defer g.mu.Unlock()
	r := g.route[sid]
	delete(g.route, sid)
	delete(g.refused, sid)
	delete(g.left, sid)
	delete(g.taken, sid)
	for li, d := range r {
		if g.own[li] != d && !g.routed(li, d) {
			free = append(free, retiree{d, li})
		}
	}
	return free, g.leaveHead(sid)
}

// leaveHead forgets session sid's use of the projection: its own route's
// copy goes where no other session runs it, and where no session is left on
// the tier's projection while a route runs another, that route's is the
// tier's and the tier's goes. The copies to free are returned; a device
// keeps one while it holds a block (devTier.dropHead). Callers hold g.mu.
func (g *GPU) leaveHead(sid uint64) []*devTier {
	var heads []*devTier
	own := g.headRoute[sid]
	delete(g.headRoute, sid)
	delete(g.headUsers, sid)
	if own != nil && own != g.head && !g.headRouted(own) {
		heads = append(heads, own)
	}
	if g.head == nil || g.headShared(sid, g.head) {
		return heads
	}
	var next *devTier
	for _, r := range g.headRoute {
		next = r
		break
	}
	if next == nil {
		return heads
	}
	heads = append(heads, g.head)
	g.head = next
	for o, r := range g.headRoute {
		if r == next {
			delete(g.headRoute, o)
		}
	}
	return heads
}

// routed reports whether a session's route sends block li to d. Callers
// hold g.mu.
func (g *GPU) routed(li int, d *devTier) bool {
	for _, r := range g.route {
		if r[li] == d {
			return true
		}
	}
	return false
}

// HoldsBlock reports that block li is placed on a device, where offering it
// again shares the weights already there (nn.BlockHolder).
func (g *GPU) HoldsBlock(li int) bool { return g.holdsBlock(0, li) }

// holdsBlock is HoldsBlock on the device session sid runs block li on.
func (g *GPU) holdsBlock(sid uint64, li int) bool {
	d := g.deviceAt(sid, li)
	if d == nil {
		return false
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	l := d.layers[li]
	return l != nil && l.ok
}

// PlanBlocks tells the router how many blocks a placement is about to offer,
// so that a model which fits across the devices is spread over them in
// proportion to their budgets instead of filling the first device to its last
// megabyte. Without a plan (or when the model does not fit) placement is
// fill-first. A full card has no room for the batched prefill scratch, which
// is allocated at the first prompt and is not in the budget; without it every
// batched matvec is refused and the prompt runs row by row.
//
// The per-block cost is measured on an admitted block (what that device
// actually charged) and assumed for the rest; a device that refuses a block it
// was given still passes it on, so a model whose blocks differ in size
// degrades to fill-first rather than failing.
//
// It answers whether some device could hold the output projection and the
// input rows' tables beside it (head) with none of the placement's blocks on
// it: where none could, no block given up makes its room. The answer is the
// caller's to keep, since the plan is the tier's and the next placement, of
// another model or instance, replaces it.
func (g *GPU) PlanBlocks(n int, history, head uint64) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.planN, g.share, g.planHist, g.planHead = n, nil, history, head
	g.headDue = head > 0 && g.head == nil
	g.spreadAll = g.StreamExperts && g.SpacePages == 0
	g.streamPlanned, g.streamSeen = false, 0
	if g.Config.FillFirst {
		g.planN = 0
	}
	g.planBase = g.planBase[:0]
	fits := head == 0
	for _, d := range g.devs {
		d.mu.Lock()
		g.planBase = append(g.planBase, d.used)
		fits = fits || d.limit > d.used && d.limit-d.used >= head
		d.mu.Unlock()
	}
	return fits
}

// freeBytes is the room d's limit leaves past what it holds, for a caller
// not holding d.mu.
func (d *devTier) freeBytes() uint64 {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.limit > d.used {
		return d.limit - d.used
	}
	return 0
}

// PlanPages is nn.PagePlanner: whether the devices hold every block of
// blocks whole, each with its share of the plan's history, the blocks in
// one contiguous run per device as the offers place them, and the head on
// any device with room after them. Nothing is reserved: a placement it
// passes that a device then refuses is placed by rate after its offers.
// Where they do not, the plan spreads the blocks over every device, whose
// spaces take what the bases leave.
func (g *GPU) PlanPages(blocks []uint64) (fits bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(blocks) == 0 || len(g.devs) == 0 {
		return true
	}
	defer func() { g.spreadAll = g.spreadAll || !fits && g.SpacePages == 0 }()
	hist := g.planHist / uint64(len(blocks))
	free := make([]uint64, len(g.devs))
	for i, d := range g.devs {
		free[i] = d.freeBytes()
	}
	i := 0
	for _, b := range blocks {
		for i < len(free) && free[i] < b+hist {
			i++
		}
		if i == len(free) {
			return false
		}
		free[i] -= b + hist
	}
	return slices.Max(free) >= g.planHead
}

// planShares turns PlanBlocks' count and one block's measured cost into the
// device each block is steered to. per is one block's charge and fixed what
// a device pays once (scratch, the session's seat). Callers hold g.mu.
func (g *GPU) planShares(per, fixed uint64) {
	// Over the fewest devices that hold it, not all of them: every device a
	// placement touches is one more crossing of the residual a token, and a
	// measured three-way spread lost to two cards that hold the model. What
	// they must hold is the blocks AND what runs on them: each device's fixed
	// cost, the history the context will take and the output projection
	// (planHist, planHead). Counting the weights alone left a device at its
	// budget, so a long prompt evicted its own history and went a row at a
	// time.
	avail := func(i int) uint64 {
		if l, b := g.devs[i].limit, g.planBase[i]; l > b {
			return l - b
		}
		return 0
	}
	// A tenth of what the chosen devices have past their fixed costs is left
	// over, because a pool grows in steps and a scratch grows past its
	// reservation (a width it did not reserve, a deeper plan). With the need
	// met exactly (43.38 GiB of 43.38 on that 70B) the third card still
	// filled. The batched prefill scratch was that slack's largest part until
	// it was reserved at placement and priced in fixed (scratch.go), so the
	// tenth is not taken of fixed: priced bytes need no margin. Measure the
	// tenth again before narrowing it.
	need := func(k int) uint64 { return per*uint64(g.planN) + fixed*uint64(k) + g.planHist + g.planHead }
	fits := func(sum uint64, k int) bool {
		f := fixed * uint64(k)
		return sum >= f && sum-(sum-f)/10 >= need(k)
	}
	var sum uint64
	k := 0
	for k < len(g.devs) {
		sum += avail(k)
		k++
		// Streamed blocks spread over every device: what the bases leave is
		// their expert page space (makeSpace), and a card left empty is
		// space nobody uses -- fill-first packed Kimi-K3's 93 bases onto six
		// of eight V100s, and only the seven blocks on the sixth got a cache.
		if fits(sum, k) && !g.spreadAll {
			break
		}
	}
	if per == 0 || sum < need(k) {
		return // does not fit: fill-first
	}
	// The projection is one allocation, held whole on the last device the
	// plan takes that has room for it (the tail PrepHead asks first); the
	// blocks share what is left.
	at := -1
	for i := k - 1; i >= 0 && g.planHead > 0; i-- {
		if avail(i) >= g.planHead+fixed {
			at = i
			break
		}
	}
	left := func(i int) uint64 {
		if i == at {
			return avail(i) - g.planHead
		}
		return avail(i)
	}
	if at >= 0 {
		sum -= g.planHead
	}
	g.share = make([]int, g.planN)
	var acc, held uint64
	dev := 0
	for li := range g.share {
		// Block li goes to the device whose cumulative budget share covers
		// the middle of the block, so the split lands in proportion -- but
		// never onto a device without room for it, which would refuse it:
		// past a full one, and not on to one the projection leaves too
		// little.
		mid := (2*uint64(li) + 1) * sum / uint64(2*g.planN)
		for dev < k-1 && (held+per+fixed > left(dev) || mid >= acc+left(dev) && per+fixed <= left(dev+1)) {
			acc += left(dev)
			dev++
			held = 0
		}
		g.share[li] = dev
		held += per
	}
}

// SpillAfter arms the next PrepLayer of block li to place it on a device after
// the one holding it, and reports whether there is one. When a later device
// takes it the old copy is freed, or kept for the other sessions running it
// there; when none does, nothing has changed.
//
// It is how a full card grows its KV history without demoting the model:
// moving the first card's highest block onto the next shifts the seam and keeps
// both runs contiguous, so it costs no crossing.
func (g *GPU) SpillAfter(li int) bool { return g.spillAfter(li, 0) }

// spillAfter is SpillAfter for session sid. A block another session runs
// stays where it is for that session: sid takes a copy on the later device
// (prepLayer), as a move by name does (prepLayerOn).
func (g *GPU) spillAfter(li int, sid uint64) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	o := g.at(sid, li)
	if o == nil || slices.Index(g.devs, o) == len(g.devs)-1 {
		return false
	}
	g.spillFrom, g.spillLi, g.spillSid = o, li, sid
	return true
}

// Stream marks block li's weights as streaming through a device's slots
// rather than staying resident, before it is offered (PrepLayer): a streamed
// block that does not fit is admitted by paging other streamed blocks out,
// where one that is not is declined and runs on the host. The mark goes to
// every device, since which one takes the block is decided at the offer.
// Off, a streamed block becomes resident where it is when it next fits and is
// no longer a victim. It reports whether any device is attached.
func (g *GPU) Stream(li int, on bool) bool {
	for _, d := range g.devs {
		d.markStream(li, on)
	}
	return len(g.devs) > 0
}

// StreamOn is Stream on the named device alone: a block offered by name is
// decided there, and another device's mark for the block is another
// placement's -- one card under two backends, an instance streaming every
// block through the first device and another holding them resident on the
// second, had the second's placement clear the first's marks, and the
// first's blocks stopped being victims of its own streamed page-ins.
func (g *GPU) StreamOn(name string, li int, on bool) error {
	d, err := g.device(name)
	if err != nil {
		return err
	}
	d.markStream(li, on)
	return nil
}

// markStream sets or clears block li's stream mark on this device.
func (g *devTier) markStream(li int, on bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stream == nil {
		g.stream = map[int]bool{}
	}
	if on {
		g.stream[li] = true
	} else {
		delete(g.stream, li)
	}
}

// declineFacts is what DeclineSize reads of d for block li of total
// bytes, for a caller not holding d.mu: whether d streams its experts, its
// limit, and whether it is known to have no room for the block.
func (d *devTier) declineFacts(li int, total uint64) (streams bool, lim uint64, known bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	holds := d.layers[li] != nil
	return d.StreamExperts || d.stream[li], d.limit, !holds && d.knownNoRoom(total)
}

// DeclineSize refuses a block whose resident bytes exceed every device's
// whole budget, so placement does not read gigabytes to be told so by
// PrepLayer. A device that streams the block (Config.StreamExperts, or the
// block marked by Stream) keeps neither the bank resident nor necessarily the
// block, so it never refuses here; PrepLayer stays the real decision. A
// caller paging the block's experts names its base as total.
func (g *GPU) DeclineSize(li int, total, bank uint64) string {
	var widest uint64
	held := false
	for _, d := range g.devs {
		streams, lim, known := d.declineFacts(li, total)
		if streams || total <= lim && !known {
			return ""
		}
		widest = max(widest, lim)
		if known && total <= lim {
			held = true
		}
	}
	if len(g.devs) == 0 {
		return ""
	}
	if held {
		return fmt.Sprintf("the card has no room for a block this size beside the blocks placed (budget %.2f GiB; "+
			"a refusal for room stands and nothing has been given back since), so its weights were not read, "+
			"and it runs on the host (a placement that streams it -- model.Place.Stream, -placement N=DEV~ -- "+
			"swaps it through the device instead)", float64(widest)/(1<<30))
	}
	// No block index or byte count in the text: placement groups identical
	// reasons, and ninety-two lines that differ by a number say one thing.
	// A block with no routed bank has nothing to stream, so its reason names
	// neither experts nor a streaming placement.
	if bank == 0 {
		return fmt.Sprintf("the block is above every device's whole budget (the largest %.2f GiB), "+
			"so it runs on the host", float64(widest)/(1<<30))
	}
	return fmt.Sprintf("the block with its routed experts is above every device's whole budget "+
		"(the largest %.2f GiB), so it runs on the host unread by the device "+
		"(a placement that streams it -- JITLLM_GPU_STREAM, -placement N=DEV~ -- puts it on a card)",
		float64(widest)/(1<<30))
}

// pagesExperts says block li is placed with its experts' pages apart from
// its base: its placement says so, or the tier pages every mixture's
// (Config.StreamExperts).
func (g *GPU) pagesExperts(p *nn.LayerPlan) bool {
	return (p.PageExperts || g.StreamExperts) && p.NExpert > p.NExpertUsed && p.NExpertUsed >= 1
}

// mixturePages says block li is a mixture whose experts are pages of their
// own, which no card pages whole: not marked streamed whole by a placement
// (Stream).
func (g *GPU) mixturePages(li int, p *nn.LayerPlan) bool {
	if len(g.devs) == 0 || p.NExpert <= p.NExpertUsed || p.NExpertUsed < 1 {
		return false
	}
	d := g.devs[0]
	d.mu.Lock()
	defer d.mu.Unlock()
	return !d.stream[li]
}

// endPlacement closes a placement on every card: its streams warmed into
// the host's frames, and its expert page space sized (sizeSpace). A card
// whose space waits for a head the placement has yet to place leaves it at
// the seed its blocks were formed over: the head is read every token, an
// expert page at its selection rate, so it takes its room first and the
// space is sized from what it leaves (respace, after PrepHead or at
// SizeSpaces).
func (g *GPU) endPlacement() {
	g.mu.Lock()
	due := g.headDue
	g.headDue = false
	g.mu.Unlock()
	for _, d := range g.devs {
		d.trimFrames()
	}
	if !g.NoStreamWarm {
		for _, d := range g.devs {
			d.warmStreams(true)
		}
	}
	for _, d := range g.devs {
		d.endSizing(due)
	}
}

// endSizing is endPlacement's sizing of d's page space, for a caller not
// holding d.mu.
func (d *devTier) endSizing(due bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.lockFault("space")
	d.unseeded = false
	if !due || !d.spaceDue() {
		d.sizeSpace()
	}
}

// spaceDue reports whether the card's page space is still to be sized: the
// seed its blocks were formed over (spaceAtOffer), or none where blocks
// that page their experts wait on their plain banks. Callers hold g.mu.
func (g *devTier) spaceDue() bool {
	if g.SpacePages < 0 {
		return false
	}
	if g.space != nil && g.space.seed {
		return true
	}
	return len(g.uncachedStreams()) > 0
}

// sizeSpace closes a placement on the card: what it charges past its
// blocks and head comes first -- the prompt widths' scratch and the forms
// its walk makes (prewarmPromptWidths) -- and the page space takes what
// they leave beside the room spaceRoom keeps (makeSpace). Its blocks'
// forms were composed over the space at their offers and do not depend on
// its slots (spaceClass.formed): a block that joins here, never formed over
// a space, forms over it after. It returns why a block it left on its
// plain bank has no forms there, "" where every block has them. Callers
// hold g.mu.
func (g *devTier) sizeSpace() (roomless string) {
	g.prewarmPromptWidths()
	if !g.spaceDue() {
		return ""
	}
	fresh := len(g.uncachedStreams()) > 0
	roomless = g.makeSpace(g.spaceRoom())
	if fresh && g.space != nil {
		g.prewarmComposed()
	}
	g.formRowWalks()
	g.fillSpaceFromUses()
	return roomless
}

// spaceRoom is the room the card's page space leaves beside it for what
// arrives after placement: a recurrent seat for the next session to attach
// where every slot of the pools is held (Config.Sessions' free seats are
// held already, reserved), and the next growth of each history pool the
// card holds -- a prompt chunk's pages, or as many as it holds when that
// is more, since a pool doubles as it grows (growKVLayer) -- up to the
// context's pages. The history a context may reach is not held: it is
// paged, and a growth past this room takes the slots it needs from the
// space and this room again (shrinkSpace), so the space shrinks as often as
// the pools double rather than at every page. Callers hold g.mu.
func (g *devTier) spaceRoom() uint64 {
	var n uint64
	// The first run of slots no session holds, for one that holds none.
	if g.Sessions <= 1 && g.seatPlace(^uint64(0), 1) >= g.recSlots {
		n += g.recPoolsSlotBytes(g.recShared)
	}
	kp := g.kvp
	if !g.paged || kp == nil || kp.p <= 0 {
		return n
	}
	pos := nn.MaxDevicePrefillChunk
	if g.maxSeqAsked > 0 {
		pos = min(pos, g.maxSeqAsked)
	}
	chunk := (pos + kp.p - 1) / kp.p
	ctx := (g.maxSeqAsked + kp.p - 1) / kp.p
	for _, l := range kp.layers {
		grow := max(chunk, l.n)
		if ctx > 0 {
			grow = max(chunk, min(grow, ctx-l.n))
		}
		n += uint64(grow) * kp.pageBytes(l)
	}
	return n
}

// streamedBanks is the bytes this card's frames over f hold for every bank
// it streams out of them: a bank streamed out of the host's frames
// (streamBank.host) is the host's to hold. Callers hold g.mu.
func (g *devTier) streamedBanks(f *jlm.File) uint64 {
	var all uint64
	for _, l := range g.layers {
		if l == nil || l.stream == nil || l.stream.host || l.stream.fr == nil || l.stream.fr.File() != f {
			continue
		}
		st := l.stream
		var each int
		for m := range st.sh {
			for p := range st.sh[m] {
				each += st.sh[m][p]
			}
		}
		// The frames hold an expert page whole, whatever its sheets.
		each = max(each, int(f.ExpertPageBytes(st.li)))
		all += uint64(each) * uint64(st.nExpert)
	}
	return all
}

// uncachedStreams is the streamed blocks on their plain bank. Callers hold
// g.mu.
func (g *devTier) uncachedStreams() []*layer {
	var ls []*layer
	for _, l := range g.layers {
		if l == nil || l.stream == nil || l.stream.cached() || l.bank(2) == nil {
			continue
		}
		ls = append(ls, l)
	}
	return ls
}

// newSpace is the model's page space on the card: classes cls in one
// buffer, or nil and nothing held when the card cannot allocate it.
// Callers hold g.mu.
func (g *devTier) newSpace(cls []spaceClass) *expSpace {
	need := classBytes(cls)
	if !g.room(g.footprint(int(need))) {
		return nil
	}
	b, err := g.alloc(int(need))
	if err != nil {
		g.NoRoom++
		return nil
	}
	g.charge(need)
	g.SpaceBound, g.SpaceBytes = g.maxBuffer(), max(g.SpaceBytes, need)
	sp := newExpSpace(cls)
	sp.buf, g.space = b, sp
	g.StreamCacheSize = max(g.StreamCacheSize, sp.slots())
	return sp
}

// classBytes is the bytes classes cls take.
func classBytes(cls []spaceClass) uint64 {
	var n uint64
	for _, c := range cls {
		n += uint64(c.n) * uint64(c.stride)
	}
	return n
}

// spaceClasses is the classes a page space for blocks ls is made of: one
// a stride (strideOf), each with every page of its blocks and the sheets
// its forms are made at (formedFor), widest first. Callers hold g.mu.
func (g *devTier) spaceClasses(ls []*layer) []spaceClass {
	var cls []spaceClass
	for _, l := range ls {
		w := g.strideOf(l)
		i := slices.IndexFunc(cls, func(c spaceClass) bool { return c.stride == w })
		if i < 0 {
			i = len(cls)
			cls = append(cls, spaceClass{stride: w, formed: g.formedFor(w)})
		}
		cls[i].n += l.stream.nExpert
	}
	slices.SortStableFunc(cls, func(a, b spaceClass) int { return b.stride - a.stride })
	return cls
}

// seedClasses is classes cls at a slot past a call's selection of k each,
// the fewest a class holds.
func seedClasses(cls []spaceClass, k int) []spaceClass {
	cls = slices.Clone(cls)
	for i := range cls {
		cls[i].n = k + 1
	}
	return cls
}

// splitSpace is how many slots each class of want (its n every page of its
// blocks) takes in room bytes, and at most pages slots where pages is above
// 0: each a slot past a call's selection of k, and of the rest the same
// share of its pages for every class -- each block of the space keeps the
// same share of its experts, its pages taking their own bytes -- the
// slots the shares round down leave given a class at a time. nil where a
// class would hold no more than a call's selection.
func splitSpace(want []spaceClass, room uint64, pages, k int) []spaceClass {
	var base, rest uint64
	nb, nr := 0, 0
	for _, c := range want {
		if c.n <= k {
			return nil
		}
		base += uint64(k+1) * uint64(c.stride)
		rest += uint64(c.n-k-1) * uint64(c.stride)
		nb, nr = nb+k+1, nr+c.n-k-1
	}
	if base > room || pages > 0 && nb > pages {
		return nil
	}
	num, den := room-base, rest
	if num >= den {
		num, den = 1, 1
	}
	if pages > 0 && pages-nb < nr && uint64(pages-nb)*den < num*uint64(nr) {
		num, den = uint64(pages-nb), uint64(nr)
	}
	out := slices.Clone(want)
	used, n := uint64(0), 0
	for i := range out {
		out[i].n = k + 1 + int(uint64(want[i].n-k-1)*num/den)
		used += uint64(out[i].n) * uint64(out[i].stride)
		n += out[i].n
	}
	for more := true; more; {
		more = false
		for i := range out {
			if c := &out[i]; c.n < want[i].n && used+uint64(c.stride) <= room && (pages <= 0 || n < pages) {
				c.n++
				used += uint64(c.stride)
				n++
				more = true
			}
		}
	}
	return out
}

// joinSpace puts block l's experts in space sp: its banks become views of
// sp's buffer, each plane where the block's layout puts it in a slot
// (spaceLayout), its plain bank kept beside them for dropCaches. It reports
// false, l left on its plain bank, where a view cannot be made. Callers
// hold g.mu.
func (g *devTier) joinSpace(l *layer, sp *expSpace) bool {
	st := l.stream
	ci := sp.classOf(g.strideOf(l))
	if ci < 0 {
		return false
	}
	c := sp.cls[ci]
	k, n := len(st.sel), c.first+c.n
	off, _ := spaceLayout(st.sh)
	var vs [3]*resident
	undo := func() {
		for _, v := range vs {
			if v != nil {
				g.freeResident(v)
			}
		}
	}
	for m, dst := range l.banks() {
		if dst == nil || *dst == nil {
			continue
		}
		r := *dst
		v := &resident{nrows: r.nrows / k * n, k: r.k, t: r.t, view: true}
		var bufs [3]backend.Buf
		for p, w := range st.sh[m] {
			// A format with no such plane still binds a word (residentCompact).
			at, size := 0, 4
			if w > 0 {
				at, size = sp.spaceBase(ci)+off[m][p], (n-1)*c.stride+w
			}
			b, err := backend.View(sp.buf, at, size)
			if err != nil {
				for _, x := range bufs {
					if x != nil {
						x.Free()
					}
				}
				undo()
				g.fail("expert page space: " + err.Error())
				return false
			}
			bufs[p] = b
		}
		v.qs, v.d, v.sc, v.ok = bufs[0], bufs[1], bufs[2], true
		vs[m] = v
	}
	for m, dst := range l.banks() {
		if vs[m] != nil {
			st.plain[m], *dst = *dst, vs[m]
		}
	}
	st.join(sp, st.nExpert)
	st.cls = ci
	g.spaceGen++
	return true
}

// unjoin takes block l out of its page space, back onto the bank it was
// placed on, whose forms placement made. Callers hold g.mu.
func (g *devTier) unjoin(l *layer) {
	for m, dst := range l.banks() {
		if dst == nil || l.stream.plain[m] == nil {
			continue
		}
		// A view of the space: the space's bytes are charged once.
		g.freeResident(*dst)
		*dst, l.stream.plain[m] = l.stream.plain[m], nil
	}
	g.leave(l.stream)
}

// leave takes a streamed block out of its page space (streamBank.uncache);
// the last block to leave frees the space and refunds it. Callers hold g.mu.
func (g *devTier) leave(st *streamBank) {
	sp := st.sp
	st.uncache()
	g.spaceGen++
	if sp != nil && len(sp.members) == 0 {
		g.refund(sp.bytes())
		sp.buf.Free()
		if g.space == sp {
			g.space = nil
		}
	}
}

// spaceLayers is the blocks in the card's page space.
func (g *devTier) spaceLayers() []*layer {
	var ls []*layer
	for _, l := range g.layers {
		if l != nil && l.stream != nil && l.stream.cached() {
			ls = append(ls, l)
		}
	}
	return ls
}

// dropCaches gives back as much of the page space made after placement
// (newSpace) as n more bytes need, where they do not fit beside it: a space
// holds copies of host pages and is the first thing to go when history or a
// block needs the card (shrinkSpace). A space is not given back for room it
// cannot make: where n does not fit with it gone, nothing goes. It reports
// whether n fits. Callers hold g.mu, outside a submission.
func (g *devTier) dropCaches(n uint64) bool {
	if g.dropOptional(n) {
		return true
	}
	sp := g.space
	if sp == nil || !g.roomGiving(n, sp.bytes()) {
		return false
	}
	return g.shrinkSpace(n)
}

// shrinkSpace makes the card's page space again with fewer slots, where n
// more bytes do not fit beside it: the slots n and the room the space
// leaves (spaceRoom) take go back, and its blocks stay in it. The pages it
// held go with its buffer -- copies of host pages, read again as the
// blocks miss them. The blocks' forms are those made over the space,
// bounded at the sheets each class was formed at (spaceClass.formed): every page
// table names a slot the smaller space holds, so a step composes nothing.
// It never goes below a slot past a call's selection a
// class, the least a form over it runs in, and where even that would not fit with the space given
// back -- a card past its budget, or whose reservations grew since the
// space was made -- the space stays as it is and n is left to what else
// makes room: its blocks never go back to their plain banks, which no form
// reads at a step. Only an allocation the card refuses leaves them there.
// It reports whether n fits. Callers hold g.mu, outside a submission.
func (g *devTier) shrinkSpace(n uint64) bool {
	sp := g.space
	ls := g.spaceLayers()
	// The recordings go first: what they hold is room the check counts.
	g.dropGraph()
	least := classBytes(seedClasses(g.spaceClasses(ls), selectionOf(ls)))
	if !g.roomFaulted("shrinkplain") && !g.roomGiving(g.footprint(int(least)), g.footprint(int(sp.bytes()))) {
		g.SpacesKept++
		return g.room(n)
	}
	for _, l := range ls {
		g.unjoin(l)
	}
	next := g.fitSpace(ls, n+g.spaceRoom(), sp)
	if next == nil {
		next = g.fitSpace(ls, n, sp)
	}
	if next == nil {
		// The blocks' forms read a space: one of a slot past a call's
		// selection a class stays, and n is left to what else makes room.
		next = g.newSpace(seedClasses(g.spaceClasses(ls), selectionOf(ls)))
	}
	if next == nil {
		g.CachesDropped += len(ls)
		return g.room(n)
	}
	next.seed = sp.seed
	g.joinAll(ls, next)
	g.SpaceShrinks++
	return g.room(n)
}

// makeSpace sizes the card's one page space for the model: the budget
// less what the card holds now and owe, room it keeps out of the space for
// what outranks it, every streamed block joining it, a class of slots for
// each page size of its blocks (spaceClasses, strideOf) so a page takes its
// own bytes and blocks of one size share their class's slots, each class
// the same share of its pages where the room does not hold them all
// (splitSpace). Config.SpacePages states its pages instead (negative:
// none). Measured rather than estimated -- the scratch, the head and the
// shared bank are whatever they came to -- and per card, so a card that
// took the head makes a smaller space than one that did not. The seed its
// blocks joined at their offers (spaceAtOffer) is made again at that size,
// and a sized space takes a block placed after it where it has the
// block's class; where it does not, the space is made again for every
// block. It returns why a
// block no space took has no forms over its plain bank, "" where every such
// block has them. Callers hold g.mu.
func (g *devTier) makeSpace(owe uint64) (roomless string) {
	ls := g.uncachedStreams()
	sp := g.space
	if len(ls) == 0 && (sp == nil || !sp.seed) {
		return ""
	}
	if sp != nil {
		if !sp.seed && g.spaceHolds(sp, ls) {
			g.joinAll(ls, sp)
			return ""
		}
		in := g.spaceLayers()
		// The seed is what its blocks' forms read: a card with no room for
		// a wider space keeps it, never freed for one that does not fit.
		if sp.seed && !g.seedOutgrown(sp, owe) {
			return ""
		}
		for _, l := range in {
			g.unjoin(l)
		}
		ls = append(ls, in...)
	}
	if next := g.fitSpace(ls, owe, nil); next != nil {
		g.SpacesMade++
		g.joinAll(ls, next)
		return ""
	}
	// The seed is what the blocks' forms read: a card with no room for more
	// keeps it rather than leave them on banks no form reads.
	if sp != nil && sp.seed {
		g.seedSpace(ls)
	}
	// A block no space took back runs on its plain bank, formed over it
	// here, at the placement, as unseed forms it.
	return g.formPlain(ls)
}

// formPlain forms each block of ls no space holds over its plain bank, its
// prompt part at the reserved width too, as an offer does, and returns why
// one has no room for them, "" where every one has. Callers hold g.mu.
func (g *devTier) formPlain(ls []*layer) (roomless string) {
	for _, l := range ls {
		if li := l.stream.li; !l.stream.cached() {
			g.eachHistType(li, func() {
				why := g.prewarmComposedBlock(li, true)
				if why == "" {
					why = g.promptRoomless(li)
				}
				if roomless == "" {
					roomless = why
				}
			})
		}
	}
	return roomless
}

// spaceHolds says space sp has a class for every block of ls. Callers hold
// g.mu.
func (g *devTier) spaceHolds(sp *expSpace, ls []*layer) bool {
	for _, l := range ls {
		if sp.classOf(g.strideOf(l)) < 0 {
			return false
		}
	}
	return true
}

// selectionOf is the widest selection of blocks ls.
func selectionOf(ls []*layer) int {
	k := 0
	for _, l := range ls {
		k = max(k, len(l.stream.sel))
	}
	return k
}

// seedOutgrown says a space past seed sp fits beside owe once the seed's
// bytes come back: room for the seed again at least, more than a call's
// selection in each of its classes. Callers hold g.mu.
func (g *devTier) seedOutgrown(sp *expSpace, owe uint64) bool {
	g.settleRounding()
	free := g.limit + sp.bytes()
	held := g.used + g.slack() + g.reserved() + owe
	return held < free && free-held >= sp.bytes()
}

// spaceAtOffer puts streamed block l in the card's page space as it is
// placed, before its forms are composed: they are composed once, over the
// space, at the sheets every class of its stride is formed at (formedFor),
// so the space sized later (sizeSpace), shrunk or made again composes
// nothing. A card with no space yet makes a seed: one selection and a
// slot a class, the fewest a space holds; a seed with no class for l's
// pages is made again with one. A card that keeps no space, a sized space
// with no class for l, or no room for a seed leaves l on its plain bank.
// Callers hold g.mu.
func (g *devTier) spaceAtOffer(l *layer) {
	if l == nil || l.stream == nil || l.stream.cached() || l.bank(2) == nil || g.SpacePages < 0 || g.unseeded {
		return
	}
	k := len(l.stream.sel)
	if g.SpacePages > 0 && g.SpacePages <= k {
		return
	}
	sp := g.space
	switch {
	case sp == nil:
		g.seedSpace([]*layer{l})
	case g.spaceHolds(sp, []*layer{l}):
		g.joinAll([]*layer{l}, sp)
	case sp.seed:
		in := g.spaceLayers()
		ls := append(slices.Clone(in), l)
		next := g.newSpace(seedClasses(g.spaceClasses(ls), selectionOf(ls)))
		if next == nil {
			g.StreamCacheShort++
			return
		}
		for _, x := range in {
			g.unjoin(x)
		}
		next.seed = true
		g.joinAll(ls, next)
	}
}

// seedSpace makes a seed for blocks ls (spaceAtOffer) and joins them to
// it, or leaves them on their plain banks where it does not fit. Callers
// hold g.mu.
func (g *devTier) seedSpace(ls []*layer) {
	sp := g.newSpace(seedClasses(g.spaceClasses(ls), selectionOf(ls)))
	if sp == nil {
		g.StreamCacheShort++
		return
	}
	sp.seed = true
	g.joinAll(ls, sp)
}

// unseed gives a seed's room to a block that needs n bytes beside the
// blocks placed before it: blocks outrank the space. Its blocks go back to
// their plain banks, their forms over the seed freed, and are formed over
// the plain banks here, at each type their history is held as, before the
// block asking takes the room: the blocks placed first keep theirs. The
// space is sized where the placement closes, from what the blocks leave.
// Callers hold g.mu.
func (g *devTier) unseed(n uint64) {
	sp := g.space
	if sp == nil || !sp.seed || !g.room(n-min(n, sp.bytes())) {
		return
	}
	g.unseeded = true
	var lis []int
	g.dropGraph()
	for li, l := range g.layers {
		if l != nil && l.stream != nil && l.stream.sp == sp {
			g.unjoin(l)
			g.dropServed(l.graph)
			lis = append(lis, li)
		}
	}
	g.CachesDropped += len(lis)
	g.Unseeds++
	for _, li := range lis {
		g.eachHistType(li, func() { g.prewarmComposedBlock(li, true) })
	}
}

// formedFor is the sheets the forms over a class of stride-byte slots are
// made at: the card's budget in such slots, which no space passes in that
// class's slots and those before it (spaceBase), fixed at the first space
// made with the stride. A form reads a slot its page table names, bounded
// at these sheets, so one form serves the space at every size. The space is
// one buffer and each plane a view across its slots, so on a device that
// binds no buffer past some size (backend.BufferLimited) no class holds more
// slots than that size, and the space, bounded by every class's sheets, no
// more bytes: a wider view binds short and reads pages that are not there.
// Callers hold g.mu.
func (g *devTier) formedFor(stride int) int {
	for _, f := range g.formed {
		if f[0] == stride {
			return f[1]
		}
	}
	n := g.limit / uint64(stride)
	if mb := g.maxBuffer(); mb > 0 {
		n = min(n, mb/uint64(stride))
	}
	f := max(int(n), 1)
	g.formed = append(g.formed, [2]int{stride, f})
	return f
}

// strideOf is the slot streamed block l takes in a page space: its own
// page in the card's layout, so blocks of one page size share a class of
// slots and a page takes its own bytes. Config.UniformSpace makes it the
// widest expert page of any mixture block of l's container, or l's own
// where it is wider or the container is not at hand: one class every
// block shares, each page in a slot of the widest.
func (g *devTier) strideOf(l *layer) int {
	_, own := spaceLayout(l.stream.sh)
	if fr := l.stream.fr; fr != nil && g.UniformSpace {
		return max(own, containerStride(fr.File()))
	}
	return own
}

// containerStride is the widest expert page among f's mixture blocks as a
// card's page space lays it out (spaceLayout): each bank's planes for one
// expert's rows, as a streamed bank holds them (residentCompact).
func containerStride(f *jlm.File) int {
	banks := map[int32]*[3][3]int{}
	es := f.Entries()
	for i := range es {
		e := &es[i]
		if !jlm.ExpertBank(e.Role) || e.Block == jlm.DenseBlock || e.NDim < 2 {
			continue
		}
		j := int(e.Role) - int(jlm.RoleExpGateBank)
		t, ok := jlm.SourceType(e.Type)
		if !ok {
			continue
		}
		q, ok := quantOf(t)
		if !ok {
			continue
		}
		pq, pd, psc, err := layout.PackedWords(q, e.Rows(), e.K())
		if err != nil {
			continue
		}
		sh := banks[e.Block]
		if sh == nil {
			sh = new([3][3]int)
			banks[e.Block] = sh
		}
		sh[j] = [3]int{pq * 4, pd * 4, psc * 4}
	}
	stride := 0
	for _, sh := range banks {
		_, size := spaceLayout(*sh)
		stride = max(stride, size)
	}
	return stride
}

// fitSpace is the widest page space for blocks ls that leaves owe beside
// it (spaceClasses, splitSpace), each class at most the slots most's class
// of its stride holds where most is not nil and never past the sheets its
// forms are made at (formedFor); nil, and nothing held, where a class would
// hold no more than a call's selection. The space is the card's
// (newSpace); the blocks are not joined to it. Callers hold g.mu.
func (g *devTier) fitSpace(ls []*layer, owe uint64, most *expSpace) *expSpace {
	k, want := selectionOf(ls), g.spaceClasses(ls)
	if len(want) == 0 {
		return nil
	}
	// The room as room() counts it. The budget already leaves the driver its
	// headroom.
	g.settleRounding()
	held := g.used + g.slack() + g.reserved() + owe
	if held >= g.limit {
		return nil
	}
	room, step := g.limit-held, uint64(want[len(want)-1].stride)
	budget := room
	for i := range want {
		c := &want[i]
		// A class's slots and those before it lie within its forms' sheets.
		room = min(room, uint64(c.formed)*uint64(c.stride))
		if most != nil {
			if j := most.classOf(c.stride); j >= 0 {
				c.n = min(c.n, most.cls[j].n)
			}
		}
	}
	// A space only the device's one-buffer limit held below the card's budget
	// counts as bounded.
	if mb := g.maxBuffer(); mb > 0 && room < budget {
		for _, c := range want {
			if uint64(c.formed) == mb/uint64(c.stride) && uint64(c.formed)*uint64(c.stride) == room {
				g.SpaceBounded++
				break
			}
		}
	}
	cls := splitSpace(want, room, 0, k)
	if g.SpacePages > 0 {
		if classSlots(cls) < g.SpacePages {
			g.StreamCacheShort++
		}
		cls = splitSpace(want, room, g.SpacePages, k)
	}
	// On a card that streams blocks the space is held for good: it leaves
	// the slot the streamed blocks swap through (keepsSlot).
	for cls != nil && !g.keepsSlot(classBytes(cls)) {
		cls = splitSpace(want, classBytes(cls)-step, g.SpacePages, k)
	}
	var sp *expSpace
	for cls != nil && sp == nil {
		// A card's allocations round, so the space can be a slot too many:
		// it steps down rather than go without.
		if sp = g.newSpace(cls); sp == nil {
			g.StreamCacheShort++
			cls = splitSpace(want, classBytes(cls)-step, g.SpacePages, k)
		}
	}
	return sp
}

// classSlots is the slots classes cls hold; 0 for nil.
func classSlots(cls []spaceClass) int {
	n := 0
	for _, c := range cls {
		n += c.n
	}
	return n
}

// joinAll joins blocks ls to space sp, the recordings over their plain
// banks dropped. Callers hold g.mu.
func (g *devTier) joinAll(ls []*layer, sp *expSpace) {
	for _, l := range ls {
		if !g.joinSpace(l, sp) {
			g.StreamCacheShort++
		}
	}
	g.dropGraph()
}

// SetBudget retargets every device's weight budget while the model is running,
// and reports how many blocks still have their weights on a card. It is how a
// running model makes room for another (or hands a card back).
//
// A demotion does not move a token: it does not change which device owns a
// block, only whether its weights are on the card at this instant. A budget too
// small to page at all takes blocks away, and that reaches model/ as Layers
// returning false, the existing demotion path.
//
// The pools are retargeted first and the devices trimmed second, the order
// that leaves the two accounts agreeing.
//
// A budget below what a device's pinned blocks charge is refused before
// anything changes: a pin says the block stays where it is (GPU.Pin).
func (g *GPU) SetBudget(bytes uint64) (int, error) {
	for _, d := range g.devs {
		pb := d.pinnedBytes()
		if pb > bytes {
			return 0, fmt.Errorf("tier: %s holds %.2f GiB of pinned blocks, and a %.2f GiB budget "+
				"would evict them; unpin them or ask for more", label(d.dev, d.ord), float64(pb)/(1<<30), float64(bytes)/(1<<30))
		}
	}
	for _, p := range g.pools {
		p.SetLimit(bytes)
	}
	n := 0
	for _, d := range g.devs {
		n += d.SetBudget(bytes)
	}
	return n, nil
}

// device is the device a placement names, or an error naming the ones there
// are.
func (g *GPU) device(name string) (*devTier, error) {
	want := DeviceName(name)
	var have []string
	for _, d := range g.devs {
		if d.named(want) {
			return d, nil
		}
		if d.name != "" {
			have = append(have, d.name)
		} else if d.canon != "" {
			have = append(have, d.canon)
		}
	}
	return nil, fmt.Errorf("tier: no device named %q is attached (named devices: %v); "+
		"a placement names a device as -devices named it, or by its backend and ordinal", name, have)
}

// named reports whether name, as DeviceName spells it, names this device:
// the name -devices gave it, or the one its backend and ordinal give it, so
// a placement names a device auto, all or a bare backend opened.
func (g *devTier) named(name string) bool {
	return g.name == name || g.canon != "" && g.canon == name
}

// PrepLayerOn is prepLayerOn for the zero session: a caller that never attached.
func (g *GPU) PrepLayerOn(name string, li int, p *nn.LayerPlan, w *nn.LayerWeights) (bool, error) {
	return g.prepLayerOn(0, name, li, p, w)
}

// stagedHere says d holds the copy of block li a move staged for session
// sid, for a caller not holding d.mu.
func (d *devTier) stagedHere(sid uint64, li int) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	s, ok := d.stagedFor[li]
	return ok && s == sid && d.layers[li] != nil
}

// takeStaged takes the move's staging of block li on d for session sid,
// for a caller not holding g.mu: false where the staging is another's.
func (g *GPU) takeStaged(sid uint64, li int, d *devTier) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.staged[li] != d {
		return false
	}
	delete(g.staged, li)
	g.tookStaged(sid)
	return true
}

// adoptStaged takes the copy of block li a move staged on d for session sid
// (stageBlock) as the one the offer places: a move from the CPU, prepared
// while the session ran the block there, commits without preparing it again.
func (g *GPU) adoptStaged(sid uint64, li int, d *devTier) bool {
	if !d.stagedHere(sid, li) || !g.takeStaged(sid, li, d) {
		return false
	}
	d.mu.Lock()
	delete(d.stagedFor, li)
	d.mu.Unlock()
	return true
}

// prepLayerOn offers block li to the named device alone: an explicit placement
// rather than the router's choice. False means the device declined (its budget,
// or a graph it does not run); an error means no such device is attached.
func (g *GPU) prepLayerOn(sid uint64, name string, li int, p *nn.LayerPlan, w *nn.LayerWeights) (bool, error) {
	g.settle()
	d, err := g.device(name)
	if err != nil {
		return false, err
	}
	done, ok := g.admit(p.Model, fmt.Sprintf("block %d", li))
	if !ok {
		return false, nil
	}
	defer done()
	g.resetCause(sid, true)
	return g.moveLayer(sid, d, li, p, w), nil
}

// moveLayer places block li on d for session sid, moving it from where it
// is. Callers hold the tier's admission (admit).
func (g *GPU) moveLayer(sid uint64, d *devTier, li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	old := g.deviceAt(sid, li)
	// Moving the block frees the old copy with every session's history on it.
	// A copy another session is using stays theirs: this session's route goes
	// to the named device, a copy of the block there, and its own history on
	// the old copy goes. (On the named device already, prepLayer only adds
	// this session's history.)
	shared := false
	if old != nil && old != d {
		shared = old.sharesBeyond(li, sid)
	}
	for _, mayPage := range [2]bool{false, true} {
		made, err := g.copiesFor(sid, d, li, p)
		if err != nil {
			d.refuse(err.Error())
			return false
		}
		if !g.adoptStaged(sid, li, d) && !d.prepLayer(sid, li, p, w, mayPage) {
			g.dropCopies(sid, d, made)
			continue
		}
		g.routePlaced(sid, li, old, d, !shared, p)
		// A block the old device keeps reading takes the pages it held
		// there as its copy before they go.
		g.noteCopies(sid)
		switch {
		case old == nil || old == d:
		case shared:
			g.leaveCopy(sid, li, old)
		default:
			old.ReleaseLayers(li, li+1)
		}
		return true
	}
	return false
}

// PrepHeadOn is prepHeadOn for the zero session.
func (g *GPU) PrepHeadOn(name string, h *nn.Head) (bool, error) {
	return g.prepHeadOn(0, name, h)
}

// prepHeadOn places the output projection session sid runs on the named
// device. Another session running the projection where sid's was keeps it
// there: sid takes a copy of its own (routeHead).
func (g *GPU) prepHeadOn(sid uint64, name string, h *nn.Head) (bool, error) {
	g.settle()
	d, err := g.device(name)
	if err != nil {
		return false, err
	}
	done, ok := g.admit(h.Model, "output projection")
	if !ok {
		return false, nil
	}
	defer done()
	if plan := homePlan(g.tailThenAll(), h); plan == nil || !d.headScratch(plan) {
		return false, nil
	}
	if !d.PrepHead(h) {
		return false, nil
	}
	g.headMovedTo(sid, d)
	g.RetireMoved()
	return true, nil
}

// tailThenAll is the tail device, then every device, for a caller not
// holding g.mu.
func (g *GPU) tailThenAll() []*devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	return append([]*devTier{g.tail()}, g.devs...)
}

// headMovedTo routes session sid's projection to d, for a caller not
// holding g.mu. The copy the head moved from is freed when no session runs
// it and no block is left on that device to share its scratch
// (devTier.dropHead), with a move's other leftovers (RetireMoved).
func (g *GPU) headMovedTo(sid uint64, d *devTier) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.lockFault("head")
	prev := g.headOf(sid)
	g.routeHead(sid, prev, d)
	if g.stagedHead == d {
		g.stagedHead = nil
	}
	if prev != nil && prev != d && prev != g.head && !g.headRouted(prev) {
		g.retire = append(g.retire, retiree{prev, -1})
	}
}

// ReleaseHead is releaseHead for the zero session.
func (g *GPU) ReleaseHead() { g.releaseHead(0) }

// headsLeft forgets session sid's projection under g.mu and returns the
// copies no session runs any more, to free.
func (g *GPU) headsLeft(sid uint64) []*devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	d := g.headOf(sid)
	if d == nil {
		return nil
	}
	heads := g.leaveHead(sid)
	if g.head == d && !g.headShared(sid, d) {
		g.head = nil
		heads = append(heads, d)
	}
	if g.stagedHead == d {
		g.stagedHead = nil
	}
	return heads
}

// releaseHead gives back the output projection session sid runs: the device
// frees it, its vectors and its logits where no other session runs it there,
// and the scratch they ran in where it holds no block. A later PrepHead or
// PrepHeadOn places it again.
func (g *GPU) releaseHead(sid uint64) {
	g.settle()
	heads := g.headsLeft(sid)
	for i, h := range heads {
		if !slices.Contains(heads[:i], h) {
			h.dropHead()
		}
	}
}

// DeviceOf is the name of the device holding block li ("" when none does, or
// the one that does has no name), and whether one holds it.
func (g *GPU) DeviceOf(li int) (string, bool) { return g.deviceOf(0, li) }

// deviceOf is DeviceOf of the device session sid runs block li on.
func (g *GPU) deviceOf(sid uint64, li int) (string, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if d := g.at(sid, li); d != nil {
		return d.name, true
	}
	return "", false
}

// HeadDeviceName is the name of the device holding the projection, and whether
// one does.
func (g *GPU) HeadDeviceName() (string, bool) { return g.headDeviceName(0) }

// headDeviceName is HeadDeviceName of the projection session sid runs.
func (g *GPU) headDeviceName(sid uint64) (string, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if d := g.headOf(sid); d != nil {
		return d.name, true
	}
	return "", false
}

// Pin keeps block li where it is: the pager never picks it as a victim, and a
// budget below what the pinned blocks charge is refused. False when no device
// holds the block.
func (g *GPU) Pin(li int, on bool) bool { return g.pin(0, li, on) }

// pin is Pin on the device session sid runs block li on.
func (g *GPU) pin(sid uint64, li int, on bool) bool {
	d := g.deviceAt(sid, li)
	if d == nil {
		return false
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.pinned == nil {
		d.pinned = map[int]bool{}
	}
	if on {
		d.pinned[li] = true
	} else {
		delete(d.pinned, li)
	}
	return true
}

// run is one contiguous stretch of blocks on one device: one submission.
// geo is its blocks' scratch set (geomsets.go) and split says the model's
// blocks attend at more than one geometry, so the run takes one rotary table
// (tables).
type run struct {
	dev    *devTier
	lo, hi int
	geo    geoKey
	split  bool
}

// sharesDevice reports two runs of rs on one device.
func sharesDevice(rs []run) bool {
	for i := range rs {
		for j := range i {
			if rs[j].dev == rs[i].dev {
				return true
			}
		}
	}
	return false
}

// tables is the rotary tables run r is handed. A run of a model of mixed
// geometry is one geometry, built with one table (scratchPlanOf): the run's
// blocks' table, where the first goes. A non-causal set is built with every
// table (a trunk's beside a marker head's set).
func (r run) tables(cs nn.RopeTables) nn.RopeTables {
	if !r.split || r.geo.flags&geoNonCausal != 0 {
		return cs
	}
	return nn.RopeTables{cs[r.geo.rotary]}
}

// runs cuts [lo, hi) into one submission per device. Callers hold g.mu.
//
// It reports false when a block in the range is on no device at all, which the
// caller must treat as "run the whole range on the host" -- the same answer a
// single device gives when it has not taken a block.
func (g *GPU) runs(lo, hi int) ([]run, bool) { return g.runsInto(0, nil, lo, hi) }

// runsInto is runs of session sid's routes appending to out[:0].
func (g *GPU) runsInto(sid uint64, out []run, lo, hi int) ([]run, bool) {
	out = out[:0]
	for li := lo; li < hi; li++ {
		d := g.at(sid, li)
		if d == nil {
			return nil, false
		}
		// A change of geometry is cut as a change of device is: one
		// submission is one scratch set (geomsets.go).
		geo := g.geo[li]
		if n := len(out); n > 0 && out[n-1].dev == d && out[n-1].geo == geo {
			out[n-1].hi = li + 1
			continue
		}
		out = append(out, run{dev: d, lo: li, hi: li + 1, geo: geo, split: g.split})
	}
	return out, true
}

// Layers is layersFor for the zero session: a caller that never attached.
func (g *GPU) Layers(lo, hi, pos, n int, x []float32, cs nn.RopeTables, head *nn.Head) bool {
	return g.layersFor(0, lo, hi, pos, n, x, cs, head)
}

// layersFor runs blocks [lo, hi) as one submission per device. The residual
// crosses the host at every change of device (no peer-to-peer copies are
// attempted); PrepLayer's contiguity rule keeps that at (devices - 1).
//
// The projection rides the last submission when it is on that device, which
// is the placement PrepHead makes; elsewhere it becomes its own submission, one
// more crossing and still worth it for the densest unit of a large model.
func (g *GPU) layersFor(sid uint64, lo, hi, pos, n int, x []float32, cs nn.RopeTables, head *nn.Head) bool {
	g.resetCause(sid, true)
	ok := g.layersCall(sid, lo, hi, pos, n, x, cs, head)
	// A refusal before any device ran leaves the head device's promise
	// unconsumed; it lives for one call (devTier.layersCall).
	hd := g.headFor(sid)
	if hd != nil {
		hd.dropEmbedOf(sid)
		if ok && head != nil {
			hd.mu.Lock()
			hd.Heads++
			hd.mu.Unlock()
		}
	}
	return ok
}

// ChunkRows is how many prompt rows a call takes (nn.ChunkLimiter): 1 where
// Config.NoBatch asks for a row a call, or where a device holding blocks
// whose prompt the composer serves reserved no width (no chunk's buffers fit
// beside its blocks, fitReserved), else 0: a device cuts a wider call into
// chunks of the width it reserved.
func (g *GPU) ChunkRows() int {
	if d := g.dev(0); d != nil && d.NoBatch {
		return 1
	}
	var buf [8]*devTier
	held := g.holding(buf[:0])
	for _, d := range held {
		if d.promptOneRow() {
			return 1
		}
	}
	// Cards in a pipeline each take the chunk's pieces in turn (pipeline),
	// which a block at a time would serialise.
	if len(held) != 1 {
		return 0
	}
	if r := held[0].streamedRows(0, math.MaxInt); r > batchWidth {
		return r
	}
	return 0
}

// promptOneRow reports whether the device takes a prompt a row a call: the
// composer serves its blocks' prompts and a geometry set holding one of them
// reserved no width for them.
func (g *devTier) promptOneRow() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.ComposedWidths || g.NoScratchReserve {
		return false
	}
	for _, l := range g.layers {
		if l != nil && l.ok && !l.nonCausal && g.setPromptW(l.geo) < 2 {
			return true
		}
	}
	return false
}

// PipelineDepth is how many devices hold blocks (nn.Pipeliner): a prompt chunk
// crosses each once, in order. It allocates nothing: the server's step loop
// asks it every step.
func (g *GPU) PipelineDepth() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	n := 0
	for _, d := range g.devs {
		if g.holdsCopy(d) {
			n++
		}
	}
	return n
}

// holdsCopy reports whether d holds a copy of a block: one a block's own, or
// one a session's route runs. Callers hold g.mu.
func (g *GPU) holdsCopy(d *devTier) bool {
	for _, o := range g.own {
		if o == d {
			return true
		}
	}
	for _, r := range g.route {
		for _, o := range r {
			if o == d {
				return true
			}
		}
	}
	return false
}

// RowsComposed reports whether a step over rows runs every block on a device,
// and the head, in the composer's reserved width (devTier.rowsComposed,
// headReserved): one kernel for every row count, so a row's arithmetic is the
// same whatever rows share its step. The tier's own kernels are chosen per
// row count (groupMV up to four rows, the tiles above it, a split by the
// width), so there a row's logits move with its step's company. The server's
// decode groups split a step's rows on their own only where this holds.
//
// The answer is walked once a placement: it is kept until a device's
// placement generation moves (devTier.placeGen: a block placed or released,
// the reserved width, a composed instance or the head), and a false one also
// until a device may have gained room (RoomGen), where an instance that did
// not fit may now.
func (g *GPU) RowsComposed() bool {
	g.mu.Lock()
	at := rowsComposedAt{n: len(g.devs), head: g.head, set: true}
	for _, d := range g.devs {
		at.gen += d.placeGen.Load()
		at.room += d.roomGen.Load()
	}
	if c := g.rowsComp; c.set && c.gen == at.gen && c.n == at.n && c.head == at.head && (c.ok || c.room == at.room) {
		g.mu.Unlock()
		return c.ok
	}
	g.mu.Unlock()
	at.ok = g.rowsComposedWalk()
	g.mu.Lock()
	g.rowsComp = at
	g.rowsWalks++
	g.mu.Unlock()
	return at.ok
}

// rowsComposedAt is a RowsComposed answer and the generations it was walked
// at.
type rowsComposedAt struct {
	gen, room uint64
	n         int
	head      *devTier
	ok, set   bool
}

// blocksComposed is rowsComposedWalk's walk over d's blocks, for a caller
// not holding d.mu: held says d holds a block, ok that the composer serves
// every one.
func (d *devTier) blocksComposed() (held, ok bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	ok = true
	for li, l := range d.layers {
		if l == nil || !l.ok {
			continue
		}
		held = true
		// The device's view holds no session: each history type the
		// block is held as has its forms.
		d.viewTypes(li, func() { ok = ok && d.rangeComposed(li, li+1, nn.ComposedBlock) })
		if !ok {
			break
		}
	}
	return held, ok
}

// rowsComposedWalk is RowsComposed's walk over every placed block and the
// head.
func (g *GPU) rowsComposedWalk() bool {
	placed := false
	for i := 0; ; i++ {
		d := g.dev(i)
		if d == nil {
			break
		}
		held, ok := d.blocksComposed()
		placed = placed || held
		if !ok {
			return false
		}
	}
	g.mu.Lock()
	hds := []*devTier{g.head}
	for _, r := range g.headRoute {
		if !slices.Contains(hds, r) {
			hds = append(hds, r)
		}
	}
	g.mu.Unlock()
	if !placed || hds[0] == nil {
		return false
	}
	for _, hd := range hds {
		ok := hd.reservesHead()
		if !ok {
			return false
		}
	}
	return true
}

// nonCausalAt reports whether block li is a non-causal block, whose rows --
// a picture's patches, each attending to every other -- go in one submission
// however many there are, and so are never cut into pieces.
func (d *devTier) nonCausalAt(li int) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	l := d.layers[li]
	return l != nil && l.nonCausal
}

// pipeline runs rows wider than one device chunk in pieces of batchWidth: the
// run on device r takes piece k once run r-1 has finished it, so device 0
// starts piece k+1 while device 1 runs piece k. One after another, a long
// prompt on a dense model split over cards left every card but one idle.
//
// Each piece's rows are their own slice of x, and a run takes its pieces in
// order, so every piece finds the history of the pieces before it on its
// device. The head rides the last piece through the last run.
//
// A run reading a copy of a history a run before it writes (histcopy.go)
// takes each piece's rows into its copy before that run starts its next
// piece, which may release the pages behind its window: took[i][j] is how
// run i hears that run j has.
func (g *GPU) pipeline(sid uint64, rs []run, pos, n int, x []float32, cs nn.RopeTables, tail *nn.Head) bool {
	e := len(x) / n
	pieces := (n + batchWidth - 1) / batchWidth
	// next[i] is how run i hears that a piece cleared the run before it.
	next := make([]chan bool, len(rs)+1)
	for i := range next {
		next[i] = make(chan bool, pieces)
	}
	for range pieces {
		next[0] <- true
	}
	took := make([][]chan struct{}, len(rs))
	for j, rn := range rs {
		if !g.runReadsCopies(sid, rn) {
			continue
		}
		for i := range j {
			if took[i] == nil {
				took[i] = make([]chan struct{}, len(rs))
			}
			took[i][j] = make(chan struct{}, pieces)
		}
	}
	for i, rn := range rs {
		go func() {
			for k := range pieces {
				ok := <-next[i]
				if k > 0 {
					for _, c := range took[i] {
						if c != nil {
							<-c
						}
					}
				}
				if ok {
					lo := k * batchWidth
					cnt := min(batchWidth, n-lo)
					var h *nn.Head
					if i == len(rs)-1 && k == pieces-1 {
						h = tail
					}
					ok = g.appendCopies(sid, rn.dev, rn.lo, rn.hi, pos+lo, cnt)
					tookPiece(took, i)
					ok = ok && rn.dev.layersFor(sid, rn.lo, rn.hi, pos+lo, cnt, x[lo*e:(lo+cnt)*e], rn.tables(cs.Rows(lo, lo+cnt, n)), h)
					if ok {
						rn.dev.mu.Lock()
						rn.dev.Stats.PipelinePieces++
						rn.dev.mu.Unlock()
					}
				} else {
					tookPiece(took, i)
				}
				next[i+1] <- ok
			}
		}()
	}
	ok := true
	for range pieces {
		ok = <-next[len(rs)] && ok
	}
	return ok
}

// tookPiece tells every run before run j waiting on it (took) that j has
// taken a piece into its copies.
func tookPiece(took [][]chan struct{}, j int) {
	for i := range j {
		if c := took[i]; c != nil && c[j] != nil {
			c[j] <- struct{}{}
		}
	}
}

// pieces is pipeline in order: each batchWidth piece of the chunk through
// every run before the next piece starts, the head on the last piece of the
// last run.
func (g *GPU) pieces(sid uint64, rs []run, pos, n int, x []float32, cs nn.RopeTables, tail *nn.Head) bool {
	ns := rs[0].dev.streams()
	e := len(x) / n / ns
	sides := make([]sideRows, len(rs))
	for i, rn := range rs {
		sides[i] = rn.dev.sideOf(sid)
		defer rn.dev.sideAtOf(sid, sides[i], 0, n)
		if ns > 1 && !rn.dev.realEmbedOf(sid) {
			return false
		}
	}
	for lo := 0; lo < n; lo += batchWidth {
		cnt := min(batchWidth, n-lo)
		for i, rn := range rs {
			var h *nn.Head
			if i == len(rs)-1 && lo+cnt == n {
				h = tail
			}
			xs := rn.dev.streamCut(x, ns, e, lo, cnt, n)
			rn.dev.sideAtOf(sid, sides[i], lo, n)
			if !g.appendCopies(sid, rn.dev, rn.lo, rn.hi, pos+lo, cnt) ||
				!rn.dev.layersFor(sid, rn.lo, rn.hi, pos+lo, cnt, xs, rn.tables(cs.Rows(lo, lo+cnt, n)), h) {
				return false
			}
			rn.dev.mu.Lock()
			rn.dev.Stats.SplitPieces++
			rn.dev.mu.Unlock()
			streamPut(x, xs, ns, e, lo, cnt, n)
		}
	}
	return true
}

// blocks runs rows wider than one submission a block at a time: each block
// takes every piece of the chunk before the next block starts. A block that
// streams its experts through the card's page space fills each page once for
// the whole chunk, where a piece through every block in turn would fill the
// space for the pieces after it again: the bytes a chunk streams follow the
// experts its rows select, not its pieces. Each piece is its rows of the
// residual, read back to the host after its block, so a piece's block sees the
// history and recurrent state of the pieces before it as it does in order.
func (g *GPU) blocks(sid uint64, rs []run, pos, n int, x []float32, cs nn.RopeTables) bool {
	ns := rs[0].dev.streams()
	e := len(x) / n / ns
	for _, rn := range rs {
		side := rn.dev.sideOf(sid)
		defer rn.dev.sideAtOf(sid, side, 0, n)
		if ns > 1 && !rn.dev.realEmbedOf(sid) {
			return false
		}
		rn.dev.holdWindows(sid, pos)
		defer rn.dev.holdWindows(sid, -1)
		for li := rn.lo; li < rn.hi; li++ {
			w := rn.dev.wholeRows(sid, li, li+1)
			for lo := 0; lo < n; lo += w {
				cnt := min(w, n-lo)
				xs := rn.dev.streamCut(x, ns, e, lo, cnt, n)
				rn.dev.sideAtOf(sid, side, lo, n)
				if !g.appendCopies(sid, rn.dev, li, li+1, pos+lo, cnt) ||
					!rn.dev.layersFor(sid, li, li+1, pos+lo, cnt, xs, rn.tables(cs.Rows(lo, lo+cnt, n)), nil) {
					return false
				}
				rn.dev.mu.Lock()
				rn.dev.Stats.BlockPieces++
				rn.dev.mu.Unlock()
				streamPut(x, xs, ns, e, lo, cnt, n)
			}
		}
	}
	return true
}

// oneDevice reports whether every run of rs is on one device: a call over
// several is a pipeline's, and runs its pieces in turn through them.
func oneDevice(rs []run) bool {
	for _, r := range rs[1:] {
		if r.dev != rs[0].dev {
			return false
		}
	}
	return true
}

// streamsExperts reports whether a run of rs holds a block streaming its
// experts through a page space, the blocks that run wide chunks a block at a
// time (blocks).
func (g *GPU) streamsExperts(rs []run) bool {
	for _, rn := range rs {
		if rn.dev.streamedRows(rn.lo, rn.hi) > 0 {
			return true
		}
	}
	return false
}

// streamedRows is how many rows of one prompt chunk the blocks of [lo, hi)
// that stream their experts through a page space take whole: the most rows
// whose selections every such block's pages hold (layer.pagedRows), capped
// at nn.MaxStreamedPrefillChunk. 0 where no block of the range streams, one's
// pages are not sized yet, or the space holds every expert of the blocks that
// share it: nothing is brought to it for a chunk, and a wider one buys no
// fewer bytes.
func (d *devTier) streamedRows(lo, hi int) int {
	d.mu.Lock()
	defer d.mu.Unlock()
	rows, short := math.MaxInt, false
	for li := lo; li < min(hi, len(d.layers)); li++ {
		l := d.layers[li]
		if l == nil || !l.ok || l.stream == nil || !l.stream.cached() {
			continue
		}
		r := l.pagedRows()
		if r <= 0 {
			return 0
		}
		rows = min(rows, r)
		pages := 0
		for _, b := range l.stream.sp.members {
			pages += b.nExpert
		}
		if l.stream.sp.slots() < pages {
			short = true
		}
	}
	if rows == math.MaxInt || !short {
		return 0
	}
	return min(rows, nn.MaxStreamedPrefillChunk)
}

// piecesCutRun reports whether a piece w rows wide of rows [pos, pos+n) of
// session sid would end inside one of its bidirectional runs, or before the
// end of a window one of its rows reads (SetRowWindows).
func (d *devTier) piecesCutRun(sid uint64, pos, n, w int) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	ss := d.sessOf(sid)
	for _, r := range ss.bidir {
		for b := pos + w; b < pos+n; b += w {
			if r.Lo < b && r.Hi > b {
				return true
			}
		}
	}
	for lo := pos; lo < pos+n; lo += w {
		if windowCheck(ss.winRuns, ss.winPerRow, lo, min(w, pos+n-lo)) != "" {
			return true
		}
	}
	return false
}

// attendsAt reports whether block li attends (attendsIn).
func (d *devTier) attendsAt(li int) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.attendsIn(li, li+1)
}

// centredIn reports whether a block of [lo, hi) convolves its rows centred
// (haloAt).
func (d *devTier) centredIn(lo, hi int) bool {
	for li := lo; li < hi; li++ {
		if d.haloAt(li) > 0 {
			return true
		}
	}
	return false
}

// haloAt is the rows block li's graph reads past a row on each side: Taps/2
// for each centred convolution (graph.OpRowConv, a non-causal model's short
// convolution), across the call's rows; 0 for a block with none.
func (d *devTier) haloAt(li int) int {
	d.mu.Lock()
	defer d.mu.Unlock()
	l := d.layers[li]
	if l == nil || l.graph == nil {
		return 0
	}
	h := 0
	for _, o := range l.graph.Ops {
		if o.Kind == graph.OpRowConv {
			h += o.Attr.Taps / 2
		}
	}
	return h
}

// wholeRows is the most rows of a call of session sid over blocks [lo, hi)
// the device runs in one submission (devTier.layersCall), in the lane the
// session's calls run in: the reserved width, cut to what a streamed
// block's pages hold, where the composer serves the call, and the batch
// width where it does not.
func (d *devTier) wholeRows(sid uint64, lo, hi int) int {
	v := d.as(sid)
	if v == nil {
		return batchWidth
	}
	defer v.done()
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.geoUsed {
		defer v.useGeom(v.geoCur)
		v.useGeom(v.geomFor(lo, hi))
	}
	defer v.restoreErr(v.markErr())
	if w := v.pagedCall(lo, hi, v.promptW); w > 0 && v.promptComposed(lo, hi) {
		return min(w, batchWidth)
	}
	return batchWidth
}

// setRunPhase is the phase session sid's next calls run (devSess.runPhase).
func (d *devTier) setRunPhase(sid uint64, ph int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.sessOf(sid).runPhase = ph
	if ph != 0 {
		d.Stats.RunPhases++
	}
}

// holdWindows has session sid's windowed layers keep position pos's window
// until a call coming back to it ends (devSess.returnsTo); a negative pos lets
// them release behind their windows again.
func (d *devTier) holdWindows(sid uint64, pos int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	ds := d.sessOf(sid)
	ds.returnsTo, ds.returning = pos, pos >= 0
}

// haloRan counts a piece run with its halo (Stats.HaloPieces).
func (d *devTier) haloRan() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.Stats.HaloPieces++
}

// phased runs rows wider than one submission whose pieces would cut a
// bidirectional run or a centred convolution: no row of a run has its
// scores until every row's key is written. So the blocks go one at a time,
// every piece's first phase -- its k and v written at its rows, its
// residual left as it was -- before any piece's second, which reads every
// key of its rows' runs and writes their residual. A block's pieces are as
// wide as its device submits whole (wholeRows). The forms are the pieces'
// own: nothing is composed for the run.
//
// A block that convolves its rows centred reads the rows either side of
// its own (haloAt), so its pieces overlap by that halo: each runs its own
// rows and the halo either side, read from the block's input, and writes
// back its own rows alone. The halo's rows are a pure function of the
// block's input there -- a centred convolution keeps no state, and a
// block's history is projected from its normed input, before its mixer --
// so a piece writes them as the piece that owns them does.
func (g *GPU) phased(sid uint64, rs []run, pos, n int, x []float32, cs nn.RopeTables) bool {
	ns := rs[0].dev.streams()
	e := len(x) / n / ns
	keep := make([]float32, ns*min(batchWidth, n)*e)
	var stash []float32
	for _, rn := range rs {
		side := rn.dev.sideOf(sid)
		if !rn.dev.realEmbedOf(sid) || !g.appendCopies(sid, rn.dev, rn.lo, rn.hi, pos, n) {
			return false
		}
		ok := func() bool {
			defer rn.dev.setRunPhase(sid, 0)
			defer rn.dev.sideAtOf(sid, side, 0, n)
			rn.dev.holdWindows(sid, pos)
			defer rn.dev.holdWindows(sid, -1)
			for li := rn.lo; li < rn.hi; li++ {
				w, h := rn.dev.wholeRows(sid, li, li+1), rn.dev.haloAt(li)
				if rn.dev.rowsFaulted("nohalo") {
					h = 0
				}
				if 2*h >= w {
					rn.dev.refuse(fmt.Sprintf("block %d's centred convolution reads %d rows past each side of a row, "+
						"more than a %d-row submission holds beside one row of its own", li, h, w))
					return false
				}
				if len(stash) < ns*h*e {
					stash = make([]float32, ns*h*e)
				}
				// A block that does not attend reads no key: it runs once,
				// its pieces in order, a recurrent state stepped once.
				first := 1
				if !rn.dev.attendsAt(li) {
					first = 2
				}
				for ph := first; ph <= 2; ph++ {
					rn.dev.setRunPhase(sid, ph)
					for lo := 0; lo < n; lo += w - 2*h {
						cnt := min(w-2*h, n-lo)
						a, b := max(0, lo-h), min(n, lo+cnt+h)
						c := rn.tables(cs.Rows(a, b, n))
						var xs []float32
						switch {
						case h > 0:
							xs = haloCut(keep, x, stash, ns, e, h, a, lo, b, n)
						case ph == 1:
							xs = keep[:copy(keep, rn.dev.streamCut(x, ns, e, lo, cnt, n))]
						default:
							xs = rn.dev.streamCut(x, ns, e, lo, cnt, n)
						}
						rn.dev.sideAtOf(sid, side, a, n)
						if !rn.dev.layersFor(sid, li, li+1, pos+a, b-a, xs, c, nil) {
							return false
						}
						if h > 0 {
							rn.dev.haloRan()
							haloKeep(stash, x, ns, e, h, lo, cnt, n)
						}
						switch {
						case ph == 2 && h > 0:
							haloPut(x, xs, ns, e, lo-a, lo, cnt, b-a, n)
						case ph == 2:
							streamPut(x, xs, ns, e, lo, cnt, n)
						}
					}
				}
			}
			return true
		}()
		if !ok {
			return false
		}
	}
	return true
}

// haloCut is rows [a, b) of every stream of x, a stream-major residual of n
// rows e wide, as a residual of b-a rows in buf: the rows before lo -- a
// piece's halo, which the piece before it has written -- from the block's
// input rows stash kept (haloKeep), h a stream.
func haloCut(buf, x, stash []float32, ns, e, h, a, lo, b, n int) []float32 {
	m, pre := b-a, lo-a
	buf = buf[:ns*m*e]
	for k := range ns {
		d := buf[k*m*e : (k+1)*m*e]
		copy(d[:pre*e], stash[(k*h+h-pre)*e:(k+1)*h*e])
		copy(d[pre*e:], x[(k*n+lo)*e:(k*n+b)*e])
	}
	return buf
}

// haloKeep keeps in stash, h rows a stream, the last h rows of every
// stream of x before row lo+cnt, as they are before rows [lo, lo+cnt) are
// written: the next piece's halo before its own rows. stash's rows before
// lo are the ones it kept for this piece.
func haloKeep(stash, x []float32, ns, e, h, lo, cnt, n int) {
	take := min(cnt, h)
	for k := range ns {
		s := stash[k*h*e : (k+1)*h*e]
		copy(s, s[take*e:])
		copy(s[(h-take)*e:], x[(k*n+lo+cnt-take)*e:(k*n+lo+cnt)*e])
	}
}

// haloPut writes rows [lo, lo+cnt) of every stream of x from a piece of m
// rows whose own rows start at its row off.
func haloPut(x, buf []float32, ns, e, off, lo, cnt, m, n int) {
	for k := range ns {
		copy(x[(k*n+lo)*e:(k*n+lo+cnt)*e], buf[(k*m+off)*e:(k*m+off+cnt)*e])
	}
}

// callRoutes is layersCall's routes: the runs of [lo,hi) for session sid
// and its head, which a call bringing one uses. The runs slice is g.runBuf,
// taken for the call so a decode token allocates none; a concurrent call
// finds it taken and makes its own.
func (g *GPU) callRoutes(sid uint64, lo, hi int, head *nn.Head) ([]run, bool, *devTier) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.lockFault("route")
	rs, ok := g.runsInto(sid, g.runBuf, lo, hi)
	g.runBuf = nil
	hd := g.headOf(sid)
	if head != nil && hd != nil && !g.headUsers[sid] {
		g.useHead(sid)
	}
	return rs, ok, hd
}

func (g *GPU) layersCall(sid uint64, lo, hi, pos, n int, x []float32, cs nn.RopeTables, head *nn.Head) bool {
	rs, ok, hd := g.callRoutes(sid, lo, hi, head)
	// A closure: a chain grows rs by the head's run, which the pool keeps.
	defer func() { g.putRuns(rs) }()
	if !ok {
		return false
	}
	if head != nil && hd == nil {
		return false
	}
	if len(rs) == 0 {
		// An empty range with a head is a real call, not a no-op: model/ makes
		// it under a partial seam (blocks on the host, projection on a device)
		// and reads true as "the logits are filled". Returning true without
		// running would leave the previous token's logits in place.
		if head == nil {
			return true
		}
		return hd.layersFor(sid, lo, hi, pos, n, x, cs, head)
	}
	tail := head
	if head != nil && (rs[len(rs)-1].dev != hd || rs[len(rs)-1].geo != (geoKey{})) {
		// It does not belong to the last run -- another device, or the
		// sliding layers' scratch set, not the one holding the head -- and
		// gets its own submission.
		tail = nil
	}
	// A chunk's last run on the head's device in a set of its own carries
	// the head all the same, folded into the home set's decode scratch
	// (devTier.layersOnce). A token's head reads the decode scratch its
	// last block wrote, another set's, and keeps its own submission; so
	// does a head over every row, whose per-row head is the home set's.
	ride := tail
	if head != nil && !head.RowLogits && n > 1 && rs[len(rs)-1].dev == hd {
		ride = head
	}
	if n > 1 && !rs[0].dev.nonCausalAt(lo) && g.cutsRun(sid, rs, pos, n) {
		if !g.phased(sid, rs, pos, n, x, cs) {
			return false
		}
		if head != nil {
			if g.split {
				cs = nn.RopeTables{cs[0]}
			}
			return headOfLast(hd, sid, hi, pos, n, x, cs, head)
		}
		return true
	}
	if n > batchWidth && oneDevice(rs) && !rs[0].dev.nonCausalAt(lo) && g.streamsExperts(rs) {
		if !g.blocks(sid, rs, pos, n, x, cs) {
			return false
		}
		if head != nil {
			if g.split {
				cs = nn.RopeTables{cs[0]}
			}
			return headOfLast(hd, sid, hi, pos, n, x, cs, head)
		}
		return true
	}
	if n > batchWidth && !rs[0].dev.nonCausalAt(lo) && (g.split || sharesDevice(rs) || g.carriesRows(sid, rs)) {
		// The pieces go one after another: two runs of one device -- at two
		// geometries, or either side of another device's after a block
		// spilled past a full card -- share that device's tier, which the
		// pipeline would drive from two goroutines at once. So does a chunk
		// carrying rows the pipeline does not cut per piece (carriesRows).
		if !g.pieces(sid, rs, pos, n, x, cs, tail) {
			return false
		}
		if head != nil && tail == nil {
			if g.split {
				cs = nn.RopeTables{cs[0]}
			}
			return headOfLast(hd, sid, hi, pos, n, x, cs, head)
		}
		return true
	}
	if n > batchWidth && !rs[0].dev.nonCausalAt(lo) {
		if !g.pipeline(sid, rs, pos, n, x, cs, tail) {
			return false
		}
		if head != nil && tail == nil {
			return headOfLast(hd, sid, hi, pos, n, x, cs, head)
		}
		return true
	}
	if ok, taken := g.chain(sid, &rs, hd, pos, n, x, cs, head, ride); taken {
		return ok
	}
	// Where the whole token is not one chain -- its runs span devices, or a
	// block gathers from row tables, whose ids are read back and rows read in
	// mid-block (cutRun) so its run is issued and not recorded -- each maximal
	// group of consecutive runs on ONE device still is. The residual then
	// crosses the host once a group instead of once a run: a mixture of three
	// linear blocks and one attention block over 40, spread on three cards,
	// is 22 submissions a token unchained and 4 chained. A group that would
	// ride the head is left to the per-run path, the only one that rides one.
	for i := 0; i < len(rs); {
		d := rs[i].dev
		j := i + 1
		// A run whose blocks cannot be a segment at all -- a row table's
		// gather reads its ids back and its rows in mid-block (cutRun) -- is a
		// group of one, so the runs each SIDE of it still group. Giving the
		// whole card up for it left Qwen4 at two chains a token over 14 of its
		// 22 runs, the other 8 submitted one by one.
		if n != 1 || d.blocksChain(rs[i]) {
			for j < len(rs) && rs[j].dev == d && (n != 1 || d.blocksChain(rs[j])) {
				j++
			}
		}
		// Decode only, as chain() is: chainCall switches the scratch set per
		// run before it decides, so asking it about a prompt's rows leaves the
		// set at a decode width and the block is declined for it.
		if n == 1 && j-i > 1 && (j < len(rs) || ride == nil) {
			for _, r := range rs[i:j] {
				if !g.appendCopies(sid, d, r.lo, r.hi, pos, n) {
					return false
				}
			}
			// A decline has staged the copies above, as chain() does before
			// layersChain: the per-run path below stages them again.
			if ok, taken := d.layersChain(sid, rs[i:j], pos, x, cs, nil); taken {
				if !ok {
					return false
				}
				i = j
				continue
			}
		}
		for k := i; k < j; k++ {
			r := rs[k]
			h := (*nn.Head)(nil)
			if k == len(rs)-1 {
				h = ride
			}
			if !g.appendCopies(sid, r.dev, r.lo, r.hi, pos, n) || !r.dev.layersFor(sid, r.lo, r.hi, pos, n, x, r.tables(cs), h) {
				return false
			}
		}
		i = j
	}
	if head != nil && ride == nil {
		// A head-only submission: the blocks are done, x is back on the host,
		// and the device holding the projection takes it from there. A split
		// model's head runs in the global layers' set, with their table.
		if g.split {
			cs = nn.RopeTables{cs[0]}
		}
		return hd.layersFor(sid, hi, hi, pos, n, x, cs, head)
	}
	return true
}

// chain runs a decode token's runs rs, every one on one device, and the
// head's own submission where it would have one, as one chained submission
// (chain.go). taken is false where the token is not one to chain, or the
// device declined it before running anything.
func (g *GPU) chain(sid uint64, rsp *[]run, hd *devTier, pos, n int, x []float32, cs nn.RopeTables, head, ride *nn.Head) (ok, taken bool) {
	rs := *rsp
	apart := head != nil && ride == nil
	if n != 1 || len(rs) < 2 && !apart || apart && hd != rs[0].dev {
		return false, false
	}
	d := rs[0].dev
	for _, r := range rs[1:] {
		if r.dev != d {
			return false, false
		}
	}
	for _, r := range rs {
		if !g.appendCopies(sid, d, r.lo, r.hi, pos, n) {
			return false, true
		}
	}
	if apart {
		hi := rs[len(rs)-1].hi
		*rsp = append(rs, run{dev: hd, lo: hi, hi: hi, split: g.split})
		rs = *rsp
	}
	ok, taken = d.layersChain(sid, rs, pos, x, cs, head)
	if apart {
		*rsp = rs[:len(rs)-1]
	}
	return ok, taken
}

// cutsRun reports whether rows [pos, pos+n) of session sid over runs rs are
// wider than a device submits whole and its pieces would cut one of its
// bidirectional runs or a block's centred convolution (GPU.phased).
func (g *GPU) cutsRun(sid uint64, rs []run, pos, n int) bool {
	w := batchWidth
	for _, rn := range rs {
		w = min(w, rn.dev.wholeRows(sid, rn.lo, rn.hi))
	}
	if n <= w {
		return false
	}
	if rs[0].dev.piecesCutRun(sid, pos, n, w) {
		return true
	}
	for _, rn := range rs {
		if rn.dev.centredIn(rn.lo, rn.hi) {
			return true
		}
	}
	return false
}

// headOfLast is the head's own submission after a call of n rows cut into
// pieces wider than one submission takes: a head over the last row is
// handed that row alone, as a head-only call cut within a device hands it
// (devTier.layersCall). The whole call's rows would exceed the batched
// width, be refused after every block had run, and send the call round
// again a row at a time. A head over every row (RowLogits) keeps its rows.
func headOfLast(hd *devTier, sid uint64, hi, pos, n int, x []float32, cs nn.RopeTables, head *nn.Head) bool {
	if head.RowLogits || n <= 1 {
		return hd.layersFor(sid, hi, hi, pos, n, x, cs, head)
	}
	// The last row of every stream: a residual of several is stream-major.
	ns := hd.streams()
	e := len(x) / n / ns
	return hd.layersFor(sid, hi, hi, pos+n-1, 1, hd.streamCut(x, ns, e, n-1, 1, n), cs.Rows(n-1, n, n), head)
}

// carriesRows reports that a chunk of session sid over runs rs carries rows
// beside the residual's one stream -- several streams, laid out stream-major,
// or per-row inputs -- which GPU.pieces cuts per piece (streamCut, sideAtOf)
// and GPU.pipeline does not: it cuts the residual as rows of one stream and
// stages no inputs, and synth-gemma3n's 600-row prompt over two cards stood
// at NMSE 1.99 from the CPU's.
func (g *GPU) carriesRows(sid uint64, rs []run) bool {
	for _, r := range rs {
		if r.dev.streams() > 1 {
			return true
		}
		if s := r.dev.sideOf(sid); len(s.ple) > 0 || len(s.cut) > 0 {
			return true
		}
	}
	return false
}

// putRuns hands layersCall's runs slice back for the next call.
func (g *GPU) putRuns(rs []run) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.runBuf = rs
}

// PrepHead uploads the output norm and the vocabulary projection onto the
// device that holds the last block, so that it can ride that block's
// submission instead of paying a crossing of its own.
//
// The tail first, then any other device, and never the host while a card has
// room: when the tail is full, Layers issues the head as its own submission on
// whichever device holds it, one more crossing against a vocab x NEmbd matvec
// on the CPU. Later devices are asked before earlier ones, since the head runs
// after the last block.
func (g *GPU) PrepHead(h *nn.Head) bool { return g.prepHead(0, h) }

// giveHeadBack gives back the head d's decode scratch holds.
func (g *devTier) giveHeadBack() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.giveBackHead(g.bs)
}

// prepHead is PrepHead for session sid.
func (g *GPU) prepHead(sid uint64, h *nn.Head) bool {
	if h == nil {
		return false
	}
	done, ok := g.admit(h.Model, "output projection")
	if !ok {
		return false
	}
	defer done()
	// Placed already, by another instance of this model: one head serves them all,
	// and placing a second on another card would orphan the first.
	hd := g.headFor(sid)
	if hd != nil && hd.HeadResident() {
		if !hd.joinHead(h) {
			return false
		}
		g.takeHead(sid)
		return true
	}
	order := g.fromTail()
	plan := homePlan(order, h)
	for _, d := range order {
		if plan == nil || !d.headScratch(plan) {
			continue
		}
		ok := d.PrepHead(h)
		if ok {
			ok = d.keepHead(h, true)
		} else {
			ok = d.headFromSpace(h)
		}
		if ok {
			g.headOn(sid, d)
			return true
		}
	}
	return false
}

// fromTail is the tail device and every device after it, wrapping round,
// for a caller not holding g.mu: nil without a tail.
func (g *GPU) fromTail() []*devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	t := g.tail()
	if t == nil {
		return nil
	}
	order := []*devTier{t}
	at := -1
	for i, d := range g.devs {
		if d == t {
			at = i
		}
	}
	order = append(order, g.devs[at+1:]...)
	return append(order, g.devs[:at]...)
}

// headOn makes d the tier's projection and session sid's, for a caller not
// holding g.mu.
func (g *GPU) headOn(sid uint64, d *devTier) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.lockFault("head")
	g.head = d
	delete(g.headRoute, sid)
	g.useHead(sid)
}

// yieldSpace unjoins the blocks of d's expert page space so the head can
// take its room, for a caller not holding d.mu: false without a space.
func (d *devTier) yieldSpace() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.space == nil {
		return false
	}
	for _, l := range d.spaceLayers() {
		d.unjoin(l)
	}
	d.dropGraph()
	return true
}

// headFromSpace places the head where it did not fit beside the card's
// expert page space: the head is read every token, an expert page at its
// selection rate, so the space gives its room back and is made again from
// what the head leaves (respace), its blocks' forms those placement made
// (spaceClass.formed).
func (d *devTier) headFromSpace(h *nn.Head) bool {
	if !d.yieldSpace() {
		return false
	}
	if !d.keepHead(h, d.PrepHead(h)) {
		return false
	}
	d.mu.Lock()
	d.SpaceYields++
	d.mu.Unlock()
	return true
}

// keepHead sizes the space once head h has its room (respace), placed
// saying whether PrepHead placed it. Blocks outrank the head: one that
// leaves a block on its plain bank no room for its forms there is given
// back. A head with no other device (nn.Head.NoCPU) forms those blocks
// first, as PrepHead refused it beside blocks not formed there yet, which
// its admission could not count, and tries once more; refused again, the
// engine's next try, a block streamed for it, counts them. A head not
// placed leaves the space made again from its room.
func (d *devTier) keepHead(h *nn.Head, placed bool) bool {
	why := ""
	if placed {
		if why = d.respace(); why == "" {
			return true
		}
		d.giveHeadBack()
	}
	if h.NoCPU {
		var ls []*layer
		ls, why = d.formUncached()
		if len(ls) > 0 && why == "" {
			if !d.PrepHead(h) {
				d.respace()
				return false
			}
			if why = d.respace(); why == "" {
				return true
			}
			d.giveHeadBack()
		}
	}
	if why != "" {
		d.declineHead("the output projection leaves a block no room for its forms: " + why)
	}
	d.respace()
	return false
}

// formUncached forms the plain banks of d's streamed blocks no cache
// holds, for a caller not holding d.mu: the blocks, and why one has no room
// for its forms.
func (d *devTier) formUncached() (ls []*layer, why string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	ls = d.uncachedStreams()
	if len(ls) > 0 {
		why = d.formPlain(ls)
	}
	return ls, why
}

// declineHead records the head declined on d for why, for a caller not
// holding d.mu.
func (d *devTier) declineHead(why string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.Declined++
	d.fail(why)
}

// SizeSpaces is nn.SpaceSizer: respace on every device.
func (g *GPU) SizeSpaces() {
	for _, d := range g.devs {
		d.respace()
	}
}

// sizeDue sizes d's page space where it is due (spaceDue), for a caller
// not holding d.mu.
func (d *devTier) sizeDue() (roomless string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.spaceDue() {
		return d.sizeSpace()
	}
	return ""
}

// respace sizes the card's expert page space where it is still to be
// sized (spaceDue): once the head has its room, where the placement's
// close left the seed for it (endPlacement), or again where a charge after
// it gave the space back (a buffer makes its room as every buffer does,
// dropCaches). It returns why a block it left on its plain bank has no
// forms there (sizeSpace).
func (d *devTier) respace() (roomless string) {
	roomless = d.sizeDue()
	if !d.NoStreamWarm {
		d.warmStreams(false)
	}
	return roomless
}

// EmbedRows gathers the input rows on the device that holds the head
// (nn.EmbedDevice); false when that device does not gather them.
//
// The head's device gathers inside its next submission, which is the chunk's
// first only when it also holds block 0; on any other placement it gathers
// them at once and reads them back, and block 0's device uploads them as the
// residual crosses between cards (layersFor).
func (g *GPU) EmbedRows(ids []int32, pos int, dst []float32) bool {
	return g.embedRows(0, ids, pos, dst)
}

// embedAt is session sid's projection's device and the device running
// block 0, where the chunk's first submission goes, for a caller not
// holding g.mu.
func (g *GPU) embedAt(sid uint64) (hd, first *devTier) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.headOf(sid), g.at(sid, 0)
}

// embedRows is EmbedRows for session sid: the promise is the session's, and
// only its next submission gathers it.
func (g *GPU) embedRows(sid uint64, ids []int32, pos int, dst []float32) bool {
	hd, first := g.embedAt(sid)
	if hd == nil {
		return false
	}
	v := hd.as(sid)
	if v == nil {
		return false
	}
	defer v.done()
	if !v.EmbedRows(ids, pos, dst) {
		return false
	}
	if first != hd {
		// nil is no submission's x: this materializes.
		if _, ok := v.takeEmbed(nil); !ok {
			return false
		}
	}
	return true
}

// homeGeom is the plan of d's home scratch, for a caller not holding d.mu:
// false without one.
func (d *devTier) homeGeom() (p nn.LayerPlan, ok bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if hb := d.homeScratch(); hb != nil {
		return hb.p, true
	}
	return p, false
}

// homePlan is the plan the projection's scratch is built from: the home
// geometry set's (geomsets.go) of the first of ds holding one, and h's own
// where none does -- every block on the CPU device, or of another set's
// geometry.
func homePlan(ds []*devTier, h *nn.Head) *nn.LayerPlan {
	for _, d := range ds {
		if d == nil {
			continue
		}
		if p, ok := d.homeGeom(); ok {
			return &p
		}
	}
	if h.Plan == nil || !h.Plan.HomeGeom() {
		return nil
	}
	p := *h.Plan
	return &p
}

// tail is the device holding the highest-numbered block. Callers hold g.mu.
func (g *GPU) tail() *devTier {
	best, at := (*devTier)(nil), -1
	for li, d := range g.own {
		if li > at {
			best, at = d, li
		}
	}
	return best
}

// HeadDevice is the index into Placed() of the device holding the output
// projection, or -1 when it is on the CPU. It lets a gate assert which
// device, which HeadResident cannot.
func (g *GPU) HeadDevice() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.head == nil {
		return -1
	}
	return g.head.ord
}

// HeadResident reports whether the output projection is on a device.
func (g *GPU) HeadResident() bool {
	g.mu.Lock()
	d := g.head
	g.mu.Unlock()
	return d != nil && d.HeadResident()
}

// MigrateRec is migrateRec for the zero session: a caller that never attached.
func (g *GPU) MigrateRec(li int, conv, state []float32, toDevice bool) bool {
	return g.migrateRec(0, li, conv, state, toDevice)
}

// migrateRec routes block li's recurrent summary to the device that holds it.
func (g *GPU) migrateRec(sid uint64, li int, conv, state []float32, toDevice bool) bool {
	d := g.deviceAt(sid, li)
	if d == nil {
		return false // the block is on the CPU; there is nothing to move
	}
	return d.migrateRec(sid, li, conv, state, toDevice)
}

// PublishKV names block li's page of the zero session by key, on the device
// holding the block (nn.KVShareDevice).
func (g *GPU) PublishKV(li, page int, key string) bool { return g.publishKV(0, li, page, key) }

// MapKV puts the page key names into the zero session's page of block li.
func (g *GPU) MapKV(li, page int, key string, end int) bool { return g.mapKV(0, li, page, key, end) }

// SnapRec, HasRec and LoadRec are the zero session's restore points of
// block li, on the device holding it (nn.RecShareDevice).
func (g *GPU) SnapRec(li, n int, key string) bool { return g.recShare(0, li, n, key, 0) }
func (g *GPU) HasRec(li int, key string) bool     { return g.recShare(0, li, 0, key, 1) }
func (g *GPU) LoadRec(li int, key string) bool    { return g.recShare(0, li, 0, key, 2) }

// SnapRecs and PublishKVs are the zero session's batches (nn.RecShareDevice,
// nn.KVShareDevice).
func (g *GPU) SnapRecs(lis []int32, n int, key string) bool { return g.snapRecs(0, lis, n, key) }
func (g *GPU) PublishKVs(lis, pages []int32, keys []string) bool {
	return g.publishKVsBatch(0, lis, pages, keys)
}

// ownerOf is the device session sid runs every block of lis on, nil when
// they are spread over more than one (or one is on the CPU). Each of lis
// is a history key (histKey), of the block holding it.
func (g *GPU) ownerOf(sid uint64, lis []int32) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	var d *devTier
	for _, li := range lis {
		o := g.at(sid, keyBlock(int(li)))
		if o == nil || d != nil && o != d {
			return nil
		}
		d = o
	}
	return d
}

func (g *GPU) snapRecs(sid uint64, lis []int32, n int, key string) bool {
	if d := g.ownerOf(sid, lis); d != nil {
		return d.snapRecs(sid, lis, n, key)
	}
	for _, li := range lis {
		if !g.recShare(sid, int(li), n, key, 0) {
			return false
		}
	}
	return true
}

func (g *GPU) publishKVsBatch(sid uint64, lis, pages []int32, keys []string) bool {
	if d := g.ownerOf(sid, lis); d != nil {
		if !d.publishKVsBatch(sid, lis, pages, keys) {
			return false
		}
		for i := range lis {
			g.shareCopies(sid, int(lis[i]), int(pages[i]), keys[i], -1)
		}
		return true
	}
	ok := true
	for i := range lis {
		if !g.publishKV(sid, int(lis[i]), int(pages[i]), keys[i]) {
			ok = false
		}
	}
	return ok
}

func (g *GPU) recShare(sid uint64, li, n int, key string, op int) bool {
	d := g.deviceAt(sid, li)
	return d != nil && d.recShareCall(sid, li, n, key, op)
}

func (g *GPU) publishKV(sid uint64, li, page int, key string) bool {
	d := g.deviceAt(sid, keyBlock(li))
	if d == nil {
		return g.shareHostCopy(sid, li, page, key, -1)
	}
	if !d.publishKVs(sid, li, page, key) {
		return false
	}
	g.shareCopies(sid, li, page, key, -1)
	return true
}

// SharePage is the zero session's page of block li on the device holding it
// (nn.KVShareDevice).
func (g *GPU) SharePage(li int) int { return g.kvPageOf(0, li) }

func (g *GPU) kvPageOf(sid uint64, li int) int {
	d := g.deviceAt(sid, keyBlock(li))
	if d == nil {
		return g.hostCopyPage(sid, li)
	}
	return d.kvPageOf(sid, li)
}

func (g *GPU) mapKV(sid uint64, li, page int, key string, end int) bool {
	d := g.deviceAt(sid, keyBlock(li))
	if d == nil {
		return g.shareHostCopy(sid, li, page, key, end)
	}
	return d.mapKVs(sid, li, page, key, end) && g.shareCopies(sid, li, page, key, end)
}

// MigrateKV is migrateKV for the zero session: a caller that never attached.
func (g *GPU) MigrateKV(li int, k, v []float32, pos int, toDevice bool) bool {
	return g.migrateKV(0, li, k, v, pos, toDevice)
}

// migrateKV moves block li's attention history between host and device. Only
// the device holding that block can answer.
func (g *GPU) migrateKV(sid uint64, li int, k, v []float32, pos int, toDevice bool) bool {
	return g.migrateKVFrom(sid, li, 0, k, v, pos, toDevice)
}

// MigrateKVRange is migrateKVFrom for the zero session (nn.KVRangeMigrator).
func (g *GPU) MigrateKVRange(li, from, pos int, k, v []float32, toDevice bool) bool {
	return g.migrateKVFrom(0, li, from, k, v, pos, toDevice)
}

// kvDest is the device block li's history moves to for session sid, for a
// caller not holding g.mu: the block's own, or with none and toDevice, the
// card a move staged it on (staged).
func (g *GPU) kvDest(sid uint64, li int, toDevice bool) (d *devTier, staged bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if d = g.at(sid, li); d == nil && toDevice && g.staged[li] != nil {
		return g.staged[li], true
	}
	return d, false
}

// stagesFor says a move staged block li on d for session sid, for a caller
// not holding d.mu.
func (d *devTier) stagesFor(sid uint64, li int) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	s, ok := d.stagedFor[li]
	return ok && s == sid
}

// migrateKVFrom is migrateKV of positions [from, pos): a history moved in
// two parts, the first copied ahead of a move's commit. A block on the CPU
// that a move staged on a card for session sid (stageBlock) takes its
// history there while the session still runs it on the CPU.
func (g *GPU) migrateKVFrom(sid uint64, li, from int, k, v []float32, pos int, toDevice bool) bool {
	d, staged := g.kvDest(sid, li, toDevice)
	if d == nil {
		return false // the block is on the CPU; there is nothing to move
	}
	if staged && !d.stagesFor(sid, li) {
		return false
	}
	if !d.migrateKVFrom(sid, li, from, k, v, pos, toDevice, staged) {
		return false
	}
	return !toDevice || staged || g.refreshTo(sid, li, 0, pos)
}

// refreshTo brings session sid's copies of block li's history to the pos
// positions of sequence base a migration wrote on the block's device.
func (g *GPU) refreshTo(sid uint64, li, base, pos int) bool {
	d := g.deviceAt(sid, li)
	d.mu.Lock()
	P := 0
	if d.kvp != nil {
		P = d.kvp.p
	}
	d.mu.Unlock()
	if P == 0 || pos <= 0 {
		return true
	}
	return g.refreshCopies(sid, li, seqID{sid, base}, 0, (pos+P-1)/P, pos)
}

// MigrateHistory is migrateHistory for the zero session.
func (g *GPU) MigrateHistory(li, h int, e []float32, pos int, toDevice bool) bool {
	return g.migrateHistory(0, li, h, e, pos, toDevice)
}

// migrateHistory moves block li's history h past its rows between host and
// device, on the device holding the block.
func (g *GPU) migrateHistory(sid uint64, li, h int, e []float32, pos int, toDevice bool) bool {
	d := g.deviceAt(sid, li)
	if d == nil || !d.migrateHistory(sid, li, h, e, pos, toDevice) {
		return false
	}
	return !toDevice || g.refreshTo(sid, li, 0, pos)
}

// PerSequenceKV reports that every device holding a block pages its history
// (nn.SeqKVDevice); a mixed tier answers false and migrates in the flat layout.
func (g *GPU) PerSequenceKV() bool {
	// On the stack for any machine's count of devices.
	var arr [16]*devTier
	ds := g.holding(arr[:0])
	for _, d := range ds {
		if !d.PerSequenceKV() {
			return false
		}
	}
	return len(ds) > 0
}

// MigrateKVSeq is migrateKVSeq for the zero session: a caller that never attached.
func (g *GPU) MigrateKVSeq(li, base int, k, v []float32, pos int, toDevice bool) bool {
	return g.migrateKVSeq(0, li, base, k, v, pos, toDevice)
}

// migrateKVSeq routes to the device holding block li; see devTier.MigrateKVSeq.
func (g *GPU) migrateKVSeq(sid uint64, li, base int, k, v []float32, pos int, toDevice bool) bool {
	d := g.deviceAt(sid, li)
	if d == nil || !d.migrateKVSeq(sid, li, base, k, v, pos, toDevice) {
		return false
	}
	return !toDevice || g.refreshTo(sid, li, base, pos)
}

// owners appends to buf every distinct device session sid runs a block on.
// A decode step reserves through it every token once blocks span two
// devices, so the caller passes a stack array and nothing reaches the heap
// below that many devices.
func (g *GPU) owners(sid uint64, buf []*devTier) []*devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	for li := range g.own {
		if d := g.at(sid, li); d != nil && !slices.Contains(buf, d) {
			buf = append(buf, d)
		}
	}
	return buf
}

// callDevs is owners and the device running session sid's projection: the
// devices a call of sid's runs on.
func (g *GPU) callDevs(sid uint64, buf []*devTier) []*devTier {
	buf = g.owners(sid, buf)
	g.mu.Lock()
	defer g.mu.Unlock()
	if h := g.headOf(sid); h != nil && !slices.Contains(buf, h) {
		buf = append(buf, h)
	}
	return buf
}

// stepDevs appends to buf the devices a step of session sid, with sessions
// sids' rows beside its own, runs on (callDevs) and those whose pages it may
// send out to make room: the devices spending one's pool (fromPeers). With
// copies, every device holding a copy of a history too (hostCopies). A card
// a page is copied from (fastestHolder) is not among them: the copy reads it
// under its g.mu, which a staging there holds across each change it makes
// (prepLayer, prewarmKV), and a holder whose g.mu is held is passed over.
func (g *GPU) stepDevs(sid uint64, sids []uint64, copies bool, buf []*devTier) []*devTier {
	buf = g.callDevs(sid, buf)
	for i, o := range sids {
		if o != sid && (i == 0 || sids[i-1] != o) {
			buf = g.callDevs(o, buf)
		}
	}
	add := func(d *devTier) {
		if !slices.Contains(buf, d) {
			buf = append(buf, d)
		}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, d := range buf[:len(buf):len(buf)] {
		for _, p := range d.peers {
			add(p.dv)
		}
	}
	if copies {
		for _, d := range g.devs {
			if d.copyN.Load() != 0 {
				add(d)
			}
		}
	}
	return buf
}

// holding is holders for a caller not holding g.mu.
func (g *GPU) holding(buf []*devTier) []*devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.holders(buf)
}

// holders appends to buf every distinct device holding a copy of a block:
// the blocks' own and every session's routes. Callers hold g.mu.
func (g *GPU) holders(buf []*devTier) []*devTier {
	for _, d := range g.own {
		if d != nil && !slices.Contains(buf, d) {
			buf = append(buf, d)
		}
	}
	for _, r := range g.route {
		for _, d := range r {
			if !slices.Contains(buf, d) {
				buf = append(buf, d)
			}
		}
	}
	return buf
}

// ownersStack is the stack array owners fills: more devices than this
// allocate, fewer do not.
const ownersStack = 16

// ReserveKVSeqs is reserveKVSeqs for the zero session: a caller that never attached.
func (g *GPU) ReserveKVSeqs(bases, ends []int) bool {
	return g.reserveKVSeqs(0, bases, ends)
}

// reserveKVSeqs asks every device holding a block; see devTier.ReserveKVSeqs.
func (g *GPU) reserveKVSeqs(sid uint64, bases, ends []int) bool {
	g.resetCause(sid, true)
	var buf [ownersStack]*devTier
	for _, d := range g.owners(sid, buf[:0]) {
		if !d.reserveKVSeqs(sid, bases, ends) {
			return false
		}
	}
	return true
}

// ReserveKV is reserveKV for the zero session: a caller that never attached.
func (g *GPU) ReserveKV(pos int) bool {
	return g.reserveKV(0, pos, false)
}

// ReserveKVKept is ReserveKV answered by growth alone: no history goes to
// host memory for it (nn.HistoryKeeper).
func (g *GPU) ReserveKVKept(pos int) bool {
	return g.reserveKV(0, pos, true)
}

// HistoryBack is historyBack for the zero session: a caller that never
// attached.
func (g *GPU) HistoryBack() bool {
	return g.historyBack(0)
}

// historyBack brings session sid's history in host memory back onto every
// device holding a block, and reports whether none is left there
// (devTier.historyBack).
func (g *GPU) historyBack(sid uint64) bool {
	var buf [ownersStack]*devTier
	back := true
	for _, d := range g.owners(sid, buf[:0]) {
		back = d.historyBack(sid) && back
	}
	return back
}

// HistoryAway is historyAway for the zero session.
func (g *GPU) HistoryAway() int { return g.historyAway(0) }

// historyAway is the most pages of session sid's history, per block, any
// device holding a block keeps in host memory.
func (g *GPU) historyAway(sid uint64) int {
	var buf [ownersStack]*devTier
	n := 0
	for _, d := range g.owners(sid, buf[:0]) {
		n = max(n, d.historyAway(sid))
	}
	return n
}

// reserveKV makes every device that holds a block able to take `pos` positions.
// It is all or nothing: the caller is about to migrate a whole prefix, and a
// partial reservation would leave one sequence split across two tiers at two
// different depths.
func (g *GPU) reserveKV(sid uint64, pos int, keep bool) bool {
	g.resetCause(sid, true)
	var buf [ownersStack]*devTier
	var refused *devTier
	for _, d := range g.owners(sid, buf[:0]) {
		if !d.reserveKV(sid, pos, keep) {
			refused = d
			break
		}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.refused == nil {
		g.refused = map[uint64]*devTier{}
	}
	g.refused[sid] = refused
	return refused == nil
}

// TrimKV is trimKV for the zero session: a caller that never attached.
func (g *GPU) TrimKV(pos int) bool {
	return g.trimKV(0, pos)
}

// sessDevs is every device running one of session sid's blocks, for a
// caller not holding g.mu.
func (g *GPU) sessDevs(sid uint64) map[*devTier]bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	ds := map[*devTier]bool{}
	for li := range g.own {
		if d := g.at(sid, li); d != nil {
			ds[d] = true
		}
	}
	return ds
}

// trimKV shrinks the history on every device that holds a block to the smallest
// capacity that holds pos, where the caller is that device's only session. See
// devTier.TrimKV.
func (g *GPU) trimKV(sid uint64, pos int) bool {
	ds := g.sessDevs(sid)
	trimmed := false
	for d := range ds {
		trimmed = d.trimKV(sid, pos) || trimmed
	}
	return trimmed
}

// RoomGen moves whenever any device may have gained room -- memory given back,
// or a budget raised -- so a caller holding blocks on the host knows when
// offering them again could succeed, without offering them every token. A
// pool another tier spends too (WithPoolRegistry) counts: another model on
// the card giving its bytes back is room here.
func (g *GPU) RoomGen() uint64 {
	var n uint64
	for _, d := range g.devs {
		n += d.roomGen.Load()
	}
	for _, p := range g.pools {
		n += p.gen.Load()
	}
	return n
}

// RoomAsked is nn.RoomAsker: the least block li's last offer asked of any
// card here, and whether one was offered it.
func (g *GPU) RoomAsked(li int) (uint64, bool) {
	var least uint64
	seen := false
	for _, d := range g.devs {
		d.mu.Lock()
		n, ok := d.asked[li]
		d.mu.Unlock()
		if ok && (!seen || n < least) {
			least, seen = n, true
		}
	}
	return least, seen
}

// FormOptional is nn.OptionalFormer: every card that gave a rows' walk back
// or withheld one for room forms them again (formRowWalks), each in the room
// its blocks, its page space and the history's next growth leave; one still
// short of it is owed again at the next room report.
func (g *GPU) FormOptional() {
	for _, d := range g.devs {
		d.formOwed()
	}
}

// formOwed is FormOptional on d, for a caller not holding d.mu.
func (d *devTier) formOwed() {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.walksOwed && !d.spaceDue() {
		d.walksOwed = false
		d.formRowWalks()
	}
}

// Refused is refused for the zero session: a caller that never attached.
func (g *GPU) Refused() []int { return g.refusedBlocks(0) }

// refusedBlocks lists the blocks session sid runs on the device whose last
// ReserveKV for sid refused, or nothing when it did not, so a caller making
// room takes from that device rather than from whichever card holds the
// highest block -- and not a block sid runs elsewhere, on its own copy.
func (g *GPU) refusedBlocks(sid uint64) []int {
	g.mu.Lock()
	defer g.mu.Unlock()
	r := g.refused[sid]
	if r == nil {
		return nil
	}
	var out []int
	for li := range g.own {
		if g.at(sid, li) == r {
			out = append(out, li)
		}
	}
	return out
}

// ReleaseLayers is releaseLayers for the zero session: a caller that never attached.
func (g *GPU) ReleaseLayers(lo, hi int) {
	g.releaseLayers(0, lo, hi, true, nil)
}

// ReleaseLayersHome is ReleaseLayers handing home every page the cards give
// up that they name for the prefix cache (nn.KVHomeDevice).
func (g *GPU) ReleaseLayersHome(lo, hi int, home nn.Homer) {
	g.releaseLayers(0, lo, hi, true, home)
}

// UploadKV writes the zero session's page of block li from rows and names
// it there (nn.KVHomeDevice).
func (g *GPU) UploadKV(li, page int, key string, k, v []float32, end int) bool {
	return g.uploadKV(0, li, page, key, k, v, end)
}

func (g *GPU) uploadKV(sid uint64, li, page int, key string, k, v []float32, end int) bool {
	d := g.deviceAt(sid, keyBlock(li))
	return d != nil && d.uploadKV(sid, li, page, key, k, v, end)
}

// ReleaseForms is nn.FormReleaser: ReleaseLayers with the blocks' code let go.
func (g *GPU) ReleaseForms(lo, hi int) {
	g.releaseLayers(0, lo, hi, false, nil)
}

// releaseLayers hands blocks [lo, hi) back to the host for the calling
// session. A block another session still has history on stays where it is,
// with its route: only this session's history goes (devTier.leaveLayers).
//
// Only the devices that owned something in the range are told, because a
// release drops the captured recording and an untouched device would pay a
// re-capture for nothing. The next offer starts at the device holding the
// block below it (from), so the room the release freed is offered first.
// keep leaves a released block's code on its device (devTier.releaseBlock).
func (g *GPU) releaseLayers(sid uint64, lo, hi int, keep bool, home nn.Homer) {
	g.settle()
	touched := g.leaveRoutes(sid, lo, hi)
	gone := map[*devTier][]int{}
	for d := range touched {
		gone[d] = d.leaveLayers(sid, lo, hi, keep, home)
		d.framesMu.Lock()
		fs := make([]*jlm.File, 0, len(d.frames.by))
		for f := range d.frames.by {
			fs = append(fs, f)
		}
		d.framesMu.Unlock()
		for _, f := range fs {
			d.sizeFrames(f)
		}
	}
	g.dropLeft(sid, lo, hi, touched, gone)
	g.noteCopies(sid)
}

// leaveRoutes marks session sid's blocks [lo,hi) left on their devices,
// for a caller not holding g.mu, and returns those devices.
func (g *GPU) leaveRoutes(sid uint64, lo, hi int) map[*devTier]bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.spillFrom != nil && g.spillLi >= lo && g.spillLi < hi {
		g.spillFrom = nil
	}
	touched := map[*devTier]bool{}
	for li := lo; li < hi; li++ {
		if d := g.at(sid, li); d != nil {
			touched[d] = true
			if g.left == nil {
				g.left = map[uint64]map[int]*devTier{}
			}
			if g.left[sid] == nil {
				g.left[sid] = map[int]*devTier{}
			}
			g.left[sid][li] = d
		}
	}
	return touched
}

// dropLeft forgets session sid's routes for blocks [lo,hi), the copies
// each touched device let go (gone) and the projections they no longer
// hold, for a caller not holding g.mu.
func (g *GPU) dropLeft(sid uint64, lo, hi int, touched map[*devTier]bool, gone map[*devTier][]int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	for li := lo; li < hi; li++ {
		delete(g.route[sid], li)
	}
	if len(g.route[sid]) == 0 {
		delete(g.route, sid)
	}
	for d, lis := range gone {
		for _, li := range lis {
			g.dropCopy(li, d)
		}
	}
	if g.head != nil && touched[g.head] && !g.head.HeadResident() {
		g.head = nil
	}
	for o, r := range g.headRoute {
		if touched[r] && !r.HeadResident() {
			delete(g.headRoute, o)
		}
	}
}

// Placed reports how many blocks each device holds, fastest device first.
// It is not Stats.Blocks, which counts blocks run and grows with every token.
func (g *GPU) Placed() []int {
	out := make([]int, len(g.devs))
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, d := range g.own {
		out[d.ord]++
	}
	return out
}

// Crossings is how many times a token's residual stream has to come back to the
// host because the next block is on a different DEVICE. A device holds one
// contiguous run of blocks (prepLayer), so it is (devices holding a block - 1).
//
// It was (runs - 1), and runsInto cuts a run at a change of scratch set as well
// as at a change of device: on a hybrid attending at one geometry and
// recurring at another that counted a set boundary inside one card as a change
// of device. A 40-block model whose every fourth block attends read 20 of
// them with every block on the cards, and one with every block on a single
// card reads 3 for four blocks -- see SetChanges, which is the figure those
// were.
func (g *GPU) Crossings() int {
	rs, ok := g.tokenRuns()
	if !ok || len(rs) == 0 {
		return 0
	}
	n := 0
	for i := 1; i < len(rs); i++ {
		if rs[i].dev != rs[i-1].dev {
			n++
		}
	}
	return n
}

// SetChanges is how many of a token's submission boundaries are a change of
// scratch set inside one device rather than a change of device: a model whose
// blocks attend at more than one geometry runs each geometry in its own set
// (geomsets.go), and a set boundary cuts the run as a device boundary does.
// Chained (chain.go) the boundary is a segment of one submission and the
// residual stays on the card; declined, each run is its own submission, read
// back and uploaded again like a device change.
func (g *GPU) SetChanges() int {
	rs, ok := g.tokenRuns()
	if !ok || len(rs) == 0 {
		return 0
	}
	n := 0
	for i := 1; i < len(rs); i++ {
		if rs[i].dev == rs[i-1].dev {
			n++
		}
	}
	return n
}

// tokenRuns is the runs a token's placed blocks take, false where some block
// below the highest placed one is on no device.
func (g *GPU) tokenRuns() ([]run, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	hi := -1
	for li := range g.own {
		if li > hi {
			hi = li
		}
	}
	return g.runs(0, hi+1)
}

// ReleasesHostPage asks whichever device took block li. A block no device owns
// is not released.
func (g *GPU) ReleasesHostPage(li int) bool { return g.releasesHostPage(0, li) }

// releasesHostPage is ReleasesHostPage of the device session sid runs block
// li on.
func (g *GPU) releasesHostPage(sid uint64, li int) bool {
	d := g.deviceAt(sid, li)
	if d == nil {
		return false
	}
	return d.ReleasesHostPage(li)
}

// HoldsExperts is nn.ExpertHolder: whether the device holding block li holds
// its routed bank, so the host may give the bank's expert pages back. A
// streamed or hybrid block holds none of it.
func (g *GPU) HoldsExperts(li int) bool { return g.holdsExperts(0, li) }

// holdsExperts is HoldsExperts of the device session sid runs block li on.
func (g *GPU) holdsExperts(sid uint64, li int) bool {
	d := g.deviceAt(sid, li)
	if d == nil {
		return false
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	l, ok := d.layers[li]
	return ok && l.stream == nil
}

// CacheCoverage is, for every block with an expert cache, the share of its
// counted selections that its hottest slots' worth of experts carry, at the
// cache's size and at twice it: how much each block's routing a cache of
// that size can hold, and what a bigger one would add. A measurement for
// sizing caches by block; nil without caches. Not on a token's path.
func (g *GPU) CacheCoverage() (at, twice []float64) {
	for _, d := range g.devs {
		at, twice = d.coverage(at, twice)
	}
	return at, twice
}

// coverage appends CacheCoverage's fractions for d's cached blocks, for a
// caller not holding d.mu.
func (d *devTier) coverage(at, twice []float64) ([]float64, []float64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, l := range d.layers {
		if l == nil || l.stream == nil || !l.stream.cached() || len(l.stream.heat) == 0 {
			continue
		}
		h := append([]uint32(nil), l.stream.heat...)
		slices.SortFunc(h, func(a, b uint32) int { return int(b) - int(a) })
		var tot, c1, c2 float64
		n := l.stream.class().n / max(l.stream.sp.classMembers(l.stream.cls), 1)
		for i, v := range h {
			tot += float64(v)
			if i < n {
				c1 += float64(v)
			}
			if i < 2*n {
				c2 += float64(v)
			}
		}
		if tot > 0 {
			at, twice = append(at, c1/tot), append(twice, c2/tot)
		}
	}
	return at, twice
}
