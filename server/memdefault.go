package server

import (
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/nn"
)

// DefaultMemoryPolicy spends memory on what drives tok/s and TTFT
// (.notes/design/memory-watch-policy.md):
//
//   - room a discrete card holds stably goes to the models that list it,
//     the hottest first: each one's budget there grows by what its blocks
//     off the card and their history take, and the blocks are placed, the
//     lowest first, so a mixture's dense blocks, attention and the head go
//     before its routed bank;
//   - pressure gives back what this policy grew, the coldest model first,
//     an idle model's blocks moving to the CPU at once and a running one's
//     at its next step;
//   - the host's stable room, once it moved by hostBand since the last
//     re-division, re-divides the host between the models, so their page
//     budgets grow until decode reads no container pages;
//   - a promotion is measured: decode slower by more than revertMargin over
//     trialTokens moves its blocks back and gives its growth up, and that
//     model is not promoted onto that card again while it is loaded;
//   - a model whose requests have all ended takes back the blocks
//     relocation sent home for their history's room, within the budget it
//     holds, stated or not, its spare sessions closed to make them room
//     (reclaimOwed): no reading of a card shows the room history gave back;
//   - a model whose load found no room on its card for a context, and runs
//     on the CPU with no card the readings show, has its load's devices
//     opened again every reopenEvery until they open (reopen); its blocks
//     follow as a promotion's. A load that reached its card through a
//     backend it passed another over for, for memory, is opened again the
//     same way once the card has room, and the tier the preferred backend
//     gives replaces its own.
//
// A unified device is never grown: its memory is the host's and adds no
// bandwidth. Nor is a card whose budget the model's load stated (`=MAX`,
// gpu.Room.Stated): that figure is the caller's.
type DefaultMemoryPolicy struct {
	mu      sync.Mutex
	grown   map[growKey]uint64
	slower  map[growKey]bool
	marks   map[*LoadedModel]rateWindow
	trials  map[*LoadedModel]*memTrial
	pending map[*LoadedModel]*pendingGrow
	// trying holds the models whose devices a try is opening (reopen).
	trying map[*LoadedModel]bool
	// tried is when reopen last tried a model's card.
	tried map[*LoadedModel]time.Time
	// headed is a card a promotion placed a model's projection on.
	headed map[growKey]bool
	// hostAt is the host's stable memory at the last re-division.
	hostAt uint64

	// Promotions, Demotions, Judged, Reverts, Grows, Trimmed, HostGrows,
	// Reopens, Swaps and Reclaimed count what the policy did: blocks placed
	// onto room, blocks moved off for pressure, promotions measured, those
	// measured slower and undone, a model's budget grown for a promotion,
	// the bytes of those growths given back past what their placements took
	// (trim), re-divisions of the host, cards opened for a model whose load
	// found no room on them, tiers replaced by one on the backend their load
	// passed over for memory, and blocks taken back that history had sent
	// home.
	Promotions, Demotions, Judged, Reverts, Grows, Trimmed, HostGrows, Reopens, Swaps, Reclaimed atomic.Int64
}

// growKey is one model's budget on one card.
type growKey struct {
	lm   *LoadedModel
	card string
}

// rateMark is a model's steady decode counters at a moment: the generates
// that ran start to finish on one placement (LoadedModel.finished).
type rateMark struct{ tokens, nanos int64 }

func markOf(lm *LoadedModel) rateMark {
	return rateMark{lm.steadyTokens.Load(), lm.steadyNanos.Load()}
}

// rateWindow is a model's trailing steady rate on its current placement,
// the rate a promotion is measured against: it begins at the last change of
// placement (LoadedModel.placed), however long before the policy's next
// call that was, and otherwise spans at least trialTokens once they ran,
// however often the policy is called.
type rateWindow struct {
	epoch    int64
	old, cur rateMark
	set      bool
}

// note advances w to lm's counters now: a change of placement since begins
// it again where the change left the counters, and trialTokens since its
// newer end moves its older one up.
func (w *rateWindow) note(lm *LoadedModel) {
	now, epoch := markOf(lm), lm.placed.Load()
	switch {
	case !w.set || epoch != w.epoch:
		at := rateMark{lm.placedTokens.Load(), lm.placedNanos.Load()}
		*w = rateWindow{epoch: epoch, old: at, cur: at, set: true}
		if now.tokens-at.tokens >= trialTokens {
			w.cur = now
		}
	case now.tokens-w.cur.tokens >= trialTokens:
		w.old, w.cur = w.cur, now
	}
}

// rate is the decode time a token over w up to now, and whether
// trialTokens ran to say.
func (w rateWindow) rate(now rateMark) (float64, bool) {
	if !w.set {
		return 0, false
	}
	return w.old.perToken(now)
}

// perToken is decode nanoseconds per token since m, and whether enough
// tokens ran to say.
func (m rateMark) perToken(now rateMark) (float64, bool) {
	n := now.tokens - m.tokens
	if n < trialTokens {
		return 0, false
	}
	return float64(now.nanos-m.nanos) / float64(n), true
}

// memTrial is a promotion being measured. Its window opens at the call
// after the one that placed it (started), past the placement's first steps,
// and counts the generates that ran start to finish on it: one in flight
// across the placement ran its first tokens where the blocks were and
// waited on the move, which reads as the promotion's.
type memTrial struct {
	card    string
	blocks  []int
	grant   uint64
	at      rateMark
	started bool
	before  float64
}

// trialTokens is how many decode tokens a rate is read over, revertMargin
// how much slower a promotion may measure before it is undone, and trialEvery
// how often the policy asks to be called while one is measured.
// histPositions is the history a promotion budgets beside its blocks.
const (
	trialTokens   = 256
	revertMargin  = 0.10
	trialEvery    = 2 * time.Second
	histPositions = 4096
)

// reopenEvery is how often the policy tries a card a model's load found no
// room for a context on.
const reopenEvery = 30 * time.Second

func (p *DefaultMemoryPolicy) Settle(e *Engine, c MemoryChange) time.Duration {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.grown == nil {
		p.grown, p.slower = map[growKey]uint64{}, map[growKey]bool{}
		p.marks, p.trials = map[*LoadedModel]rateWindow{}, map[*LoadedModel]*memTrial{}
		p.pending, p.tried = map[*LoadedModel]*pendingGrow{}, map[*LoadedModel]time.Time{}
		p.headed = map[growKey]bool{}
		p.trying = map[*LoadedModel]bool{}
	}
	models := e.Models()
	short := false
	p.forget(models)
	waiting := p.reopen(e, models, c)
	p.settlePending(e)
	p.judge(e)
	p.reclaimOwed(e, models)
	for _, lm := range models {
		if p.trials[lm] == nil && p.pending[lm] == nil {
			w := p.marks[lm]
			w.note(lm)
			p.marks[lm] = w
		}
	}
	for _, d := range c.Cards {
		switch {
		case d.Unified:
		case d.Pressure:
			short = p.relieve(e, models, d) || short
		default:
			p.promote(e, models, d)
		}
	}
	if c.Host.Granted > 0 && (c.Host.Pressure || c.Host.Room() >= hostBand && max(c.Host.Stable, p.hostAt)-min(c.Host.Stable, p.hostAt) >= hostBand) {
		e.RereadHost(c.Host.Stable)
		p.hostAt = c.Host.Stable
		p.HostGrows.Add(1)
	}
	if short || len(p.trials) > 0 || len(p.pending) > 0 {
		return trialEvery
	}
	if waiting {
		return reopenEvery
	}
	return 0
}

// reclaimOwed takes back, for each model none of whose requests is running,
// the blocks relocation sent home for its history's room, within the budget
// the model holds (engine.Instance.Reclaim, between steps): its sessions
// gave that history back, which no reading of a card shows. The spare
// sessions kept for its next requests are closed first (closeSpares): each
// holds a seat in every card layer's history pool, which a block coming back
// needs too, and the pages its last request wrote.
func (p *DefaultMemoryPolicy) reclaimOwed(e *Engine, models []*LoadedModel) {
	for _, lm := range models {
		if lm.owes() == 0 || e.generating(lm) {
			continue
		}
		e.closeSpares(lm)
		n := 0
		lm.placeAll(lm.inst, func(in *engine.Instance, _ bool) { n += in.Reclaim() })
		p.Reclaimed.Add(int64(n))
	}
}

// forget drops what the policy knew of models no longer loaded.
func (p *DefaultMemoryPolicy) forget(models []*LoadedModel) {
	for k := range p.grown {
		if !slices.Contains(models, k.lm) {
			delete(p.grown, k)
			delete(p.slower, k)
		}
	}
	for k := range p.headed {
		if !slices.Contains(models, k.lm) {
			delete(p.headed, k)
		}
	}
	for lm := range p.marks {
		if !slices.Contains(models, lm) {
			delete(p.marks, lm)
			delete(p.trials, lm)
			delete(p.pending, lm)
		}
	}
	for lm := range p.tried {
		if !slices.Contains(models, lm) {
			delete(p.tried, lm)
		}
	}
}

// reopen opens the card a model's load found no room for a context on
// (LoadedModel.noRoom), the hottest model first, once each reopenEvery. It
// is the load's own open, tried again on a goroutine of its own (try), so
// a card still full costs neither the model's sessions nor the watch the
// try's time. A model whose load opened its card through a backend auto
// passed another over for, for memory (gpu.GPU.PassedForRoom: CUDA refused
// a context on a card Vulkan reached with 2 MiB), is tried the same way once
// the card has a band of room: a tier the open gives on the backend passed
// over replaces the model's (swap). It reports whether a model still waits
// for its card.
func (p *DefaultMemoryPolicy) reopen(e *Engine, models []*LoadedModel, c MemoryChange) bool {
	waiting := false
	for _, lm := range e.hotness(models) {
		if !movable(lm) {
			continue
		}
		g := lm.gpuTier()
		if _, full := lm.whyNoDevice(); g == nil && !full {
			continue
		}
		room := roomOn(g, c)
		if g != nil && (g.PassedForRoom() == nil || room < memBand) {
			continue
		}
		waiting = true
		if t, ok := p.tried[lm]; p.trying[lm] || ok && time.Since(t) < reopenEvery {
			continue
		}
		p.tried[lm] = time.Now()
		p.trying[lm] = true
		e.tries.Add(1)
		go p.try(e, lm, g, room)
	}
	return waiting
}

// roomOn is the most room a card of tier g has in c, none for no tier.
func roomOn(g *gpu.GPU, c MemoryChange) uint64 {
	var most uint64
	if g == nil {
		return 0
	}
	for _, r := range g.Rooms() {
		for _, d := range c.Cards {
			if d.Key == r.Key {
				most = max(most, d.Room())
			}
		}
	}
	return most
}

// try is one of reopen's opens of lm's devices, old the tier it replaces
// (nil: the model has none) and room the card's room at the call. The open
// takes no lock; a tier that opens -- for old, one that passed no backend
// over -- is set in place between the policy's calls (Engine.memMu, which an
// unload holds, and the policy's own lock), every block coming home from old
// first (Engine.seatTier), and its blocks placed, measured as a promotion
// from the rate before the open (place): a reopened card's onto the budget
// it opens with, as the load would have placed them, and a replacing one's
// onto room past it too, since the card's pool is the one old sized on a
// full card. The watch is told, as of a load that ended.
func (p *DefaultMemoryPolicy) try(e *Engine, lm *LoadedModel, old *gpu.GPU, room uint64) {
	defer e.tries.Done()
	g, err := e.reopenOpen(lm)
	e.memMu.Lock()
	defer e.memMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.trying, lm)
	if err != nil || g == nil {
		return
	}
	if old != nil && g.PassedForRoom() != nil {
		g.Close()
		return
	}
	at := markOf(lm)
	if ok, err := e.seatTier(lm, g, old); !ok || err != nil {
		return
	}
	if old != nil {
		p.Swaps.Add(1)
	} else {
		p.Reopens.Add(1)
		room = 0
	}
	for _, d := range e.memRead().Cards {
		if g, i := cardOf(lm, d.Key); g != nil && !d.Unified && !g.Rooms()[i].Stated {
			p.placeFrom(e, lm, g, i, d, room, at)
			break
		}
	}
	e.memLoaded.Store(true)
	e.memNote()
}

// cardOf is the index of card key in lm's tier, and the tier.
func cardOf(lm *LoadedModel, key string) (*gpu.GPU, int) {
	g := lm.gpuTier()
	if g == nil {
		return nil, -1
	}
	for i, h := range g.Hardware() {
		if h.Key == key {
			return g, i
		}
	}
	return nil, -1
}

// movable says the policy may place lm's blocks: a model whose load named
// its placement, or that takes turns on its card, is the caller's.
func movable(lm *LoadedModel) bool {
	return lm.m != nil && lm.inst != nil && !lm.callerPlaced && lm.turns == nil
}

// hotness orders models hottest first: the most recent session use, then
// the most tokens generated.
func (e *Engine) hotness(models []*LoadedModel) []*LoadedModel {
	used := make(map[*LoadedModel]int64, len(models))
	e.mu.RLock()
	for _, lm := range models {
		for _, s := range lm.sessions {
			used[lm] = max(used[lm], s.lastUsed.Load())
		}
	}
	e.mu.RUnlock()
	out := slices.Clone(models)
	slices.SortStableFunc(out, func(a, b *LoadedModel) int {
		if used[a] != used[b] {
			if used[a] > used[b] {
				return -1
			}
			return 1
		}
		ta, tb := a.tokensGenerated.Load(), b.tokensGenerated.Load()
		switch {
		case ta > tb:
			return -1
		case ta < tb:
			return 1
		}
		return 0
	})
	return out
}

// want is what lm's blocks off a device take on card i, with their history
// at histPositions and an eighth for the scratch and rounding a placement
// adds, and which blocks they are; with the projection the engine owes a
// device (engine.Instance.HeadOwed), which owed says.
func want(lm *LoadedModel, g *gpu.GPU) (n uint64, off []int, owed bool) {
	var perTok int
	lm.inst.With(func(in *engine.Instance) {
		perTok = in.KVBytesPerToken()
		owed = in.HeadOwed()
		for li, at := range in.Locations() {
			if at == nn.CPU {
				off = append(off, li)
			}
		}
	})
	if lm.maxBlocks >= 0 {
		off = off[:max(0, min(len(off), lm.maxBlocks-instBlocks(lm)))]
	}
	for _, li := range off {
		total, _ := lm.m.BlockBytes(li)
		n += total
	}
	if nl := lm.m.Cfg.NLayer; nl > 0 {
		n += uint64(perTok) * histPositions * uint64(len(off)) / uint64(nl)
	}
	if owed {
		n += lm.m.HeadReadBytes()
	}
	return n + n/8, off, owed
}

// headOn says lm's instance projects on a device.
func headOn(lm *LoadedModel) bool {
	var on bool
	lm.inst.With(func(in *engine.Instance) { on = in.HeadOnDevice() })
	return on
}

// promote gives card d's stable room to the models that list it, hottest
// first (offer). A model whose blocks did not land at once -- a step of its
// own ran first and holds the room a placement outside a step cannot make,
// or takes them at its next pre-flight (Instance.reclaim) -- keeps its
// growth until the next call (settlePending).
func (p *DefaultMemoryPolicy) promote(e *Engine, models []*LoadedModel, d MemoryDevice) {
	room := d.Room()
	for _, lm := range e.hotness(models) {
		if room < memBand {
			return
		}
		k := growKey{lm, d.Key}
		g, i := cardOf(lm, d.Key)
		if g == nil || !movable(lm) || p.slower[k] || p.trials[lm] != nil || p.pending[lm] != nil || p.trying[lm] || g.Rooms()[i].Stated {
			continue
		}
		if _, off, owed := want(lm, g); len(off) == 0 && !owed {
			continue
		}
		room -= p.place(e, lm, g, i, d, room)
	}
}

// place offers lm's blocks off card d (device i of its tier g) the budget
// lm holds there and room past it, as one promotion, measured. It reports
// what it grew.
func (p *DefaultMemoryPolicy) place(e *Engine, lm *LoadedModel, g *gpu.GPU, i int, d MemoryDevice, room uint64) uint64 {
	return p.placeFrom(e, lm, g, i, d, room, markOf(lm))
}

// placeFrom is place measured from the rate up to mark at.
func (p *DefaultMemoryPolicy) placeFrom(e *Engine, lm *LoadedModel, g *gpu.GPU, i int, d MemoryDevice, room uint64, at rateMark) uint64 {
	pg := &pendingGrow{card: d, was: instBlocks(lm), at: at, start: time.Now()}
	lm.inst.With(func(in *engine.Instance) {
		for li, at := range in.Locations() {
			if at == nn.CPU {
				pg.off = append(pg.off, li)
			}
		}
		pg.owed = in.HeadOwed()
	})
	p.offer(e, lm, g, i, pg, room)
	if !p.landed(e, lm, pg) {
		p.pending[lm] = pg
	}
	return pg.grant
}

// offer grows lm's budget on card i by the card's room and places its
// blocks off the card (placeOwed). The placement takes, beside the blocks
// and their history, the composer's buffers for the widest step -- the
// scratch, the prompt arenas and the per-row logits, which only the card's
// own forming sizes -- so the growth is the room, and landed trims what the
// placement left of it (gpu.GPU.Trim): the blocks land in one growth, and
// the budget keeps what they took and their history's room. A model whose
// estimate (want) the card's budget and its pool already cover takes no
// growth.
func (p *DefaultMemoryPolicy) offer(e *Engine, lm *LoadedModel, g *gpu.GPU, i int, pg *pendingGrow, room uint64) {
	k := growKey{lm, pg.card.Key}
	limit := lm.m.Cfg.NLayer
	if lm.maxBlocks >= 0 {
		limit = min(limit, lm.maxBlocks)
	}
	need, off, owed := want(lm, g)
	if len(off) == 0 && !owed {
		return
	}
	r := g.Rooms()[i]
	pg.used = r.Used
	if room > 0 && (r.Used+need > r.Limit || r.PoolLimit > 0 && r.PoolUsed+need > r.PoolLimit) {
		g.Grow(i, room)
		p.grown[k] += room
		pg.grant += room
		p.Grows.Add(1)
	}
	e.placeOwed(lm, limit)
}

// trim gives back what promotion pg grew on its card past what its
// placement took: the history the landed blocks write at histPositions and
// an eighth of what the placement charged stay. A placement is between
// steps (Instance.Place), so what did not land by then was refused.
func (p *DefaultMemoryPolicy) trim(lm *LoadedModel, pg *pendingGrow, placed int) {
	g, i := cardOf(lm, pg.card.Key)
	if g == nil || pg.grant == 0 {
		return
	}
	var perTok int
	lm.inst.With(func(in *engine.Instance) { perTok = in.KVBytesPerToken() })
	var keep uint64
	if nl := lm.m.Cfg.NLayer; nl > 0 {
		keep = uint64(perTok) * histPositions * uint64(placed) / uint64(nl)
	}
	r := g.Rooms()[i]
	keep += sat(r.Used, pg.used) / 8
	cut := sat(r.Limit, g.Trim(i, keep))
	cut = min(cut, pg.grant)
	k := growKey{lm, pg.card.Key}
	pg.grant -= cut
	p.grown[k] = sat(p.grown[k], cut)
	if p.grown[k] == 0 {
		delete(p.grown, k)
	}
	p.Trimmed.Add(int64(cut))
}

// pendingGrow is a promotion whose blocks had not landed when it was made.
type pendingGrow struct {
	card  MemoryDevice
	grant uint64
	was   int
	at    rateMark
	start time.Time
	off   []int
	// owed says the projection was owed a device (want) when it was made;
	// used is what the device charged then.
	owed bool
	used uint64
}

// landed accounts a promotion whose blocks are on the card: it is logged,
// counted and, where the model decoded enough before it to say, measured
// (judge). It reports false when none landed yet.
func (p *DefaultMemoryPolicy) landed(e *Engine, lm *LoadedModel, pg *pendingGrow) bool {
	got := instBlocks(lm) - pg.was
	head := pg.owed && headOn(lm)
	if head {
		p.headed[growKey{lm, pg.card.Key}] = true
	}
	if got <= 0 && !head {
		return false
	}
	e.settle(lm, nil)
	p.Promotions.Add(int64(got))
	e.orch.note(OrchMove{At: pg.start, Model: lm.id, Blocks: got, To: pg.card.called(), Why: whyMemory,
		Millis: float64(time.Since(pg.start).Microseconds()) / 1000})
	var placed []int
	lm.inst.With(func(in *engine.Instance) {
		at := in.Locations()
		for _, li := range pg.off {
			if li < len(at) && at[li] != nn.CPU {
				placed = append(placed, li)
			}
		}
	})
	p.trim(lm, pg, len(placed))
	if r, ok := p.marks[lm].rate(pg.at); ok {
		p.trials[lm] = &memTrial{card: pg.card.Key, blocks: placed, grant: pg.grant, before: r}
	}
	return true
}

// settlePending resolves the promotions whose blocks had not landed: landed
// since, they are accounted; still not, after the model ran tokens, their
// growth is given back; a model that ran nothing since keeps it for its
// next step.
func (p *DefaultMemoryPolicy) settlePending(e *Engine) {
	for lm, pg := range p.pending {
		switch {
		case p.landed(e, lm, pg):
		case markOf(lm).tokens > pg.at.tokens:
			if g, i := cardOf(lm, pg.card.Key); g != nil {
				p.give(lm, g, i, pg.grant, pg.card.Key)
			}
		default:
			continue
		}
		delete(p.pending, lm)
	}
}

// placeOwed offers lm's cards its blocks below limit that run on the CPU,
// and the ones the cards owe it (engine.Instance.Reclaim: declined at the
// load, or relocated off), in every instance of the model, between steps.
// A step that ran first may have reclaimed them already, on the room the
// growth reported.
func (e *Engine) placeOwed(lm *LoadedModel, limit int) {
	lm.placeAll(lm.inst, func(in *engine.Instance, mirror bool) {
		in.PlaceBlocks(0, limit)
		in.Reclaim()
		in.OfferHead()
	})
}

// headHome gives back the projection a promotion placed on card key for lm
// (landed), in every instance of the model: it is the card's last weight of
// the model once its blocks leave, and the engine leaves a projection it did
// not take home with a move of blocks where it is.
func (p *DefaultMemoryPolicy) headHome(lm *LoadedModel, key string) {
	k := growKey{lm, key}
	if !p.headed[k] {
		return
	}
	delete(p.headed, k)
	lm.placeAll(lm.inst, func(in *engine.Instance, mirror bool) { in.HeadHome() })
}

// give lowers lm's budget on card i by n of what this policy grew there.
func (p *DefaultMemoryPolicy) give(lm *LoadedModel, g *gpu.GPU, i int, n uint64, card string) {
	k := growKey{lm, card}
	n = min(n, p.grown[k])
	if n == 0 {
		return
	}
	g.Shrink(i, sat(g.Rooms()[i].Limit, n))
	p.grown[k] -= n
	if p.grown[k] == 0 {
		delete(p.grown, k)
	}
}

// relieve gives back what this policy grew on card d, the coldest model
// first, until the card's free memory is a band past its floor: each model's
// budget comes down past what its device holds by the shortfall, so its
// blocks leave rather than its unspent budget. It reports whether growth is
// left on a card still short, which the next call takes.
func (p *DefaultMemoryPolicy) relieve(e *Engine, models []*LoadedModel, d MemoryDevice) bool {
	need := sat(d.Floor+memBand, d.Free)
	hot := e.hotness(models)
	slices.Reverse(hot)
	for _, lm := range hot {
		if need == 0 {
			return false
		}
		k := growKey{lm, d.Key}
		g, i := cardOf(lm, d.Key)
		if g == nil || p.grown[k] == 0 {
			continue
		}
		p.headHome(lm, d.Key)
		r := g.Rooms()[i]
		n := min(p.grown[k], need+sat(r.Limit, r.Used))
		p.give(lm, g, i, n, d.Key)
		need = sat(need, sat(n, sat(r.Limit, r.Used)))
		delete(p.trials, lm)
		delete(p.pending, lm)
		start := time.Now()
		moved := e.moveOver(lm, g, i)
		p.Demotions.Add(int64(moved))
		if moved > 0 {
			e.orch.note(OrchMove{At: start, Model: lm.id, Blocks: moved, To: nn.CPU, Why: whyPressure,
				Millis: float64(time.Since(start).Microseconds()) / 1000})
		}
	}
	if need == 0 {
		return false
	}
	for k, n := range p.grown {
		if k.card == d.Key && n > 0 {
			return true
		}
	}
	return false
}

// moveOver moves lm's blocks on card i to the CPU, the highest first, as
// many as the card's budget is over by, between steps: an idle model's next
// request then finds them placed, where the squeeze alone would leave them
// to its first step. Every instance of the model moves the same blocks;
// none is paged in place, which leaves the card streaming and the blocks
// that come back after it short of the composer's room. A model whose load
// did not list the CPU keeps them, and the squeeze pages them. It is how
// many blocks moved.
func (e *Engine) moveOver(lm *LoadedModel, g *gpu.GPU, i int) int {
	if !lm.cpuListed {
		g.SettleSqueeze()
		return 0
	}
	r := g.Rooms()[i]
	over := sat(r.Used, r.Limit)
	var blocks []int
	for li := lm.m.Cfg.NLayer - 1; li >= 0 && over > 0; li-- {
		if at, ok := g.DeviceIndexOf(li); ok && at == i {
			total, _ := lm.m.BlockBytes(li)
			blocks = append(blocks, li)
			over = sat(over, total)
		}
	}
	return e.moveHome(lm, g, i, blocks)
}

// moveHome moves the blocks of lm on card i to the CPU in every instance
// of the model, with their history, and reports how many moved.
func (e *Engine) moveHome(lm *LoadedModel, g *gpu.GPU, i int, blocks []int) int {
	moved := 0
	lm.placeAll(lm.inst, func(in *engine.Instance, mirror bool) {
		for _, li := range blocks {
			if at, ok := g.DeviceIndexOf(li); mirror || ok && at == i {
				if _, err := in.MoveBlocks(li, li+1, nn.CPU); err == nil && !mirror {
					moved++
				}
			}
		}
	})
	e.settle(lm, nil)
	return moved
}

// verdict is the trial's decode time a token since its window opened, at
// now, and whether that is slower than before by more than revertMargin; ok
// is false until trialTokens ran.
func (t *memTrial) verdict(now rateMark) (after float64, slower, ok bool) {
	after, ok = t.at.perToken(now)
	return after, ok && after > t.before*(1+revertMargin), ok
}

// judge reads each promotion being measured once it has run trialTokens,
// and undoes the ones that decode slower than before by more than
// revertMargin.
func (p *DefaultMemoryPolicy) judge(e *Engine) {
	for lm, t := range p.trials {
		if !t.started {
			t.at, t.started = markOf(lm), true
			continue
		}
		after, slower, ok := t.verdict(markOf(lm))
		if !ok {
			continue
		}
		delete(p.trials, lm)
		p.Judged.Add(1)
		if !slower {
			continue
		}
		g, i := cardOf(lm, t.card)
		if g == nil {
			continue
		}
		start := time.Now()
		back := slices.Clone(t.blocks)
		slices.Reverse(back)
		p.headHome(lm, t.card)
		moved := e.moveHome(lm, g, i, back)
		p.give(lm, g, i, t.grant, t.card)
		p.slower[growKey{lm, t.card}] = true
		p.Reverts.Add(1)
		e.orch.note(OrchMove{At: start, Model: lm.id, Blocks: moved, To: nn.CPU, Why: whyMeasured,
			For:    fmt.Sprintf("decode %.0f us/token after, %.0f before", after/1e3, t.before/1e3),
			Millis: float64(time.Since(start).Microseconds()) / 1000})
	}
}

// RereadHost re-divides the host between the loaded models from avail, the
// host memory the models may share now (MemoryDevice.Stable on the host),
// and applies each one's page budget: their frames grow into memory the
// host gave back, or give back what it took. A host budget the caller set
// (Config.HostBudget) is kept as it was.
func (e *Engine) RereadHost(avail uint64) {
	e.mu.Lock()
	if e.hostBudget > 0 || avail == 0 {
		e.mu.Unlock()
		return
	}
	e.total = avail
	e.mu.Unlock()
	e.rebudget()
}
