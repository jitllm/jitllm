package server

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/nn"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// The orchestrator (.notes/design/orchestrator.md): the server moving blocks
// itself. When a session starts a generate, its host blocks are offered to
// its model's devices (promote); when a card declines for lack of room, the
// least deserving idle sessions on the cards -- other models' first, lowest
// priority, then idle longest -- move their blocks with their history
// (demote) to another device of their own load, and the offer is made again.
// Where the victim goes is demoteDests: another card of its own devices that
// the model being promoted does not hold, then the CPU device where its load
// listed it. No device is a default (AGENTS.md's relocation principle), so a
// model loaded on cards alone is a victim like any other: it gives up the
// contended card and keeps running on another of its own.
//
// A running session is never a victim, nor a pinned session or a kept model
// (Session.Pin, Engine.SetKeep); a model whose load named its placement is
// never moved; and nothing is refused: a promotion that does not fit runs
// where it is. PlaceModel and DetachModel are the same moves asked for a
// model by name.
//
// A history is a reason too (historyRoom): when a card cannot grow the
// history of a model it holds, the least deserving of the other models on
// that card is demoted, one at a time, before any of the talking model's own
// blocks leaves it. A model demoted for a history stays on the CPU while the
// model it gave way to generates, so two models do not swap one card token
// by token; it is promoted again at its first generate after that, or when
// PlaceModel asks. Config.NoHistoryRoom turns this off; Pin and SetKeep keep
// a session or a model on its card.

// orchLogSize bounds the move log the stats carry.
const orchLogSize = 256

// orchWhy is why the orchestrator made a move.
type orchWhy uint8

const (
	whyGenerating orchWhy = iota // promote: the session started a generate
	whyRoomMade                  // promote: after demoting another session
	whyMakeRoom                  // demote: room for the session named in For
	whyAsked                     // promote: PlaceModel
	whyDetach                    // demote: DetachModel
	whyHistory                   // demote: room for the history of the model named in For
	whyMemory                    // promote: a card's room held for the memory watch's window
	whyPressure                  // demote: a card's free memory fell under its floor
	whyMeasured                  // demote: a promotion decoded slower than before it
)

func (w orchWhy) String() string {
	switch w {
	case whyGenerating:
		return "promote: generating"
	case whyRoomMade:
		return "promote: room made"
	case whyMakeRoom:
		return "make room"
	case whyAsked:
		return "promote: asked"
	case whyDetach:
		return "detach: asked"
	case whyHistory:
		return "make room: history"
	case whyMemory:
		return "promote: memory freed"
	case whyPressure:
		return "demote: memory taken"
	case whyMeasured:
		return "demote: measured slower"
	}
	return ""
}

// demotion says the move takes blocks off a card to make room (or because
// DetachModel asked), whatever device they went to: a victim sent to another
// card is demoted as much as one sent home, so what a move IS cannot be read
// off its destination.
func (w orchWhy) demotion() bool {
	switch w {
	case whyMakeRoom, whyDetach, whyHistory, whyPressure, whyMeasured:
		return true
	}
	return false
}

// OrchMove is one orchestrated move.
type OrchMove struct {
	At      time.Time
	Session string
	Model   string
	// Blocks moved, To the devices they went to by name (nn.CPU, or the
	// cards that took them -- a demotion's destination as much as a
	// promotion's), Why, and For the session room was made for
	// (whyMakeRoom), or the model when PlaceModel asked.
	Blocks int
	To     string
	Why    orchWhy
	For    string
	Millis float64
	// Err is why the move stopped before every block went, nil when it
	// did not.
	Err error
}

// orchestrator is the Engine's record of what it moved: a ring of the last
// orchLogSize moves and the counters, under one lock -- generates write it
// from their own goroutines and the stats stream reads it.
type orchestrator struct {
	mu  sync.Mutex
	log [orchLogSize]OrchMove
	n   int // moves logged, of which the ring holds the last orchLogSize
	// Promotions and demotions made, and the blocks they moved.
	promotions, demotions      int64
	blocksToCards, blocksToCPU int64
}

// note records m and counts it: the move by what it was for (orchWhy.demotion),
// its blocks by where they landed. A demotion to another card moves blocks
// onto the cards, so reading the kind off the destination would count it as a
// promotion.
func (o *orchestrator) note(m OrchMove) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.log[o.n%orchLogSize] = m
	o.n++
	if m.Why.demotion() {
		o.demotions++
	} else {
		o.promotions++
	}
	if m.To == nn.CPU {
		o.blocksToCPU += int64(m.Blocks)
	} else {
		o.blocksToCards += int64(m.Blocks)
	}
}

// OrchMoves is the orchestrator's recent moves, oldest first.
func (e *Engine) OrchMoves() []OrchMove {
	o := &e.orch
	o.mu.Lock()
	defer o.mu.Unlock()
	k := min(o.n, orchLogSize)
	out := make([]OrchMove, k)
	for i := range out {
		out[i] = o.log[(o.n-k+i)%orchLogSize]
	}
	return out
}

// OrchCounts is what the orchestrator has done: promotions and demotions by
// what each move was for (orchWhy.demotion), and the blocks they moved onto
// the cards and onto the CPU device -- the two are not the same split, since
// a demotion onto another card moves blocks onto a card.
func (e *Engine) OrchCounts() (promotions, demotions, blocksToCards, blocksToCPU int64) {
	o := &e.orch
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.promotions, o.demotions, o.blocksToCards, o.blocksToCPU
}

// Pin makes a session never a demotion victim: the orchestrator does not
// move its blocks off a card to make room for another. It is still promoted
// when it generates.
func (s *Session) Pin() { s.pinned.Store(true) }

// Unpin hands a session's placement back to the orchestrator.
func (s *Session) Unpin() { s.pinned.Store(false) }

// Pinned reports whether the session is pinned (Pin).
func (s *Session) Pinned() bool { return s.pinned.Load() }

// Keep reports whether the orchestrator leaves the model on its cards
// (Engine.SetKeep).
func (lm *LoadedModel) Keep() bool { return lm.keep.Load() }

// SetKeep makes model id never a demotion victim, or a victim again: the
// orchestrator does not move a kept model's blocks off a card to make room
// for another model, whichever of its sessions holds them, sessions opened
// later and a model with none (a decision or embedding model) alike. A kept
// model is still promoted. It is not Pin, which caps a model's host budget.
func (e *Engine) SetKeep(id string, keep bool) error {
	lm, err := e.Model(id)
	if err != nil {
		return err
	}
	lm.keep.Store(keep)
	return nil
}

// PlaceModel places model id on its devices as a generate's promotion does:
// its blocks on the CPU are offered to its cards, and less deserving models
// are demoted to make room when the cards decline. A model with no session
// (one that only decides, or an encoder) is placed the same way. It is how
// many of the model's blocks are on a device after. A load that capped its
// device blocks keeps the cap; a model with no device, or one that takes
// turns on its card, is refused.
func (e *Engine) PlaceModel(id string) (int, error) {
	lm, err := e.Model(id)
	if err != nil {
		return 0, err
	}
	dev := lm.device()
	if dev == nil {
		return 0, fmt.Errorf("%w: model %q runs on the CPU alone; there is no device to place it on", ErrPlacement, id)
	}
	if lm.turns != nil {
		return 0, fmt.Errorf("%w: model %q takes turns on its card with the other models there", ErrPlacement, id)
	}
	if err := lm.attachInst(dev); err != nil {
		return 0, err
	}
	limit := lm.m.Cfg.NLayer
	if lm.maxBlocks >= 0 {
		limit = min(limit, lm.maxBlocks)
	}
	e.makeRoom(lm, lm.inst, "", lm.id, limit, whyAsked)
	err = e.settle(lm, nil)
	e.applyPageBudget(lm, nil)
	return instBlocks(lm), err
}

// DetachModel takes model id off every card, as the orchestrator demotes a
// model: its blocks go to the CPU with every session's history, and its
// head and the scratch it reserved there go back to the cards' pools, which
// SetDeviceBlocks(s, 0) leaves charged. It waits for the model's generates
// to finish. A later generate (the orchestrator's promotion) or PlaceModel
// places it again. It is how many blocks left the cards.
func (e *Engine) DetachModel(id string) (int, error) {
	lm, err := e.Model(id)
	if err != nil {
		return 0, err
	}
	e.mu.RLock()
	ss := make([]*Session, 0, len(lm.sessions))
	for _, s := range lm.sessions {
		ss = append(ss, s)
	}
	e.mu.RUnlock()
	slices.SortFunc(ss, func(a, b *Session) int { return strings.Compare(a.id, b.id) })
	for _, s := range ss {
		s.mu.Lock()
	}
	start := time.Now()
	n, err := detach(lm, lm.inst)
	for _, s := range ss {
		if serr := lm.inst.Settle(s.ms); errors.Is(serr, engine.ErrNotHome) {
			err = errors.Join(err, serr)
		}
		s.refresh()
		s.mu.Unlock()
	}
	if n > 0 || err != nil {
		e.orch.note(OrchMove{At: start, Model: lm.id, Blocks: n, To: nn.CPU, Why: whyDetach, Err: err,
			Millis: float64(time.Since(start).Microseconds()) / 1000})
	}
	e.applyPageBudget(lm, nil)
	return n, err
}

// promote offers the host blocks of the instance s runs on to its model's
// devices, demoting other models' idle instances to make room when the cards
// decline. The caller holds s.mu.
func (e *Engine) promote(s *Session) error {
	lm := s.lm
	if e.cfg.NoOrchestrate || lm.callerPlaced || lm.device() == nil || lm.turns != nil {
		return nil
	}
	n := lm.m.Cfg.NLayer
	if instBlocks(lm) >= n || e.givingWay(lm) {
		return nil
	}
	if err := e.bindSessionLocked(s); err != nil {
		return nil // a session that cannot attach runs where it is
	}
	e.makeRoom(lm, s.in(), s.id, s.id, n, whyGenerating)
	s.refresh()
	return nil
}

// makeRoom offers in's host blocks below limit to lm's cards, then demotes
// the least deserving of the other models' sessions and idle instances one
// at a time and offers again, until limit blocks are on the cards or no
// victim is left. session is the session promoted, empty for a model, and
// forID who room is made for.
//
// Each victim is asked ONCE: one demotion already takes its blocks off every
// card it may leave (moveOff), so asking again either finds its lock still
// busy or finds it on the only destination it has -- and a loop that picked
// the same victim again would never end. It is also why a victim that moved
// to another card is not then sent home for the same promotion: the room the
// promotion still wants is taken from a different victim, or not at all.
func (e *Engine) makeRoom(lm *LoadedModel, in *engine.Instance, session, forID string, limit int, why orchWhy) {
	e.place(lm, in, session, limit, why)
	asked := map[*Session]bool{}
	askedIdle := map[*LoadedModel]bool{}
	for instBlocks(lm) < limit {
		if v := e.demotionVictim(lm, false, asked); v != nil {
			asked[v] = true
			if !e.demote(v, lm, forID) {
				continue
			}
		} else if o := e.idleVictim(lm, false, askedIdle); o != nil {
			askedIdle[o] = true
			if !e.demoteIdle(o, lm, forID) {
				continue
			}
		} else {
			break
		}
		if e.place(lm, in, session, limit, whyRoomMade) == 0 {
			// The room that victim gave back let no block in: the card's
			// shortfall is elsewhere; stop rather than empty every card.
			break
		}
	}
}

// instBlocks is how many blocks lm's instance runs on a device.
func instBlocks(lm *LoadedModel) int {
	var n int
	lm.inst.With(func(in *engine.Instance) { n = in.GPULayers() })
	return n
}

// place offers in's host blocks below limit to lm's cards and logs what
// landed for session (empty for a model).
func (e *Engine) place(lm *LoadedModel, in *engine.Instance, session string, limit int, why orchWhy) int {
	start := time.Now()
	var got int
	var to []string
	lm.placeAll(in, func(in *engine.Instance, mirror bool) {
		if mirror {
			in.PlaceBlocks(0, limit)
			return
		}
		before := in.Locations()
		in.PlaceBlocks(0, limit)
		for li, at := range in.Locations() {
			if li < len(before) && at != before[li] && at != nn.CPU {
				got++
				if !slices.Contains(to, at) {
					to = append(to, at)
				}
			}
		}
	})
	if got > 0 {
		e.orch.note(OrchMove{At: start, Session: session, Model: lm.id, Blocks: got, To: strings.Join(to, ","), Why: why,
			Millis: float64(time.Since(start).Microseconds()) / 1000})
	}
	return got
}

// demotionVictim is the least deserving session holding device blocks that
// is not of lm, not running, not pinned, not of a kept or caller-placed model
// and of a model with somewhere to put them (demoteDests): the lowest
// priority, then the one idle longest; with card set, only one of a model on
// a card of lm's, and never one asked already (makeRoom). nil when there is
// none. One pass, no list.
func (e *Engine) demotionVictim(lm *LoadedModel, card bool, asked map[*Session]bool) *Session {
	e.mu.RLock()
	defer e.mu.RUnlock()
	var best *Session
	for _, v := range e.sessions {
		// One instance a model: demoting a session of lm's is demoting lm.
		if v.lm == lm || card && !v.lm.sharesCard(lm) || asked[v] || v.closed.Load() || v.running.Load() || v.pinned.Load() || v.lm.keep.Load() || v.lm.callerPlaced || v.lm.turns != nil ||
			len(demoteDests(v.lm, lm)) == 0 || v.snapDevBlocks.Load() == 0 || v.lm.anyRunning() {
			continue
		}
		if best == nil || lessDeserving(v, best, lm) {
			best = v
		}
	}
	return best
}

// lessDeserving orders demotion victims for a promotion of a session of lm:
// another model's session first, then the lower priority, then idle longer.
func lessDeserving(a, b *Session, lm *LoadedModel) bool {
	if oa, ob := a.lm != lm, b.lm != lm; oa != ob {
		return oa
	}
	if pa, pb := a.priority.Load(), b.priority.Load(); pa != pb {
		return pa < pb
	}
	return a.lastUsed.Load() < b.lastUsed.Load()
}

// demoteDests is where a victim of lm's promotion may take its blocks, in
// order: another card of the victim's own devices that lm does not hold --
// room lm's promotion is not asking for -- then the CPU device where the
// victim's load listed it. Empty for a victim with nowhere to go, which is
// not a victim.
//
// It is the orchestrator's answer to "no device is a default where blocks
// live": the CPU is the last destination and not the only one, so a model
// loaded on cards alone (engine.WithCPU(false)) has a victim's destination
// too.
func demoteDests(v, lm *LoadedModel) []string {
	var out []string
	for _, id := range v.cards() {
		if !lm.holds(id) {
			out = append(out, id)
		}
	}
	if v.cpuListed {
		out = append(out, nn.CPU)
	}
	return out
}

// demote moves v's blocks off the cards lm wants, with their history, for the
// session named for, when v's lock is free (an idle session; a busy one is
// skipped, never waited on). It reports whether it moved anything.
func (e *Engine) demote(v *Session, lm *LoadedModel, forID string) bool {
	return e.demoteFor(v, lm, forID, whyMakeRoom)
}

func (e *Engine) demoteFor(v *Session, lm *LoadedModel, forID string, why orchWhy) bool {
	if !v.mu.TryLock() {
		return false
	}
	defer v.mu.Unlock()
	start := time.Now()
	n, to, err := moveOff(v.lm, v.in(), demoteDests(v.lm, lm))
	// Every idle session of the instance moves its history where the blocks
	// went too, or its device view would keep them on the card they left:
	// v's under the lock held here.
	err = errors.Join(err, e.settle(v.lm, v))
	if n == 0 {
		return false
	}
	e.orch.note(OrchMove{At: start, Session: v.id, Model: v.lm.id, Blocks: n, To: to, Why: why, For: forID, Err: err,
		Millis: float64(time.Since(start).Microseconds()) / 1000})
	return true
}

// moveOff takes lm's instance in off the cards it is on, to the first of
// dests that takes a block: another card, reached by a move that carries each
// block's history (engine.Instance.MoveBlocks), or the CPU device, reached by
// letting the tier's device go (detach). It is how many of in's blocks moved,
// where they went, and what stopped it. Nothing moved reports every
// destination's refusal, so a demotion that found no room says why.
func moveOff(lm *LoadedModel, in *engine.Instance, dests []string) (int, string, error) {
	var tried error
	for _, to := range dests {
		n, err := moveTo(lm, in, to)
		if n > 0 {
			return n, to, err
		}
		tried = errors.Join(tried, err)
	}
	return 0, "", tried
}

func moveTo(lm *LoadedModel, in *engine.Instance, to string) (int, error) {
	if to == nn.CPU {
		return detach(lm, in)
	}
	return moveToCard(lm, in, to)
}

// moveToCard moves every block of in that another card holds onto the card
// named, and every other instance of the model's with it (placeAll), as
// detach does for the CPU. A block on the CPU device is left there: a
// demotion makes room on a card, it does not promote its victim. It is how
// many of in's blocks moved.
func moveToCard(lm *LoadedModel, in *engine.Instance, to string) (int, error) {
	var n int
	var err error
	perr := lm.placeAll(in, func(x *engine.Instance, mirror bool) {
		moved, merr := moveCards(x, to)
		if !mirror {
			n = moved
		}
		if merr != nil && err == nil {
			err = merr
		}
	})
	if err == nil {
		err = perr
	}
	return n, err
}

// moveCards moves each run of x's blocks that one other card holds to the
// card named, a run at a time so each move names one source, re-reading the
// locations after each because a KV-sharing group travels whole. The cursor
// only moves forward: a block the target declines stays where it is and is
// not offered again here.
func moveCards(x *engine.Instance, to string) (int, error) {
	var n int
	var err error
	for from := 0; ; {
		at := x.Locations()
		a := -1
		for li := from; li < len(at); li++ {
			if elsewhere(at[li], to) {
				a = li
				break
			}
		}
		if a < 0 {
			return n, err
		}
		b := a + 1
		for b < len(at) && at[b] == at[a] {
			b++
		}
		mv, merr := x.MoveBlocks(a, b, to)
		err = errors.Join(err, merr)
		n += len(mv.Moved)
		from = b
	}
}

// elsewhere says block location at is a card other than to. A block the
// instance does not run reads "" and is not one.
func elsewhere(at, to string) bool { return at != "" && at != nn.CPU && at != to }

// detach takes lm's instance in off its card, and every other instance of
// the model's, not only their blocks: their heads and the scratch they
// reserved there go back to the card's pool with them, and a promotion
// attaches them again (attachInst), reserving first. It is how many of in's
// blocks left the card.
func detach(lm *LoadedModel, in *engine.Instance) (int, error) {
	var n int
	var err error
	perr := lm.placeAll(in, func(x *engine.Instance, mirror bool) {
		if mirror {
			if xerr := x.SetDevice(nil); xerr != nil && err == nil {
				err = xerr
			}
			return
		}
		before := x.GPULayers()
		err = x.SetDevice(nil)
		n = before - x.GPULayers()
	})
	if err == nil {
		err = perr
	}
	if err == nil {
		lm.inst.With(func(*engine.Instance) { lm.instDev = nil })
	}
	return n, err
}

// idleVictim is another model than lm whose instance holds blocks on a card
// and no session -- placed at its load and not talked to since, or one that
// only decides or embeds -- that has somewhere to put them (demoteDests),
// whose placement no caller named and that is not kept: a demotion victim
// when no session is one; with card set, only one on a card of lm's, and
// never one asked already (makeRoom). nil when there is none.
func (e *Engine) idleVictim(lm *LoadedModel, card bool, asked map[*LoadedModel]bool) *LoadedModel {
	e.mu.RLock()
	var cand []*LoadedModel
	for _, o := range e.models {
		if o != lm && (!card || o.sharesCard(lm)) && !asked[o] && !o.callerPlaced && !o.keep.Load() && o.turns == nil && len(demoteDests(o, lm)) > 0 && len(o.sessions) == 0 && o.device() != nil {
			cand = append(cand, o)
		}
	}
	e.mu.RUnlock()
	for _, o := range cand {
		if instBlocks(o) > 0 {
			return o
		}
	}
	return nil
}

// demoteIdle takes the idle model o's instance off the cards lm wants, to
// another of o's own devices or home (moveOff), for the session named for.
func (e *Engine) demoteIdle(o, lm *LoadedModel, forID string) bool {
	return e.demoteIdleFor(o, lm, forID, whyMakeRoom)
}

func (e *Engine) demoteIdleFor(o, lm *LoadedModel, forID string, why orchWhy) bool {
	start := time.Now()
	n, to, err := moveOff(o, o.inst, demoteDests(o, lm))
	if n == 0 {
		return false
	}
	e.orch.note(OrchMove{At: start, Model: o.id, Blocks: n, To: to, Why: why, For: forID, Err: err,
		Millis: float64(time.Since(start).Microseconds()) / 1000})
	return true
}

// historyRoom is lm's instances' room maker (engine.WithRoomMaker), asked when
// a card of lm's cannot grow its history: it demotes the least deserving
// other model on that card as makeRoom would -- an idle session's, then a
// model with none -- and reports whether one moved. The model demoted gives
// way to lm (givingWay). A model the orchestrator does not place makes no
// room, nor does any where Config.NoHistoryRoom is set.
func (e *Engine) historyRoom(lm *LoadedModel) bool {
	if e.cfg.NoOrchestrate || e.cfg.NoHistoryRoom || lm.callerPlaced || lm.turns != nil {
		return false
	}
	if v := e.demotionVictim(lm, true, nil); v != nil && e.demoteFor(v, lm, lm.id, whyHistory) {
		v.lm.gaveWay.Store(lm)
		return true
	}
	if o := e.idleVictim(lm, true, nil); o != nil && e.demoteIdleFor(o, lm, lm.id, whyHistory) {
		o.gaveWay.Store(lm)
		return true
	}
	return false
}

// givingWay reports that lm's blocks left a card for the history of a model
// that is still generating (historyRoom): lm then runs where it is. Once that
// model is not generating, lm is promoted as any other.
func (e *Engine) givingWay(lm *LoadedModel) bool {
	to := lm.gaveWay.Load()
	if to == nil {
		return false
	}
	e.mu.RLock()
	running := to.anyRunning()
	e.mu.RUnlock()
	if !running {
		lm.gaveWay.CompareAndSwap(to, nil)
	}
	return running
}

// sharesCard reports that lm and o hold a device by one id.
func (lm *LoadedModel) sharesCard(o *LoadedModel) bool {
	for _, id := range o.devIDs() {
		if id != nn.CPU && lm.holds(id) {
			return true
		}
	}
	return false
}

// settle brings every idle session of lm under its instance's placement
// (engine.Instance.Settle) and refreshes what it reports; held is one whose
// lock the caller holds. The error is each history that would not leave a
// device the instance left (engine.ErrNotHome); one with no room on the
// card comes there at its session's next run.
func (e *Engine) settle(lm *LoadedModel, held *Session) error {
	lm.moving()
	e.mu.RLock()
	ss := make([]*Session, 0, len(lm.sessions))
	for _, s := range lm.sessions {
		ss = append(ss, s)
	}
	e.mu.RUnlock()
	var err error
	for _, s := range ss {
		if s != held && !s.mu.TryLock() {
			continue
		}
		if serr := lm.inst.Settle(s.ms); errors.Is(serr, engine.ErrNotHome) {
			err = errors.Join(err, fmt.Errorf("session %s: %w", s.id, serr))
		}
		s.refresh()
		if s != held {
			s.mu.Unlock()
		}
	}
	return err
}

// anyRunning says some session of lm is generating.
func (lm *LoadedModel) anyRunning() bool {
	for _, s := range lm.sessions {
		if s.running.Load() {
			return true
		}
	}
	return false
}

// pbOrchestrator is the orchestrator's counters and recent moves for the
// stats stream.
func (e *Engine) pbOrchestrator() *v1.OrchestratorStats {
	pro, dem, cards, cpu := e.OrchCounts()
	moves := e.OrchMoves()
	out := &v1.OrchestratorStats{Enabled: !e.cfg.NoOrchestrate, Promotions: pro, Demotions: dem, BlocksToCards: cards,
		BlocksToCpu: cpu, Moves: make([]*v1.OrchestratorMove, len(moves))}
	for i, m := range moves {
		why := m.Why.String()
		if m.For != "" {
			why += " for " + m.For
		}
		if m.Err != nil {
			why += " (stopped: " + m.Err.Error() + ")"
		}
		out.Moves[i] = &v1.OrchestratorMove{UnixMillis: m.At.UnixMilli(), SessionId: m.Session, ModelId: m.Model,
			Blocks: int32(m.Blocks), To: m.To, Why: why, Millis: m.Millis}
	}
	return out
}
