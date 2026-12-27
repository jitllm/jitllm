package server

import (
	"context"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
)

// Token-level sharing (Config.TurnLeases): the models loaded on the same
// cards take turns on them (engine.Turns), the turn passing between tokens. A
// one-at-a-time generate holds its own lease and waits for its turn on its own
// goroutine. The step loop holds every row's: it asks without waiting
// (askCtx), steps the rows whose lease it got, and a row refused waits for the
// next iteration, its sampled token fed then (refeed); when no row got one, the
// loop hands every row's lease back, so the turn can pass, and waits for its
// model's next (awaitTurn).

// turnDevs is the devices a load's turns share and move an instance between:
// the names a placement can use for the devices the tier opened for it
// (gpu.Hardware.Name, the -devices entry that opened each). It is empty when
// any of them has no such name -- a load that left its devices to the engine
// (auto, all, a bare backend) -- and engine.Turns then moves an instance by
// the tier's own choice among every device it holds. Either way a load naming
// several cards takes turns on all of them: there is no device count that
// refuses token-level sharing.
func turnDevs(hw []gpu.Hardware) []string {
	out := make([]string, 0, len(hw))
	for _, h := range hw {
		if h.Name == "" {
			return nil
		}
		out = append(out, device.Name(h.Name))
	}
	return out
}

// turnKey identifies the set of devices a load's turns are shared over: their
// identities, sorted, so two loads over the same cards share one set of turns
// however each named them. gpu.Hardware.Key is the card's UUID where its
// backend reports one, never its model name (two identical cards share a
// name).
func turnKey(hw []gpu.Hardware) string {
	keys := make([]string, 0, len(hw))
	for _, h := range hw {
		keys = append(keys, h.Key)
	}
	slices.Sort(keys)
	return strings.Join(keys, ",")
}

// turnsOn is the turns of the devices hw, made at the first model loaded on
// them. A load whose device set overlaps another's without being equal gets
// turns of its own: the set is what a turn moves an instance onto, and two
// sets that are not the same set are not the same turn.
func (e *Engine) turnsOn(hw []gpu.Hardware) *engine.Turns {
	e.mu.Lock()
	defer e.mu.Unlock()
	key := turnKey(hw)
	if t := e.turns[key]; t != nil {
		return t
	}
	if e.turns == nil {
		e.turns = map[string]*engine.Turns{}
	}
	q := e.cfg.TurnLeases
	if q < 0 {
		q = 0
	}
	ttft, tbt := e.cfg.TurnTTFT, e.cfg.TurnTBT
	if ttft == 0 {
		ttft = 10 * time.Second
	}
	if tbt == 0 {
		tbt = 100 * time.Millisecond
	}
	t := engine.NewTurns(turnDevs(hw), q, engine.WithTurnDeadlines(ttft, tbt))
	e.turns[key] = t
	return t
}

// TurnStats is what the turns of the device set holding card have done, false
// when no loaded model takes turns there. card is any device of the set, by
// the name its load used or the tier's own ("cuda:0").
func (e *Engine) TurnStats(card string) (engine.TurnStats, bool) {
	want := device.Name(card)
	// Models takes e.mu itself and sorts by id: the answer does not depend on
	// a map's order, and holds reads the model's own tier lock outside e.mu.
	for _, lm := range e.Models() {
		if lm.turns == nil {
			continue
		}
		if lm.holds(card) || lm.holds(want) {
			return lm.turns.Stats(), true
		}
	}
	return engine.TurnStats{}, false
}

// askCtx is the context the loop asks for a row's lease with: one already
// done when the model takes turns, so a refusal returns rather than waits.
func (lp *stepLoop) askCtx() context.Context {
	if lp.lm.turns != nil {
		return lp.none
	}
	return lp.ctx
}

// notYet reports an ask the turns refused: the row waits for the model's turn.
func (lp *stepLoop) notYet(err error) bool {
	if lp.lm.turns == nil || !errors.Is(err, context.Canceled) || lp.ctx.Err() != nil {
		return false
	}
	lp.turnWaits++
	return true
}

// awaitTurn hands back every row's lease, so the turn can pass, and waits
// until the model's next turn leases the first row again.
func (lp *stepLoop) awaitTurn() {
	lp.turnWaits = 0
	if len(lp.rows) == 0 {
		return
	}
	for _, r := range lp.rows {
		r.s.ms.Release()
	}
	r := lp.rows[0]
	p := engine.PhaseGenerate
	if r.prompting() {
		p = engine.PhasePrefill
	}
	if err := r.s.ms.Acquire(lp.ctx, p); err != nil && lp.ctx.Err() == nil {
		lp.finish(r, FinishError, "", err)
	}
}
