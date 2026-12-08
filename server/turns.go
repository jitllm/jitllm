package server

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/nn"
)

// Token-level sharing (Config.TurnLeases): the models loaded on one card alone
// take turns on it (engine.Turns), the card's turn passing between tokens. A
// one-at-a-time generate holds its own lease and waits for its turn on its own
// goroutine. The step loop holds every row's: it asks without waiting
// (askCtx), steps the rows whose lease it got, and a row refused waits for the
// next iteration, its sampled token fed then (refeed); when no row got one, the
// loop hands every row's lease back, so the turn can pass, and waits for its
// model's next (awaitTurn).

// turnCard is the one card a load names, by device name, "" for a load that
// names none, several, or a backend's every device.
func turnCard(devIDs []string) string {
	if len(devIDs) != 1 || !strings.Contains(devIDs[0], ":") {
		return ""
	}
	return nn.DeviceName(devIDs[0])
}

// turnsOn is card's turns, made at its first model.
func (e *Engine) turnsOn(card string) *engine.Turns {
	e.mu.Lock()
	defer e.mu.Unlock()
	if t := e.turns[card]; t != nil {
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
	t := engine.NewTurns(card, q, engine.WithTurnDeadlines(ttft, tbt))
	e.turns[card] = t
	return t
}

// TurnStats is what card's turns have done, false when it takes none.
func (e *Engine) TurnStats(card string) (engine.TurnStats, bool) {
	e.mu.RLock()
	t := e.turns[nn.DeviceName(card)]
	e.mu.RUnlock()
	if t == nil {
		return engine.TurnStats{}, false
	}
	return t.Stats(), true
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
