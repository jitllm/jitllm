package gpu

import (
	"encoding/json"
	"fmt"
	"os"
	"sync"

	"github.com/jitllm/jitllm/engine/tune"
)

// missRatesTuner and missRatesRev name the miss rates in the tune store.
const (
	missRatesTuner = "gpu.miss.rates"
	missRatesRev   = 1
)

// missPriorSecs is the weight a saved rate starts a process's estimate at,
// in seconds of samples: about one decode step's pages at either side's
// rate, so the first live samples outweigh it within a few steps.
const missPriorSecs = 4e-3

// missRatesV is what the tune store keeps: the upload and host rates, in
// bytes a second, 0 for one not measured.
type missRatesV struct {
	Up, Host float64
}

// missShape is the tune store's shape for phase ph's rates: a decode
// token's (0) keeps the key the store held before the phases were apart.
func missShape(ph int) string {
	if ph == 1 {
		return "rows"
	}
	return ""
}

// missEst is a card's miss rates, a phase at a time (0 one-row, 1 several
// rows): the uploads' and the host runs' as the steps measure them, recent
// samples weighing most (rateEst), and the tune store's (saved), which a
// process prices every step of the phase at where it holds them (frozen) so
// two processes make the same choices.
type missEst struct {
	mu       sync.Mutex
	up, host [2]rateEst
	saved    [2]missRatesV
	primed   bool
	frozen   [2]bool
}

// missRates is the rates a step of phase ph is priced at: the tune store's
// for the card where it holds them (frozen), else the steps' own, recent
// ones weighing most. The store is read at the first ask (primeMissRates).
func (g *devTier) missRates(ph int) (up, host float64, frozen bool) {
	g.miss.mu.Lock()
	defer g.miss.mu.Unlock()
	if !g.miss.primed {
		g.primeMissRates()
	}
	if g.miss.frozen[ph] {
		return g.miss.saved[ph].Up, g.miss.saved[ph].Host, true
	}
	return g.miss.up[ph].rate(), g.miss.host[ph].rate(), false
}

// primeMissRates, under g.miss.mu, reads what the tune store holds of the
// card and its driver, once, a phase at a time; a rate the store lacks for
// one phase is the other's, so a store kept before the phases were apart
// prices both. Where it holds both rates, every step of the phase is
// priced at them (frozen): which side runs a step's misses, and
// so its logits, is the same in every process on that store. With
// WithMissLive the saved rates only start the steps' own estimate, which
// then follows them. Nothing is read where the caller asks the devices
// measured again (TuneForce) or the store keeps nothing of the card; the
// steps' own rates price them then, and are saved at Close.
func (g *devTier) primeMissRates() {
	g.miss.primed = true
	e := g.kb.store.Entries()
	if e == nil || g.dev == nil || g.kb.tune == TuneForce {
		return
	}
	var held [2]missRatesV
	for ph := range held {
		k, ok := tune.CardKey(g.dev, missRatesTuner, missRatesRev, missShape(ph))
		if !ok {
			return
		}
		if b, ok := e.Load(k); ok && json.Unmarshal(b, &held[ph]) != nil {
			held[ph] = missRatesV{}
		}
	}
	for ph := range held {
		v := held[ph]
		if v.Up <= 0 {
			v.Up = held[1-ph].Up
		}
		if v.Host <= 0 {
			v.Host = held[1-ph].Host
		}
		if g.miss.up[ph].secs == 0 && v.Up > 0 {
			g.miss.up[ph] = rateEst{bytes: v.Up * missPriorSecs, secs: missPriorSecs}
		}
		if g.miss.host[ph].secs == 0 && v.Host > 0 {
			g.miss.host[ph] = rateEst{bytes: v.Host * missPriorSecs, secs: missPriorSecs}
		}
		if v.Up > 0 && v.Host > 0 {
			g.MissRatesPrimed = true
			if !g.kb.missLive {
				g.miss.saved[ph], g.miss.frozen[ph] = v, true
			}
		}
	}
	g.MissRatesFrozen = g.miss.frozen == [2]bool{true, true}
}

// keepMissRates saves the card's miss rates, as its steps last measured
// them, in the tune store for the next process (primeMissRates): where the
// store held none, under TuneForce, or with WithMissLive, a phase at a
// time. Rates the process was frozen at stay as they are: a store
// rewritten by every process would price the next one differently.
func (g *devTier) keepMissRates() {
	e := g.kb.store.Entries()
	if e == nil || g.dev == nil {
		return
	}
	for ph := range 2 {
		g.miss.mu.Lock()
		frozen := g.miss.frozen[ph]
		v := missRatesV{Up: g.miss.up[ph].rate(), Host: g.miss.host[ph].rate()}
		g.miss.mu.Unlock()
		k, ok := tune.CardKey(g.dev, missRatesTuner, missRatesRev, missShape(ph))
		if frozen || v.Up <= 0 && v.Host <= 0 || !ok {
			continue
		}
		b, err := json.Marshal(v)
		if err == nil {
			err = e.Save(k, b)
		}
		if err != nil && g.kb.verbose {
			fmt.Fprintf(os.Stderr, "jitllm: %s: the miss rates were not kept: %v\n", g.dev.Name(), err)
		}
	}
}
