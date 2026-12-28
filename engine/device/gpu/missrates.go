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

// missEst is a card's miss rates: the uploads' and the host runs' as the
// steps measure them, recent samples weighing most (rateEst), and the tune
// store's (saved), which a process prices every step at where it holds
// them (frozen) so two processes make the same choices.
type missEst struct {
	mu       sync.Mutex
	up, host rateEst
	saved    missRatesV
	primed   bool
	frozen   bool
}

// missRates is the rates a step is priced at: the tune store's for the
// card where it holds them (frozen), else the steps' own, recent ones
// weighing most. The store is read at the first ask (primeMissRates).
func (g *devTier) missRates() (up, host float64, frozen bool) {
	g.miss.mu.Lock()
	defer g.miss.mu.Unlock()
	if !g.miss.primed {
		g.primeMissRates()
	}
	if g.miss.frozen {
		return g.miss.saved.Up, g.miss.saved.Host, true
	}
	return g.miss.up.rate(), g.miss.host.rate(), false
}

// primeMissRates, under g.miss.mu, reads what the tune store holds of the
// card and its driver, once. Where it holds both rates, every step of the
// process is priced at them (frozen): which side runs a step's misses, and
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
	k, ok := tune.CardKey(g.dev, missRatesTuner, missRatesRev, "")
	if !ok {
		return
	}
	b, ok := e.Load(k)
	var v missRatesV
	if !ok || json.Unmarshal(b, &v) != nil {
		return
	}
	if g.miss.up.secs == 0 && v.Up > 0 {
		g.miss.up = rateEst{bytes: v.Up * missPriorSecs, secs: missPriorSecs}
	}
	if g.miss.host.secs == 0 && v.Host > 0 {
		g.miss.host = rateEst{bytes: v.Host * missPriorSecs, secs: missPriorSecs}
	}
	g.MissRatesPrimed = v.Up > 0 && v.Host > 0
	if g.MissRatesPrimed && !g.kb.missLive {
		g.miss.saved, g.miss.frozen = v, true
		g.MissRatesFrozen = true
	}
}

// keepMissRates saves the card's miss rates, as its steps last measured
// them, in the tune store for the next process (primeMissRates): where the
// store held none, under TuneForce, or with WithMissLive. Rates the process
// was frozen at stay as they are: a store rewritten by every process would
// price the next one differently.
func (g *devTier) keepMissRates() {
	e := g.kb.store.Entries()
	g.miss.mu.Lock()
	frozen := g.miss.frozen
	g.miss.mu.Unlock()
	if e == nil || g.dev == nil || frozen {
		return
	}
	g.miss.mu.Lock()
	v := missRatesV{Up: g.miss.up.rate(), Host: g.miss.host.rate()}
	g.miss.mu.Unlock()
	k, ok := tune.CardKey(g.dev, missRatesTuner, missRatesRev, "")
	if v.Up <= 0 && v.Host <= 0 || !ok {
		return
	}
	b, err := json.Marshal(v)
	if err == nil {
		err = e.Save(k, b)
	}
	if err != nil && g.kb.verbose {
		fmt.Fprintf(os.Stderr, "jitllm: %s: the miss rates were not kept: %v\n", g.dev.Name(), err)
	}
}
