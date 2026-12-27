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

// missEst is a card's miss rates, the uploads' and the host runs', recent
// samples weighing most (rateEst), and whether they were started from the
// tune store (primed).
type missEst struct {
	mu       sync.Mutex
	up, host rateEst
	primed   bool
}

// missRates is the card's miss rates now, started from the tune store at
// the first ask (primeMissRates).
func (g *devTier) missRates() (up, host float64) {
	g.miss.mu.Lock()
	defer g.miss.mu.Unlock()
	if !g.miss.primed {
		g.primeMissRates()
	}
	return g.miss.up.rate(), g.miss.host.rate()
}

// primeMissRates, under g.miss.mu, starts the card's miss rates from what the tune store
// holds of the card and its driver, once: a process then prices its first
// steps as the last one measured them, and the rates follow the steps from
// there (rateEst). Nothing is read where the caller asks the devices
// measured again (TuneForce) or the store keeps nothing of the card.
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
}

// keepMissRates saves the device's miss rates, as its steps last measured
// them, in the tune store for the next process (primeMissRates).
func (g *devTier) keepMissRates() {
	e := g.kb.store.Entries()
	if e == nil || g.dev == nil {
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
