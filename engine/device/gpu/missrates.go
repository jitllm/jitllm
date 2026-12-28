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
	missRatesRev   = 2
)

// missPriorSecs is the weight a saved rate starts a process's estimate at,
// in seconds of samples: about one decode step's pages at either side's
// rate, so the first live samples outweigh it within a few steps.
const missPriorSecs = 4e-3

// missRatesV is what the tune store keeps: the upload and host rates of
// each phase (0 one-row, 1 several rows), in bytes a second, 0 for one not
// measured.
type missRatesV struct {
	Up, Host [2]float64
}

// missEst is a card's miss rates by phase: the uploads' and the host runs'
// as the steps measure them, recent samples weighing most (rateEst), and the
// tune store's (saved), which a process prices every step of a phase at
// where it holds that phase's (frozen) so two processes make the same
// choices.
type missEst struct {
	mu       sync.Mutex
	up, host [2]rateEst
	saved    missRatesV
	primed   bool
	frozen   [2]bool
}

// missRates is the rates a step of phase ph is priced at: the tune store's
// for the card where it holds them (frozen), else the phase's steps' own,
// recent ones weighing most. The store is read at the first ask
// (primeMissRates).
func (g *devTier) missRates(ph int) (up, host float64, frozen bool) {
	g.miss.mu.Lock()
	defer g.miss.mu.Unlock()
	if !g.miss.primed {
		g.primeMissRates()
	}
	if g.miss.frozen[ph] {
		return g.miss.saved.Up[ph], g.miss.saved.Host[ph], true
	}
	return g.miss.up[ph].rate(), g.miss.host[ph].rate(), false
}

// primeMissRates, under g.miss.mu, reads what the tune store holds of the
// card and its driver, once. Where it holds both rates of a phase, every
// step of that phase in the process is priced at them (frozen): which side
// runs a step's misses, and so its logits, is the same in every process on
// that store. With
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
	// A prompt-phase side the store lacks takes the one-row phase's: a
	// process whose prompt steps never ran on one side would otherwise
	// measure them live, apart from the next process. Never the reverse (a
	// decode priced at a prompt's host rate may never run on the host).
	if v.Up[1] == 0 {
		v.Up[1] = v.Up[0]
	}
	if v.Host[1] == 0 {
		v.Host[1] = v.Host[0]
	}
	held := 0
	for ph := range v.Up {
		if g.miss.up[ph].secs == 0 && v.Up[ph] > 0 {
			g.miss.up[ph] = rateEst{bytes: v.Up[ph] * missPriorSecs, secs: missPriorSecs}
		}
		if g.miss.host[ph].secs == 0 && v.Host[ph] > 0 {
			g.miss.host[ph] = rateEst{bytes: v.Host[ph] * missPriorSecs, secs: missPriorSecs}
		}
		if v.Up[ph] > 0 && v.Host[ph] > 0 {
			held++
			g.miss.frozen[ph] = !g.kb.missLive
		}
	}
	g.miss.saved = v
	g.MissRatesPrimed = held == len(v.Up)
	g.MissRatesFrozen = g.MissRatesPrimed && !g.kb.missLive
}

// keepMissRates saves the card's miss rates, as its steps last measured
// them, in the tune store for the next process (primeMissRates): a phase the
// store held none of, or every phase under TuneForce or with WithMissLive.
// Rates the process was frozen at stay as they are: a store rewritten by
// every process would price the next one differently.
func (g *devTier) keepMissRates() {
	e := g.kb.store.Entries()
	if e == nil || g.dev == nil {
		return
	}
	g.miss.mu.Lock()
	var v missRatesV
	measured := false
	for ph := range v.Up {
		if g.miss.frozen[ph] {
			v.Up[ph], v.Host[ph] = g.miss.saved.Up[ph], g.miss.saved.Host[ph]
			continue
		}
		v.Up[ph], v.Host[ph] = g.miss.up[ph].rate(), g.miss.host[ph].rate()
		measured = measured || v.Up[ph] > 0 || v.Host[ph] > 0
	}
	g.miss.mu.Unlock()
	k, ok := tune.CardKey(g.dev, missRatesTuner, missRatesRev, "")
	if !measured || !ok {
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
