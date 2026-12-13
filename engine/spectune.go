package engine

import (
	"strconv"

	"github.com/jitllm/jitllm/engine/tune"
)

// The adaptive draft count's answer, kept in the instance's tune store per
// placement: the count a session settled at, or none where it retired --
// where no count could beat decode even with every draft accepted, on the
// costs it measured (choose). The costs are the device's and the model's,
// so the next session on the same placement starts from them: a retired
// answer starts it retired, the prediction block never run, and a count
// starts its first rounds at that count while the prices come in.

// specTuneRev is the answer's revision in the tune store.
const specTuneRev = 1

// specKeepAfter is how many rounds a session runs before its most chosen
// count is worth keeping: fewer is mostly the search's first rounds.
const specKeepAfter = 32

// WithSpecTuned is whether the adaptive draft count starts from the
// instance's tune store's answer for this placement and keeps its own there
// (on by default; WithTuneStore names the store). Off, every session
// measures from nothing and keeps nothing. A fixed count (WithSpecDraft)
// neither reads nor keeps one.
func WithSpecTuned(on bool) SpecOption { return func(o *specOpts) { o.untuned = !on } }

// specAnswer is the answer as a tune.Search over the counts 0 to
// specMaxDraft, 0 the retired one: the store resumes and keeps it.
type specAnswer struct {
	k       int
	settled bool
}

func (a *specAnswer) Setting() int    { return a.k }
func (a *specAnswer) Observe(float64) {}
func (a *specAnswer) Settled() bool   { return a.settled }
func (a *specAnswer) Best() int       { return a.k }

func (a *specAnswer) Settle(v int) bool {
	if v < 0 || v > specMaxDraft {
		return false
	}
	a.k, a.settled = v, true
	return true
}

// specKey is the answer's key: the trunk's first card and its driver, or
// the CPU device where no block is on a card; the model's shape; how many of
// the trunk's blocks and the prediction block's are on cards; and the CPU
// beside them. False where the store or a device is not known.
func (s *Instance) specKey(d *Instance) (tune.Key, bool) {
	if s.opt.tune == nil || s.opt.seamPeer == "" {
		return tune.Key{}, false
	}
	n := 0
	if d != nil {
		n = d.GPULayers()
	}
	shape := tune.ModelShape(s.m.Container) + "|blocks=" + strconv.Itoa(s.GPULayers()) + "|draft=" + strconv.Itoa(n)
	if s.GPULayers() == 0 && n == 0 {
		return tune.Key{Tuner: "spec", Rev: specTuneRev, Device: s.opt.seamPeer, Shape: shape}, true
	}
	tk, ok := s.device.(tuneKeyed)
	if !ok {
		return tune.Key{}, false
	}
	return tk.TuneKey(0, "spec", specTuneRev, shape+"|"+s.opt.seamPeer)
}

// resume reads the store's answer for this placement into the session.
func (sp *Speculator) resume() {
	o := sp.opt
	if sp.d == nil || o.draft > 0 || o.sched != nil || o.untuned {
		return
	}
	if k, ok := sp.t.specKey(sp.d); ok {
		sp.resumeAt(sp.t.opt.tune.Entries(), k)
	}
}

// resumeAt starts the session from e's answer under k, and keeps its own
// there at Close.
func (sp *Speculator) resumeAt(e tune.Entries, k tune.Key) {
	sp.key, sp.store = k, e
	var a specAnswer
	if !tune.Resume(sp.store, sp.key, &a) {
		return
	}
	sp.stats.Resumed = true
	if a.k == 0 {
		sp.retired, sp.stats.Retired = true, true
		return
	}
	sp.prior = a.k
}

// keep saves the session's answer: retired where it retired on its own
// measurements, else the count it chose most once it ran specKeepAfter
// rounds, nothing where that is none.
func (sp *Speculator) keep() error {
	if sp.store == nil || sp.kept {
		return nil
	}
	a := specAnswer{settled: true}
	switch {
	case sp.retired && sp.stats.Resumed && sp.prior == 0, sp.stats.Stopped:
		return nil
	case sp.retired:
	case sp.stats.Rounds < specKeepAfter:
		return nil
	default:
		for k := 1; k < len(sp.chosen); k++ {
			if sp.chosen[k] > sp.chosen[a.k] {
				a.k = k
			}
		}
		if a.k == 0 {
			return nil
		}
	}
	sp.kept = true
	return tune.Keep(sp.store, sp.key, &a)
}
