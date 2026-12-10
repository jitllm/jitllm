package cost

import (
	"fmt"
	"reflect"
	"slices"
	"sync"

	"github.com/jitllm/jitllm/composer"
)

// Kept is a Former that keeps the kernels r forms of one model, by the run
// of parts, the device and the step, so pricing the model again forms only
// what it has not formed before: another placement of parts it has priced
// on those devices, or a step of the same rows and no more keys, prices the
// kernels it kept, at the step asked, as an instance runs the kernels it
// formed at its placement at every step after. A step of more keys than the
// kept kernels were formed for forms them again, for at least twice the
// keys, so no history is priced past the extents its kernels were formed
// for and a growing history forms them a few times; a history's longest
// step asked first forms them once. Each kernel's counts at the step last
// asked are kept too, so pricing it again at that step counts nothing
// again. The kernels are shared and are not the caller's to change.
type Kept struct {
	r      Former
	f      composer.Model
	mu     sync.Mutex
	runs   map[keptKey]*keptRun
	formed int
	// pmu holds counts, each kernel's on each device at the step it was
	// last priced at, while a price reads them.
	pmu    sync.Mutex
	counts map[countKey]*counts
	steps  map[countKey]composer.Step
}

type countKey struct {
	k *composer.Kernel
	d Device
}

type keptKey struct {
	first, n int
	d        composer.Device
	s        composer.Step
}

type keptRun struct {
	keys int
	ks   []*composer.Kernel
	err  error
}

// Keep is a Kept of model f's kernels, formed by r.
func Keep(r Former, f composer.Model) *Kept {
	return &Kept{r: r, f: f, runs: map[keptKey]*keptRun{}, counts: map[countKey]*counts{}, steps: map[countKey]composer.Step{}}
}

// Kernels is the run's kernels at step s, formed by the Kept's former where
// it holds none formed for as many keys.
func (c *Kept) Kernels(f composer.Model, run []composer.PartPlan, first int, s composer.Step) ([]*composer.Kernel, error) {
	if len(run) == 0 {
		return nil, nil
	}
	if v := reflect.ValueOf(f); v.Comparable() && reflect.ValueOf(c.f).Comparable() && f != c.f {
		return nil, fmt.Errorf("cost: kernels kept for one model asked for another")
	}
	k := keptKey{first: first, n: len(run), d: run[0].Device, s: s}
	k.s.Keys = 0
	c.mu.Lock()
	defer c.mu.Unlock()
	x, ok := c.runs[k]
	if ok && x.keys >= s.Keys {
		return x.ks, x.err
	}
	at := s
	if ok {
		at.Keys = max(s.Keys, 2*x.keys)
		c.forget(x.ks)
	}
	ks, err := c.r.Kernels(f, run, first, at)
	c.runs[k] = &keptRun{keys: at.Keys, ks: ks, err: err}
	c.formed++
	return ks, err
}

// forget drops the counts of kernels ks, formed again.
func (c *Kept) forget(ks []*composer.Kernel) {
	c.pmu.Lock()
	defer c.pmu.Unlock()
	for key := range c.counts {
		if slices.Contains(ks, key.k) {
			delete(c.counts, key)
			delete(c.steps, key)
		}
	}
}

// counted is kernel k's counts at m's step on m's device, counted where
// the Kept holds none at that step. Its caller holds pmu.
func (c *Kept) counted(k *composer.Kernel, m *costModel) *counts {
	key := countKey{k: k, d: m.d}
	if n, ok := c.counts[key]; ok && c.steps[key] == m.s {
		return n
	}
	n := m.count(k)
	c.counts[key], c.steps[key] = n, m.s
	return n
}

// Lower is the kept former's lowering, where it lowers.
func (c *Kept) Lower(ks []*composer.Kernel, d composer.Device) ([]composer.PartCode, error) {
	r, ok := c.r.(Composer)
	if !ok {
		return nil, fmt.Errorf("cost: the kept former does not lower")
	}
	return r.Lower(ks, d)
}

// Formed is how many runs the Kept has had formed.
func (c *Kept) Formed() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.formed
}
