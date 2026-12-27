package sched

import (
	"sync/atomic"
	"time"
)

// lending is the cores the crews leave to work beside them (Crews.Lend) and
// the goroutines that work fans out on (Crews.Fan).
type lending struct {
	// cores is every live Lend's n summed, holders how many are live: each
	// holder's own goroutine is one of the cores' users.
	cores, holders atomic.Int64
	// fanned is the goroutines Fan granted past their callers' own, until
	// released.
	fanned atomic.Int64
	// ranAt is when a caller last ran a token on the crews (Ran).
	ranAt atomic.Int64
}

// Lend keeps n of every crew's cores for work beside the crews until release
// runs: a model composing while another decodes. A crew's regions run on its
// other cores and the workers past them park rather than spin, so the work
// beside them has cores of its own instead of taking a worker's mid-region --
// a region waits for its slowest joined worker, and a worker the Go scheduler
// put behind the work's goroutines held a decode token for hundreds of
// milliseconds. Lends add up, a crew keeping one core at least; release is
// safe to call twice.
func (c *Crews) Lend(n int) (release func()) {
	if c == nil || n < 1 {
		return func() {}
	}
	c.lend.cores.Add(int64(n))
	c.lend.holders.Add(1)
	var done atomic.Bool
	return func() {
		if done.Swap(true) {
			return
		}
		c.lend.holders.Add(-1)
		c.lend.cores.Add(-int64(n))
	}
}

// Lent is the cores the live Lends keep.
func (c *Crews) Lent() int {
	if c == nil {
		return 0
	}
	return int(c.lend.cores.Load())
}

// Fan is how many goroutines work beside the crews may run on, of the want
// it could use, and the release that gives them back once they are done. The
// caller's goroutine is one of them, so the answer is at least 1. While cores
// are lent and a session decoded within the grace (RanRecently), the answer
// is what the lent cores leave past the holders' goroutines and those already
// fanned out: work fanned inside fanned work shares the same cores rather
// than multiplying past them, however many ask at once. Otherwise it is want:
// no decoder is there to take a core from, and the work runs wide.
func (c *Crews) Fan(want int) (n int, release func()) {
	n = max(want, 1)
	if c == nil {
		return n, func() {}
	}
	if l := c.lend.cores.Load(); l > 0 && c.RanRecently() {
		past := int64(n - 1)
		for {
			f := c.lend.fanned.Load()
			free := l - c.lend.holders.Load() - f
			extra := max(min(past, free), 0)
			if c.lend.fanned.CompareAndSwap(f, f+extra) {
				return 1 + int(extra), func() { c.lend.fanned.Add(-extra) }
			}
		}
	}
	extra := int64(n - 1)
	c.lend.fanned.Add(extra)
	return n, func() { c.lend.fanned.Add(-extra) }
}

// Ran records that a caller ran a token on the crews now: a decoding
// session's step (RanRecently). One clock read and a store, so a warm token
// still allocates nothing.
func (c *Crews) Ran() {
	if c != nil {
		c.lend.ranAt.Store(time.Now().UnixNano())
	}
}

// RanRecently reports whether a caller ran a token on the crews within
// ranGrace: a session decoding on them, which work beside them would stall.
func (c *Crews) RanRecently() bool {
	if c == nil {
		return false
	}
	t := c.lend.ranAt.Load()
	return t != 0 && time.Duration(time.Now().UnixNano()-t) < ranGrace
}

// ranGrace is how long after its last token a session still counts as
// decoding: a streaming client's gaps between tokens are short against it.
// It is a choice, as cpudev's decodeGrace is; no measurement places it.
const ranGrace = 250 * time.Millisecond

// keeps is the participants a crew of n cores runs a region on while cores
// are lent: n less the lent cores, one at least.
func (p *Pool) keeps(n int) int {
	if p.crews == nil {
		return n
	}
	if l := int(p.crews.lend.cores.Load()); l > 0 {
		return max(min(n, len(p.cpus)-l), 1)
	}
	return n
}

// lentOut reports whether participant id of p is past the cores a lend
// leaves it, and so parks rather than spins for the next region.
func (p *Pool) lentOut(id int) bool { return p.crews != nil && id >= p.keeps(len(p.cpus)) }
