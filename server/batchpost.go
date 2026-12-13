package server

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// stepPost is the step loop's helper goroutine: while a step runs on the
// device or the pool, it turns the tokens the step feeds into text and
// events (streamText.push, row.push), the Go work a token costs that the
// step does not depend on.
//
// What moved off the critical path, by construction: each token's text
// (streamText.push, which decodes only the ids new since the last push),
// the event's allocation and its append to the row's outbox, and the wake
// of the request goroutine. What stays on it: sampling (the step needs the token)
// and, for a row with stop strings, the text, since a stop string decides
// whether the token is fed at all.
//
// The loop adds jobs before the step (add), hands them over (start) and
// takes back after it whatever the helper has not claimed (wait); a job
// touches only its row's stream and outbox, which nothing else touches until
// wait returns. Every path that retires a row runs after wait, so a row's
// last token event precedes its flushed tail and its done.
//
// Neither end blocks on the other being scheduled: start only signals, and
// wait runs the unclaimed jobs itself and then waits for the one the helper
// is in, if any. A helper the Go scheduler has not run while a device step
// held the loop's thread in a call costs the loop that work, never a wake.
type stepPost struct {
	// adds is what the loop queues for the next start; jobs, next and
	// running are the started batch, its next unclaimed job and how many
	// claimed ones are still running, under mu.
	adds    []postJob
	mu      sync.Mutex
	jobs    []postJob
	next    int
	running int
	busy    bool
	work    chan struct{}
	// posted counts the jobs done, back those of them the loop ran itself
	// (batchCounters).
	posted, back *atomic.Int64
}

// postJob is one sampled token of one row: its id and its index in the
// completion.
type postJob struct {
	r     *row
	id    int32
	index int
	lp    *TokenLogprob
}

func newStepPost(posted, back *atomic.Int64) *stepPost {
	p := &stepPost{work: make(chan struct{}, 1), posted: posted, back: back}
	go p.serve()
	return p
}

func (p *stepPost) serve() {
	for range p.work {
		p.drain()
	}
}

// drain runs started jobs until none is left unclaimed, reporting how many it
// ran.
func (p *stepPost) drain() int {
	n := 0
	for {
		p.mu.Lock()
		if p.next >= len(p.jobs) {
			p.mu.Unlock()
			return n
		}
		j := p.jobs[p.next]
		p.next++
		p.running++
		p.mu.Unlock()
		r := j.r
		chunk, _, _ := r.stream.push(r.out[:j.index+1])
		r.push(Event{Kind: EventToken, Token: &Token{ID: j.id, Text: chunk, Think: r.stream.thought(), Index: j.index,
			Logprob: j.lp}})
		n++
		p.mu.Lock()
		p.running--
		p.mu.Unlock()
	}
}

// add queues a token of r for the next start. r.out holds it already.
func (p *stepPost) add(r *row, id int32, index int, lp *TokenLogprob) {
	p.adds = append(p.adds, postJob{r, id, index, lp})
}

// start hands the queued jobs to the helper.
func (p *stepPost) start() {
	if len(p.adds) == 0 {
		return
	}
	p.busy = true
	p.mu.Lock()
	p.jobs, p.adds = p.adds, p.jobs
	p.next = 0
	p.mu.Unlock()
	select {
	case p.work <- struct{}{}:
	default:
	}
}

// wait returns once the started jobs are done, running those the helper has
// not claimed; with none started it returns at once, so a path that retires
// a row may call it whenever.
func (p *stepPost) wait() {
	if !p.busy {
		return
	}
	p.back.Add(int64(p.drain()))
	for {
		p.mu.Lock()
		running := p.running
		p.mu.Unlock()
		if running == 0 {
			break
		}
		// The helper is inside one job, a token's text and event.
		runtime.Gosched()
	}
	p.mu.Lock()
	p.posted.Add(int64(len(p.jobs)))
	clear(p.jobs)
	p.jobs = p.jobs[:0]
	p.mu.Unlock()
	p.busy = false
}

// close ends the helper. The loop has stopped, so nothing is started.
func (p *stepPost) close() { close(p.work) }
