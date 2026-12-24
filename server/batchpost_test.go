package server

import (
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
)

// TestStepPostMakesEachTokenOnce: every token a step hands the helper
// becomes one event on its row, in order, whether the helper ran it beside
// the step or the loop took it back after (wait). Three rounds of many rows:
// the first round's post has no helper, so the loop makes every job of it
// itself (postedBack); the helper claims every job of the rounds after. A
// helper's post cannot stand in for the first round, since the runtime may
// preempt the loop between start and wait even on one P. The violation: a
// job run twice or never shows as a row's text, and a wait that leaves the
// unclaimed jobs to the helper makes none of the first round's.
func TestStepPostMakesEachTokenOnce(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	v := fakeVocab{pieces: map[int32]string{1: "a", 2: "b", 3: "c"}}
	var posted, back atomic.Int64
	alone := &stepPost{work: make(chan struct{}, 1), posted: &posted, back: &back}
	p := newStepPost(&posted, &back)
	defer p.close()
	const rows, rounds = 64, 3
	rs := make([]*row, rows)
	for i := range rs {
		rs[i] = &row{stream: newStreamText(v.next, nil), notify: make(chan struct{}, 1)}
	}
	for round := range rounds {
		p := p
		if round == 0 {
			p = alone
		}
		for _, r := range rs {
			id := int32(round%3 + 1)
			r.out = append(r.out, id)
			p.add(r, id, round, nil)
		}
		p.start()
		for round > 0 {
			p.mu.Lock()
			claimed := p.next
			p.mu.Unlock()
			if claimed == rows {
				break
			}
			runtime.Gosched()
		}
		p.wait()
		if round == 0 && back.Load() != rows {
			t.Fatalf("the loop made %d of the %d jobs no helper could reach", back.Load(), rows)
		}
	}
	if posted.Load() != rows*rounds {
		t.Fatalf("%d tokens posted, want %d", posted.Load(), rows*rounds)
	}
	for i, r := range rs {
		var b strings.Builder
		for _, ev := range r.take() {
			b.WriteString(ev.Token.Text)
		}
		if b.String() != "abc" {
			t.Fatalf("row %d's events read %q, want %q", i, b.String(), "abc")
		}
	}
}
