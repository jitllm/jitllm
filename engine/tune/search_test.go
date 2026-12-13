package tune_test

import (
	"testing"

	"github.com/jitllm/jitllm/engine/tune"
)

// steps is a search over settings that settles on the fastest after timing
// each once.
type steps struct {
	vals    []int
	at      int
	t       []float64
	settled bool
	best    int
}

func (s *steps) Setting() int { return s.vals[s.at] }
func (s *steps) Observe(sec float64) {
	s.t = append(s.t, sec)
	if s.at++; s.at == len(s.vals) {
		b := 0
		for i := range s.t {
			if s.t[i] < s.t[b] {
				b = i
			}
		}
		s.settled, s.best, s.at = true, s.vals[b], b
	}
}
func (s *steps) Settled() bool { return s.settled }
func (s *steps) Best() int     { return s.best }
func (s *steps) Settle(v int) bool {
	for i, x := range s.vals {
		if x == v {
			s.settled, s.best, s.at = true, v, i
			return true
		}
	}
	return false
}

// TestASearchResumesItsAnswer drives a search to its answer through the
// engine's timings, keeps it, and holds a second search under the same key
// to resuming it without timing anything; an answer that is not one of a
// search's settings, an unsettled search and a nil store resume nothing.
func TestASearchResumesItsAnswer(t *testing.T) {
	e := tune.NewMemory()
	k := tune.Key{Tuner: "groups", Rev: 1, Device: "ptx|uuid:aa", Driver: "cuda13000", Shape: "sheet=1048576"}
	first := &steps{vals: []int{1, 2, 4, 8}}
	cost := map[int]float64{1: 4, 2: 3, 4: 1, 8: 2}
	if err := tune.Keep(e, k, first); err != nil {
		t.Fatal(err)
	}
	if _, ok := e.Load(k); ok {
		t.Fatal("an unsettled search was kept")
	}
	runs := 0
	for !first.Settled() {
		first.Observe(cost[first.Setting()])
		runs++
	}
	if first.Best() != 4 || runs != 4 {
		t.Fatalf("settled on %d after %d runs", first.Best(), runs)
	}
	if err := tune.Keep(e, k, first); err != nil {
		t.Fatal(err)
	}
	second := &steps{vals: []int{1, 2, 4, 8}}
	if !tune.Resume(e, k, second) || !second.Settled() || second.Setting() != 4 || len(second.t) != 0 {
		t.Fatalf("the second search resumed %v at %d after %d timings", second.Settled(), second.Setting(), len(second.t))
	}
	if tune.Resume(e, k, &steps{vals: []int{1, 2}}) {
		t.Fatal("a search resumed a setting it does not have")
	}
	if tune.Resume(nil, k, &steps{vals: []int{4}}) || tune.Keep(nil, k, first) != nil {
		t.Fatal("a nil store held an answer")
	}
	other := k
	other.Driver = "cuda13010"
	if tune.Resume(e, other, &steps{vals: []int{1, 2, 4, 8}}) {
		t.Fatal("a search under another driver resumed the answer")
	}
}
