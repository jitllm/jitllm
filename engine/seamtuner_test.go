package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/tune"
)

// TestSeamTunerAdoptsOnlyPastTheMargin drives the seam tuner's decision
// with rates: a host arm clearly faster than the incumbent is adopted, one inside SeamTuneMargin is not (the two must not flap), a slower
// one is not, and a dispersed measurement keeps the incumbent.
func TestSeamTunerAdoptsOnlyPastTheMargin(t *testing.T) {
	run := func(incumbent, host []float64) *seamTuner {
		tu := &seamTuner{on: true, cands: []int{93, 0}, best: 93, chal: 0, rounds: 3}
		for r := 0; !tu.settled; r++ {
			// ABBA: incumbent, host, host, incumbent.
			for q := 0; q < 4 && !tu.settled; q++ {
				i := r % len(incumbent)
				if q == 1 || q == 2 {
					tu.observe(nil, host[i])
				} else {
					tu.observe(nil, incumbent[i])
				}
			}
		}
		return tu
	}
	steady := []float64{0.28, 0.281, 0.279}
	if tu := run(steady, []float64{0.33, 0.331, 0.329}); tu.best != 0 {
		t.Fatalf("a host 18%% faster was not adopted (%s)", tu.why)
	}
	if tu := run(steady, []float64{0.29, 0.291, 0.289}); tu.best != 93 {
		t.Fatalf("a host 3.5%% faster, inside the margin, was adopted (%s)", tu.why)
	}
	if tu := run(steady, []float64{0.20, 0.201, 0.199}); tu.best != 93 {
		t.Fatalf("a slower host was adopted (%s)", tu.why)
	}
	if tu := run(steady, []float64{0.20, 0.45, 0.30}); tu.best != 93 {
		t.Fatalf("a dispersed measurement switched the placement (%s)", tu.why)
	}
}

// TestSeamScheduleReachesTheSessionsTuner: a session's schedule (the server's
// TuneSeamRequest) shapes the tuner it armed -- more rounds take more runs to
// decide -- and a zero keeps what the tuner has.
func TestSeamScheduleReachesTheSessionsTuner(t *testing.T) {
	runs := func(rounds int) int {
		s := &Instance{seam: &seamTuner{on: true, cands: []int{93, 0}, best: 93, chal: 0, warmup: 32, perRun: 24, rounds: 3}}
		s.SetSeamSchedule(0, 7, rounds)
		if s.seam.warmup != 32 || s.seam.perRun != 7 {
			t.Fatalf("schedule warmup %d perRun %d: want 32 kept and 7 taken", s.seam.warmup, s.seam.perRun)
		}
		n := 0
		for ; !s.seam.settled && n < 1000; n++ {
			s.seam.observe(nil, 1)
		}
		return n
	}
	if a, b := runs(0), runs(6); b <= a {
		t.Fatalf("six rounds decided in %d runs, three in %d: the session's rounds did not reach the tuner", b, a)
	}
}

// TestSeamTunerResumesItsAnswer has a seam tuner decide that the host is
// faster and keep the answer in a tune store; a second tuner under the same
// key starts settled on it, timing no run; one under another key (another
// card, driver, model or seam) tunes again; and a dispersed measurement
// keeps nothing.
func TestSeamTunerResumesItsAnswer(t *testing.T) {
	e := tune.NewMemory()
	k := tune.Key{Tuner: "seam", Rev: seamRev, Device: "ptx|uuid:aa", Driver: "cuda13000", Shape: "jlm:x|blocks=93|cpu|y"}
	tuner := func(k tune.Key) *seamTuner {
		tu := &seamTuner{on: true, cands: []int{93, 0}, best: 93, chal: 0, rounds: 3, store: e, key: k, keep: true}
		tu.resume()
		return tu
	}
	decide := func(tu *seamTuner, host []float64) int {
		runs := 0
		for r := 0; !tu.settled; r++ {
			for q := 0; q < 4 && !tu.settled; q++ {
				if q == 1 || q == 2 {
					tu.observe(nil, host[r%len(host)])
				} else {
					tu.observe(nil, 0.28)
				}
				runs++
			}
		}
		return runs
	}
	first := tuner(k)
	if first.resumed || decide(first, []float64{0.33, 0.331, 0.329}) == 0 || first.best != 0 {
		t.Fatalf("the first tuner settled on %d (%s)", first.best, first.why)
	}
	second := tuner(k)
	if !second.resumed || !second.settled || second.best != 0 || second.runs != 0 {
		t.Fatalf("the second tuner resumed %v settled %v on %d after %d runs", second.resumed, second.settled, second.best, second.runs)
	}
	other := k
	other.Driver = "cuda13010"
	if tu := tuner(other); tu.resumed || tu.settled {
		t.Fatal("a tuner under another driver resumed the answer")
	}
	noisy := k
	noisy.Shape = "jlm:z|blocks=93|cpu|y"
	if tu := tuner(noisy); decide(tu, []float64{0.20, 0.45, 0.30}) == 0 || tuner(noisy).resumed {
		t.Fatal("a dispersed measurement was kept")
	}
}
