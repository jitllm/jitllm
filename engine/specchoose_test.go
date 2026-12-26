package engine

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
)

// TestSpecChooseFollowsTheCosts holds the adaptive draft count to its prices
// with no device: a verification flat in its rows (a pass bound by its
// weights) drafts, one linear in them (a host stepping rows one by one, where
// even every draft accepted cannot beat decode) retires after retireAfter
// re-tests, and a flat one at an acceptance too low to pay keeps
// re-testing instead of retiring, since acceptance is what a later round can
// change.
func TestSpecChooseFollowsTheCosts(t *testing.T) {
	ms := time.Millisecond
	session := func(verify func(rows int) time.Duration, alpha float64) *Speculator {
		sp := &Speculator{}
		for r := 0; r <= specMaxDraft+1; r++ {
			sp.vN = append(sp.vN, 0)
			sp.vRecent = append(sp.vRecent, nil)
		}
		for r := 1; r <= 2; r++ { // what the first rounds measure
			sp.vN[r] = 3
			sp.vRecent[r] = []time.Duration{verify(r), verify(r), verify(r)}
		}
		sp.offered, sp.accepted = []int64{100}, []int64{int64(alpha * 100)}
		sp.tCatch, sp.nCatch, sp.tDraft, sp.nDraft = ms, 1, ms, 1
		return sp
	}
	// rounds runs n choices, each round's drafts accepted at alpha and its
	// verification priced as Next would count them, and returns the rounds
	// drafted outside a re-check or re-test.
	rounds := func(sp *Speculator, verify func(rows int) time.Duration, alpha float64, n int) (drafted, retests int) {
		for range n {
			before, again := sp.retests, sp.againLeft > 0
			k := sp.choose()
			sp.offer(k, int(alpha*float64(k)+0.5))
			sp.vRecent[1+k] = append(sp.vRecent[1+k], verify(1+k))
			sp.vN[1+k]++
			if k > 0 && !again && sp.againLeft == 0 {
				drafted++
			}
			retests += sp.retests - before
		}
		return
	}

	flat := func(rows int) time.Duration { return 10*ms + time.Duration(rows)*ms/10 }
	if drafted, _ := rounds(session(flat, 0.8), flat, 0.8, 64); drafted < 32 {
		t.Fatalf("a flat verification at 80%% acceptance drafted %d of 64 rounds", drafted)
	}

	linear := func(rows int) time.Duration { return 10 * ms * time.Duration(rows) }
	sp := session(linear, 0.95)
	drafted, retests := rounds(sp, linear, 0.95, 64)
	if !sp.retired || !sp.stats.Retired || retests != retireAfter {
		t.Fatalf("a linear verification: retired %v after %d re-tests (want %d), %d rounds drafted",
			sp.retired, retests, retireAfter, drafted)
	}
	// An unmeasured count past the deepest measured is priced as that one, so
	// it is tried once; after that its own price stands.
	if drafted > specMaxDraft-2 {
		t.Fatalf("a linear verification drafted %d rounds outside its re-tests, more than one per unmeasured count", drafted)
	}

	sp = session(flat, 0.02)
	drafted, retests = rounds(sp, flat, 0.02, 64)
	if sp.retired || retests <= retireAfter {
		t.Fatalf("a flat verification at 2%% acceptance: retired %v after %d re-tests -- it would win at a better one",
			sp.retired, retests)
	}
	if drafted != 0 {
		t.Fatalf("a flat verification at 2%% acceptance drafted %d rounds outside its re-tests", drafted)
	}
}

// specCosts is a placement's costs as the adaptive count measures them: a
// verification of r rows, a draft step, a catch-up; and what a round that
// rejects a draft costs past its verification -- a hybrid's replay and its
// commit pass on a card -- which the verification's price does not see.
type specCosts struct {
	verify     func(rows int) time.Duration
	draft, cat time.Duration
	reject     time.Duration
	// hidden is what a drafting round costs that no price sees: a switch
	// between widths, the host's part of a round. alive is what a decode
	// round costs past its verification while the session can still draft:
	// the prediction block kept in step.
	hidden, alive time.Duration
}

// rejecting is a placement where a rejection costs a pass and a half past
// its verification -- a recurrent state rolled back and its owed rows
// committed -- which a round's parts alone price as a win at 60%
// acceptance: decode 10 ms, each row past the first 2 ms, a draft step and
// a catch-up 1 ms, a rejection 15 ms.
func rejecting() specCosts {
	return specCosts{
		verify: func(r int) time.Duration { return 10*time.Millisecond + time.Duration(r-1)*2*time.Millisecond },
		draft:  time.Millisecond, cat: time.Millisecond, reject: 15 * time.Millisecond,
	}
}

// unpriced is a placement where a drafting round costs 12 ms that no price
// sees, on verifications its parts price as a win at 70% acceptance.
func unpriced() specCosts {
	return specCosts{
		verify: func(r int) time.Duration { return 10*time.Millisecond + time.Duration(r-1)*2*time.Millisecond },
		draft:  time.Millisecond, cat: time.Millisecond, hidden: 12 * time.Millisecond,
	}
}

// expertBound is a large mixture's verification: each row reads its own
// experts, so a row costs nearly what a token does.
func expertBound() specCosts {
	return specCosts{
		verify: func(r int) time.Duration { return 500*time.Microsecond + time.Duration(r)*10*time.Millisecond },
		draft:  time.Millisecond, cat: 2 * time.Millisecond,
	}
}

// weightBound is a dense model's: a pass reads the weights once whatever its
// rows.
func weightBound() specCosts {
	return specCosts{
		verify: func(r int) time.Duration { return 10*time.Millisecond + time.Duration(r)*300*time.Microsecond },
		draft:  time.Millisecond, cat: 2 * time.Millisecond,
	}
}

// simRun is a simulated session: the counts choose gave, the tokens and
// the time.
type simRun struct {
	ks      []int
	tokens  int
	elapsed time.Duration
}

func (r simRun) rate() float64 { return float64(r.tokens) / r.elapsed.Seconds() }

// share is the fraction of rounds from..to that drafted at least one.
func (r simRun) share(from, to int) float64 {
	n := 0
	for _, k := range r.ks[from:to] {
		if k > 0 {
			n++
		}
	}
	return float64(n) / float64(to-from)
}

// simulate runs rounds of sp's adaptive count against c, each draft accepted
// with probability alpha(round) until the first rejection: what Next
// records of a round -- the drafts offered and accepted, the verification's
// price, the draft and catch-up times -- recorded alike, and a retired
// session's rounds decode at a row's price.
func simulate(sp *Speculator, c specCosts, rounds int, alpha func(int) float64, rng *rand.Rand) simRun {
	var r simRun
	for i := range rounds {
		if sp.retired {
			r.ks = append(r.ks, 0)
			r.tokens++
			r.elapsed += c.verify(1)
			continue
		}
		k := sp.choose()
		sp.chosen[min(k, specMaxDraft)]++
		r.ks = append(r.ks, k)
		d := c.verify(1 + k)
		if k > 0 {
			sp.tCatch += c.cat
			sp.nCatch++
			d += c.cat
			if k > 1 {
				sp.tDraft += time.Duration(k-1) * c.draft
				sp.nDraft += int64(k - 1)
				d += time.Duration(k-1) * c.draft
			}
		}
		if k > 0 {
			d += c.hidden
		} else {
			d += c.alive
		}
		a := 0
		for a < k && rng.Float64() < alpha(i) {
			a++
		}
		sp.offer(k, a)
		sp.price(1+k, c.verify(1+k))
		if a < k {
			d += c.reject
		}
		sp.countRound(k, 0, a+1, d)
		sp.stats.Rounds++
		r.tokens += a + 1
		r.elapsed += d
	}
	return r
}

func newSimSpec(fault specFault) *Speculator {
	return &Speculator{fault: fault}
}

// specCountChecks is what the adaptive count must do on c: where every
// row costs a token's read, give speculation up and decode within a few
// percent of decode's rate; where rows are nearly free and drafts are
// accepted, draft and beat it by half again.
func specCountChecks(fault specFault) error {
	rng := rand.New(rand.NewPCG(1, 2))
	decode := func(c specCosts) float64 { return 1 / c.verify(1).Seconds() }
	sp := newSimSpec(fault)
	r := simulate(sp, expertBound(), 600, func(int) float64 { return 0.9 }, rng)
	if !sp.retired {
		return fmt.Errorf("expert-bound: still speculating after %d rounds, counts %v", len(r.ks), r.ks[len(r.ks)-20:])
	}
	if q := r.rate() / decode(expertBound()); q < 0.97 {
		return fmt.Errorf("expert-bound: %.3f of decode's rate", q)
	}
	sp = newSimSpec(fault)
	r = simulate(sp, weightBound(), 600, func(int) float64 { return 0.9 }, rng)
	if sp.retired {
		return fmt.Errorf("weight-bound: retired")
	}
	if q := r.rate() / decode(weightBound()); q < 1.5 {
		return fmt.Errorf("weight-bound: %.3f of decode's rate", q)
	}
	// Where a rejection costs a pass and a half past its verification's
	// price, drafting is off at an acceptance the price would draft at.
	sp = newSimSpec(fault)
	r = simulate(sp, rejecting(), 600, func(int) float64 { return 0.6 }, rng)
	if q := r.rate() / decode(rejecting()); q < 0.93 {
		return fmt.Errorf("rejecting at 60%% acceptance: %.3f of decode's rate, drafted in %.2f of the rounds", q, r.share(0, len(r.ks)))
	}
	// What the prices miss, the rounds show: a count that achieved less
	// than decode is off.
	sp = newSimSpec(fault)
	r = simulate(sp, unpriced(), 600, func(int) float64 { return 0.7 }, rng)
	if q := r.rate() / decode(unpriced()); q < 0.92 {
		return fmt.Errorf("unpriced at 70%% acceptance: %.3f of decode's rate, drafted in %.2f of the rounds", q, r.share(0, len(r.ks)))
	}
	// Where keeping the prediction block in step costs decode a fifth and
	// no count drafted beats decode, the session stops.
	sp = newSimSpec(fault)
	costly := rejecting()
	costly.alive = 2500 * time.Microsecond
	r = simulate(sp, costly, 600, func(int) float64 { return 0.3 }, rng)
	if q := r.rate() / decode(costly); !sp.stats.Stopped || q < 0.9 {
		return fmt.Errorf("kept in step at a fifth of decode: stopped %v, %.3f of decode's rate", sp.stats.Stopped, q)
	}
	// Off while drafts are rejected, back on once they are accepted.
	sp = newSimSpec(fault)
	low := func(i int) float64 {
		if i < 300 {
			return 0.02
		}
		return 0.9
	}
	r = simulate(sp, weightBound(), 700, low, rng)
	if f := r.share(100, 300); f > 0.15 {
		return fmt.Errorf("rejecting: drafted in %.2f of the rounds", f)
	}
	if f := r.share(600, 700); f < 0.8 {
		return fmt.Errorf("accepting again: drafted in only %.2f of the rounds", f)
	}
	return nil
}

// TestSpecCountFollowsCostsAndAcceptance: the adaptive draft count, run
// over synthetic costs and acceptance round by round, turns speculation off
// where a verification's rows each cost a token's read (a large mixture),
// up where they are nearly free (a dense model), off while drafts are
// rejected and back on once they are not; and a count blind to the costs
// fails it.
func TestSpecCountFollowsCostsAndAcceptance(t *testing.T) {
	if err := specCountChecks(specFaultNone); err != nil {
		t.Fatal(err)
	}
	for _, f := range []struct {
		fault specFault
		what  string
	}{{faultBlindCount, "the costs"}, {faultBlindRounds, "what the rounds achieved"}} {
		if err := specCountChecks(f.fault); err == nil {
			t.Fatalf("a count blind to %s passed", f.what)
		} else {
			t.Logf("a count blind to %s fails: %v", f.what, err)
		}
	}
}

// TestSpecCountResumesFromTheStore: a session that retired keeps that in
// the tune store, and the next on the placement starts retired; one that
// settled on a count keeps it, and the next drafts it from its first round;
// a session with no store keeps nothing.
func TestSpecCountResumesFromTheStore(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	e := tune.NewMemory()
	key := tune.Key{Tuner: "spec", Rev: specTuneRev, Device: "sim", Shape: "expert"}
	sp := newSimSpec(specFaultNone)
	sp.resumeAt(e, key)
	simulate(sp, expertBound(), 600, func(int) float64 { return 0.9 }, rng)
	if err := sp.keep(); err != nil || !sp.retired {
		t.Fatalf("expert-bound: retired %v, kept: %v", sp.retired, err)
	}
	sp = newSimSpec(specFaultNone)
	sp.resumeAt(e, key)
	if !sp.retired || !sp.stats.Resumed {
		t.Fatalf("the next session started retired %v, resumed %v", sp.retired, sp.stats.Resumed)
	}

	key.Shape = "weight"
	sp = newSimSpec(specFaultNone)
	sp.resumeAt(e, key)
	r := simulate(sp, weightBound(), 200, func(int) float64 { return 0.9 }, rng)
	if err := sp.keep(); err != nil {
		t.Fatal(err)
	}
	var a specAnswer
	if !tune.Resume(e, key, &a) || a.k == 0 {
		t.Fatalf("weight-bound kept %+v", a)
	}
	sp = newSimSpec(specFaultNone)
	sp.resumeAt(e, key)
	r = simulate(sp, weightBound(), 1, func(int) float64 { return 0.9 }, rng)
	if sp.prior != a.k || r.ks[0] != a.k {
		t.Fatalf("the next session's first round drafted %d, the store's count %d", r.ks[0], a.k)
	}

	// A session with no store reads and keeps nothing.
	sp = newSimSpec(specFaultNone)
	simulate(sp, expertBound(), 600, func(int) float64 { return 0.9 }, rng)
	if err := sp.keep(); err != nil || sp.kept {
		t.Fatalf("a session with no store kept %v: %v", sp.kept, err)
	}
	t.Logf("retired kept and resumed; count %d kept and drafted first", a.k)
}

// TestSpecCountDoesNotAllocate: a warm session's choice of count, and the
// recording of a round it reads, allocate nothing (the rounds' own gate is
// TestDecodeDoesNotAllocate's spec/ arms, at a fixed count).
func TestSpecCountDoesNotAllocate(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	for _, c := range []struct {
		name  string
		costs specCosts
		alpha float64
	}{{"weight-bound", weightBound(), 0.9}, {"rejecting", weightBound(), 0.02}} {
		sp := newSimSpec(specFaultNone)
		simulate(sp, c.costs, 600, func(int) float64 { return c.alpha }, rng)
		if a := testing.AllocsPerRun(200, func() {
			k := sp.choose()
			sp.offer(k, k/2)
			sp.price(1+k, c.costs.verify(1+k))
		}); a != 0 {
			t.Fatalf("%s: a warm choice allocates %.1f times", c.name, a)
		}
	}
}

// TestSpecStartsFromTheTuneStore: the adaptive count's answer is keyed by the
// instance's placement in its tune store. A retired answer starts the next
// session retired -- no round drafts, the prediction block never runs -- and
// greedy is still plain greedy; a count's answer is drafted from the first
// round; WithSpecTuned(false) reads neither; on the CPU device and a card.
func TestSpecStartsFromTheTuneStore(t *testing.T) {
	m, openOpts := openSpecModel(t, "synth-qwen35-hybrid-mtp.gguf", WithKVF16(false))
	defer m.Close()
	prompt := m.Vocab.Encode("The capital of France is", true)
	const n = 24
	arm := func(t *testing.T, g *gpu.GPU) {
		var p gateProbes
		s, err := tune.Open(t.TempDir(), p.options("gate host")...)
		if err != nil {
			t.Fatal(err)
		}
		var dev device.Layer
		if g != nil {
			dev = g
		}
		want := plainGreedy(t, m, prompt, n, dev, openOpts...)
		in := testInstance(t, m, len(prompt)+n+8, append(append([]Option(nil), openOpts...), WithTuneStore(s))...)
		defer in.Close()
		if g != nil {
			if err := in.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if _, ok := in.seamKey(in.GPULayers()); !ok {
				t.Fatalf("the seam tuner has no key for the placement (%d blocks on a card)", in.GPULayers())
			}
		}
		set := func(k int) {
			in.Reset()
			sp, err := in.Speculate()
			if err != nil {
				t.Fatal(err)
			}
			key, ok := in.specKey(sp.d)
			if !ok {
				t.Fatalf("no key for the placement (%d blocks on a card)", in.GPULayers())
			}
			if err := tune.Keep(s.Entries(), key, &specAnswer{k: k, settled: true}); err != nil {
				t.Fatal(err)
			}
		}
		run := func(opts ...SpecOption) ([]int32, SpecStats) {
			in.Reset()
			sp, err := in.Speculate(opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer sp.Close()
			y, err := sp.Start(prompt, nil)
			if err != nil {
				t.Fatal(err)
			}
			got := []int32{y}
			first := SpecStats{}
			for len(got) < n {
				ys, err := sp.Next(nil)
				if err != nil {
					t.Fatal(err)
				}
				if first.Rounds == 0 {
					first = sp.Stats()
				}
				got = append(got, ys...)
			}
			if !slices.Equal(got[:n], want) {
				t.Fatalf("speculation drew %v, plain greedy %v", got[:n], want)
			}
			return got, first
		}
		set(0)
		if _, st := run(); !st.Resumed || !st.Retired || st.Drafted != 0 || st.CatchUp != 0 {
			t.Fatalf("a retired answer: resumed %v, retired %v, %d drafted, the block caught up for %v", st.Resumed, st.Retired, st.Drafted, st.CatchUp)
		}
		if _, st := run(WithSpecTuned(false)); st.Resumed || st.Retired {
			t.Fatalf("untuned: resumed %v, retired %v", st.Resumed, st.Retired)
		}
		set(2)
		if _, st := run(); !st.Resumed || st.Retired || st.Drafted != 2 {
			t.Fatalf("a count of 2: resumed %v, retired %v, the first round drafted %d", st.Resumed, st.Retired, st.Drafted)
		}
	}
	t.Run("cpu", func(t *testing.T) { arm(t, nil) })
	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			arm(t, g)
		})
	}
}

// TestSpecRetiresOnlyOnMeasuredPrices: a session's prices as a card measured
// them (Qwen3.5-0.8B-MTP on a V100: decode 2.97 ms over 50 rounds, two rows
// 5.43 ms and five 11.0 ms, each once -- the five-row round an outlier, its
// median 5.8 ms over 40 rounds in the sessions beside it) after six re-tests
// at 67% acceptance. One verification of a count is not a price to retire on
// and keep: the session re-tests the thin count instead.
func TestSpecRetiresOnlyOnMeasuredPrices(t *testing.T) {
	us := time.Microsecond
	sp := &Speculator{}
	sp.vN = []int64{0, 50, 1, 0, 0, 1}
	sp.vRecent = [][]time.Duration{nil, {2965 * us}, {5427 * us}, nil, nil, {11012 * us}}
	sp.offered, sp.accepted = []int64{21, 13, 9, 7}, []int64{14, 10, 7, 6}
	sp.tDraft, sp.nDraft, sp.tCatch, sp.nCatch = 1257*us, 1, 1551*us, 1
	sp.retests, sp.probeAt, sp.idle = retireAfter+3, 0, 1
	k := sp.choose()
	if sp.retired {
		t.Fatal("retired on one verification of each count it compared")
	}
	if k == 0 {
		t.Fatal("the re-test drafted nothing")
	}
	t.Logf("re-tests %d drafts instead of retiring", k)
}
