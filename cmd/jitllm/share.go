package main

import (
	"errors"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// shareCmd serves several models from one device and measures the share of
// output tokens inside their deadlines: token i of a request is due its
// arrival, plus the TTFT, plus i TBTs, and a separate figure holds each token
// to the TBT after the one before it. Requests come from a long tail: model i
// of n is asked with weight 1/(i+1)^zipf, in a Poisson stream, each prompt
// and generation drawn log-uniform from its range.
//
// Each arm is a lease policy over the models' pools (engine.Turns): a quantum
// of N tokens leases N at a time, preempted between tokens when another
// model's deadline nears; 0 leases a whole phase (request-level sharing);
// -1 takes no turns, every model's pool stepping on the device as it pleases.
// Every round replays one trace through every arm, the arms in an A B B A
// order, so a ratio between two arms is paired and interleaved within one
// process; the report is the median of the per-round ratios with its IQR.
func shareCmd(args []string) error {
	fs := flag.NewFlagSet("share", flag.ExitOnError)
	dev := fs.String("devices", "cuda:0", "the one device the models share; =BYTES budgets it")
	armsFlag := fs.String("arms", "0,4", "each arm's lease quantum in tokens: 0 a whole phase, -1 no turns; "+
		"a :cold suffix prepares no move ahead of its turn")
	rounds := fs.Int("rounds", 20, "rounds, each replaying one trace through every arm")
	nreq := fs.Int("requests", 100, "requests a round")
	rate := fs.Float64("rate", 2, "requests a second, a Poisson stream")
	zipf := fs.Float64("zipf", 1.2, "popularity skew over the models, in the order given")
	promptR := fs.String("prompt", "32-512", "prompt tokens, a range drawn log-uniform")
	genR := fs.String("gen", "16-256", "generated tokens, a range drawn log-uniform")
	ttft := fs.Duration("ttft", 10*time.Second, "first-token deadline")
	tbt := fs.Duration("tbt", 100*time.Millisecond, "deadline between tokens")
	lead := fs.Duration("lead", 0, "how long before its deadline a waiter preempts, beside the last move's time")
	width := fs.Int("width", 8, "sequences a model admits at once")
	seed := fs.Uint64("seed", 1, "trace seed; round r uses seed+r")
	warm := fs.Int("warm", 1, "rounds run first and discarded: the engine tunes itself as it runs")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		usage()
	}
	var arms []int
	var cold []bool
	for _, a := range strings.Split(*armsFlag, ",") {
		a, c := strings.CutSuffix(strings.TrimSpace(a), ":cold")
		q, err := strconv.Atoi(a)
		if err != nil {
			return fmt.Errorf("share: -arms %q: %w", *armsFlag, err)
		}
		arms, cold = append(arms, q), append(cold, c)
	}
	pr, err := parseRange(*promptR)
	if err != nil {
		return err
	}
	gr, err := parseRange(*genR)
	if err != nil {
		return err
	}
	// Each model's sessions decode as one ragged step across them
	// (engine.NewBatcher below), so the device is told the width of step to
	// expect, as batchCmd and the server's step loop tell it.
	d, closeDev, name, err := openDevices(*dev, sched.Mem{}, 0, 0, engine.MaxStepRows)
	if err != nil {
		return err
	}
	if d == nil {
		return fmt.Errorf("share needs a device; -devices %q opened none", *dev)
	}
	defer closeDev()
	card := gpu.DeviceName(strings.SplitN(*dev, "=", 2)[0])
	mo, io := loadOpts(nil, 0)
	maxSeq := pr[1] + gr[1] + 1
	var served []*shareModel
	defer func() {
		for _, sm := range served {
			sm.in.Close()
			sm.m.Close()
		}
	}()
	for _, path := range fs.Args() {
		m, err := model.Open(path, mo...)
		if err != nil {
			return err
		}
		in, err := engine.NewInstance(m, maxSeq, append(io, engine.WithPlacement(engine.Placement{Rest: &engine.Place{On: card}}))...)
		if err != nil {
			m.Close()
			return err
		}
		served = append(served, &shareModel{m: m, in: in})
		if err := in.SetDevice(d); err != nil {
			return err
		}
		pool := engine.NewPool()
		if err := pool.Serve(in, *width); err != nil {
			return err
		}
		served[len(served)-1].pool = pool
	}
	fmt.Printf("%d models share %s; arms %v; %d rounds of %d requests at %.2f/s, zipf %.2f, prompt %v, gen %v, "+
		"deadlines TTFT %v TBT %v\n", len(served), name, arms, *rounds, *nreq, *rate, *zipf, pr, gr, *ttft, *tbt)
	res := make([][]shareResult, len(arms))
	for r := -*warm; r < *rounds; r++ {
		trace := shareTrace(*seed+uint64(r+*warm), len(served), *nreq, *rate, *zipf, pr, gr)
		order := make([]int, len(arms))
		for i := range order {
			order[i] = i
		}
		if r%2 != 0 {
			slices.Reverse(order)
		}
		for _, a := range order {
			var tn *engine.Turns
			if arms[a] >= 0 {
				tn = engine.NewTurns([]string{card}, arms[a], engine.WithTurnDeadlines(*ttft, *tbt), engine.WithTurnLead(*lead),
					engine.WithTurnPrefetch(!cold[a]))
			}
			got, err := shareRun(served, card, tn, trace, *width, maxSeq, *ttft, *tbt)
			if err != nil {
				return err
			}
			if r < 0 {
				fmt.Printf("warm-up arm %d (quantum %d): %s\n", a, arms[a], got)
				continue
			}
			res[a] = append(res[a], got)
			fmt.Printf("round %d arm %d (quantum %d): %s\n", r, a, arms[a], got)
		}
	}
	for a := range arms {
		cum := make([]float64, len(res[a]))
		gap := make([]float64, len(res[a]))
		for i, x := range res[a] {
			cum[i], gap[i] = x.cum(), x.gap()
		}
		fmt.Printf("arm %d (quantum %d): attainment median %.4f (gap %.4f)\n", a, arms[a], median(cum), median(gap))
	}
	for a := 1; a < len(arms); a++ {
		for _, kind := range []string{"attainment", "gap attainment"} {
			ratios := make([]float64, 0, len(res[a]))
			for i := range res[a] {
				x, y := res[0][i].cum(), res[a][i].cum()
				if kind != "attainment" {
					x, y = res[0][i].gap(), res[a][i].gap()
				}
				if x > 0 {
					ratios = append(ratios, y/x)
				}
			}
			med, iqr := median(ratios), iqrOf(ratios)
			verdict := "within the IQR gate"
			if med == 0 || iqr/med > 0.10 {
				verdict = "REJECTED: IQR/median > 0.10"
			}
			fmt.Printf("arm %d / arm 0 %s: median per-round ratio %.4f, IQR %.4f over %d rounds, %s\n",
				a, kind, med, iqr, len(ratios), verdict)
		}
	}
	return nil
}

// shareModel is a model the share command serves: its one instance and the
// pool that leases it.
type shareModel struct {
	m    *model.Model
	in   *engine.Instance
	pool *engine.Pool
}

// shareReq is one request of a trace: its model, its arrival after the
// trace's start and its token counts.
type shareReq struct {
	model   int
	at      time.Duration
	prompt  []int32
	gen     int
	arrived time.Time
	times   []time.Time
	seq     *engine.Seq
}

// shareResult is what one arm did with one trace.
type shareResult struct {
	tokens, inCum, inGap int
	ttft                 []time.Duration
	wall                 time.Duration
	turns                engine.TurnStats
}

func (r shareResult) cum() float64 { return float64(r.inCum) / float64(max(r.tokens, 1)) }
func (r shareResult) gap() float64 { return float64(r.inGap) / float64(max(r.tokens, 1)) }

func (r shareResult) String() string {
	slices.Sort(r.ttft)
	p := func(q float64) time.Duration {
		if len(r.ttft) == 0 {
			return 0
		}
		return r.ttft[min(len(r.ttft)-1, int(q*float64(len(r.ttft))))]
	}
	return fmt.Sprintf("%d tokens, attainment %.4f (gap %.4f), TTFT p50 %v p99 %v, wall %v; %d turns, %d preempts, "+
		"%d moves on and %d off (%d prepared ahead; %d blocks, %.1f MB history, %v moving, %v of it off), %d declined",
		r.tokens, r.cum(), r.gap(), p(0.5).Round(time.Millisecond), p(0.99).Round(time.Millisecond),
		r.wall.Round(time.Millisecond), r.turns.Turns, r.turns.Preempts, r.turns.Placed, r.turns.Evicted, r.turns.Prefetched,
		r.turns.Blocks, float64(r.turns.KVBytes)/1e6, r.turns.Moving.Round(time.Millisecond),
		r.turns.Evicting.Round(time.Millisecond), r.turns.Declined)
}

// shareTrace draws n requests over models models.
func shareTrace(seed uint64, models, n int, rate, zipf float64, pr, gr [2]int) []shareReq {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	w := make([]float64, models)
	tot := 0.0
	for i := range w {
		w[i] = 1 / math.Pow(float64(i+1), zipf)
		tot += w[i]
	}
	logU := func(r [2]int) int {
		lo, hi := math.Log(float64(r[0])), math.Log(float64(r[1]))
		return int(math.Round(math.Exp(lo + rng.Float64()*(hi-lo))))
	}
	out := make([]shareReq, n)
	at := time.Duration(0)
	for i := range out {
		at += time.Duration(rng.ExpFloat64() / rate * float64(time.Second))
		u := rng.Float64() * tot
		mi := 0
		for mi < models-1 && u > w[mi] {
			u -= w[mi]
			mi++
		}
		p := make([]int32, logU(pr))
		for j := range p {
			p[j] = int32(100 + rng.IntN(20000))
		}
		out[i] = shareReq{model: mi, at: at, prompt: p, gen: logU(gr)}
	}
	return out
}

// shareRun replays trace through the models' pools, taking turns on tn
// (none when nil), every model's instance first moved off the device so
// each arm starts alike.
func shareRun(served []*shareModel, card string, tn *engine.Turns, trace []shareReq, width, maxSeq int,
	ttft, tbt time.Duration) (shareResult, error) {
	var res shareResult
	bs := make([]*engine.Batcher, len(served))
	for i, sm := range served {
		// The last arm's turns let go first: a move they prepared is given back.
		sm.pool.TakeTurns(nil)
		var err error
		sm.in.Place(func(in *engine.Instance) {
			_, err = in.MoveBlocks(0, sm.m.Cfg.NLayer, device.CPU)
		})
		if err != nil {
			return res, err
		}
		sm.pool.TakeTurns(tn)
		bs[i] = engine.NewBatcher(sm.m, sm.pool, width, maxSeq)
		defer bs[i].Close()
	}
	if tn == nil {
		// No turns: every instance back on the device as it was placed.
		for _, sm := range served {
			sm.in.Place(func(in *engine.Instance) { in.MoveBlocks(0, sm.m.Cfg.NLayer, card) })
		}
	}
	reqs := slices.Clone(trace)
	live := make([]*shareReq, 0, len(reqs))
	start := time.Now()
	next, done := 0, 0
	for done < len(reqs) {
		now := time.Since(start)
		for next < len(reqs) && reqs[next].at <= now {
			r := &reqs[next]
			r.arrived = start.Add(r.at)
			r.seq = &engine.Seq{Prompt: r.prompt, MaxTokens: r.gen}
			bs[r.model].Submit(r.seq)
			live = append(live, r)
			next++
		}
		busy := false
		for i, b := range bs {
			if b.Live()+b.Pending() == 0 {
				continue
			}
			busy = true
			if _, err := b.Step(); err != nil {
				return res, fmt.Errorf("share: model %d: %w", i, err)
			}
			t := time.Now()
			for _, r := range live {
				if r.model == i {
					for len(r.times) < len(r.seq.Out) {
						r.times = append(r.times, t)
					}
				}
			}
		}
		kept := live[:0]
		for _, r := range live {
			if !r.seq.Done {
				kept = append(kept, r)
				continue
			}
			if r.seq.Err != nil {
				return res, fmt.Errorf("share: a request of model %d: %w", r.model, r.seq.Err)
			}
			done++
		}
		live = kept
		if !busy && next < len(reqs) {
			time.Sleep(reqs[next].at - time.Since(start))
		}
	}
	res.wall = time.Since(start)
	for i := range reqs {
		r := &reqs[i]
		if len(r.times) == 0 {
			return res, errors.New("share: a request finished with no token")
		}
		res.ttft = append(res.ttft, r.times[0].Sub(r.arrived))
		for j, t := range r.times {
			res.tokens++
			if !t.After(r.arrived.Add(ttft + time.Duration(j)*tbt)) {
				res.inCum++
			}
			lim := r.arrived.Add(ttft)
			if j > 0 {
				lim = r.times[j-1].Add(tbt)
			}
			if !t.After(lim) {
				res.inGap++
			}
		}
	}
	if tn != nil {
		res.turns = tn.Stats()
	}
	return res, nil
}

// parseRange reads "lo-hi" (or one number) into a range.
func parseRange(s string) ([2]int, error) {
	lo, hi, ok := strings.Cut(s, "-")
	if !ok {
		hi = lo
	}
	a, err := strconv.Atoi(lo)
	if err != nil {
		return [2]int{}, fmt.Errorf("share: range %q: %w", s, err)
	}
	b, err := strconv.Atoi(hi)
	if err != nil {
		return [2]int{}, fmt.Errorf("share: range %q: %w", s, err)
	}
	if a < 1 || b < a {
		return [2]int{}, fmt.Errorf("share: range %q is not 1 <= lo <= hi", s)
	}
	return [2]int{a, b}, nil
}

// median is xs' median, 0 for none.
func median(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

// iqrOf is xs' interquartile range.
func iqrOf(xs []float64) float64 {
	if len(xs) < 2 {
		return 0
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	q := func(f float64) float64 { return s[int(f*float64(len(s)-1)+0.5)] }
	return q(0.75) - q(0.25)
}
