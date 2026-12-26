// Command routesim replays a mixture model's routing, traced by jitllm run
// with JITLLM_ROUTE_TRACE=<file> on the CPU device, against expert page
// spaces of a given size: each policy's byte-weighted hit rate, the blocks a
// decode step misses in, the bytes it misses, prompts apart from decode,
// and what a prefetch predictor adds. Pages weigh their bytes in the
// container.
//
//	routesim pages model.jlm
//	routesim sim -m model.jlm -sizes 60,64,...,84 -warm a.rtr,b.rtr name=x.rtr,y.rtr ...
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: routesim pages|sim ...")
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "pages":
		err = pagesCmd(os.Args[2:])
	case "sim":
		err = simCmd(os.Args[2:])
	case "rank":
		err = rankCmd(os.Args[2:])
	case "calls":
		err = callsCmd(os.Args[2:])
	case "counts":
		err = countsCmd(os.Args[2:])
	case "learn":
		err = learnCmd(os.Args[2:])
	default:
		err = fmt.Errorf("unknown command %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "routesim:", err)
		os.Exit(1)
	}
}

// model is what the replay reads of the container.
type model struct {
	nBlocks, nExpert, k int
	pageBytes           []int64
	expertBytes, total  int64
	routerType          jlm.Type
}

func openModel(path string) (*model, *jlm.File, error) {
	f, err := jlm.Open(path)
	if err != nil {
		return nil, nil, err
	}
	c := f.Config()
	m := &model{nBlocks: int(c.NLayer), nExpert: int(c.NExpert), k: int(c.NExpertUsed)}
	for li := range m.nBlocks {
		b := int64(f.ExpertPageBytes(li))
		m.pageBytes = append(m.pageBytes, b)
		m.expertBytes += b * int64(m.nExpert)
	}
	for li := range f.NPages() {
		m.total += int64(f.PageBytes(li))
	}
	if e, ok := f.Find(jlm.RoleRouter, 0, -1); ok {
		m.routerType = e.Type
	}
	return m, f, nil
}

func pagesCmd(args []string) error {
	if len(args) != 1 {
		return fmt.Errorf("pages <model.jlm>")
	}
	m, f, err := openModel(args[0])
	if err != nil {
		return err
	}
	defer f.Close()
	fmt.Printf("blocks %d experts %d used %d router %v\n", m.nBlocks, m.nExpert, m.k, m.routerType)
	sizes := map[int64]int{}
	var largest int64
	for li, b := range m.pageBytes {
		sizes[b]++
		largest = max(largest, b)
		fmt.Printf("block %2d page %d B\n", li, b)
	}
	fmt.Printf("expert pages %.2f GiB of %.2f GiB of pages; largest page %d B; distinct sizes %v\n",
		gib(m.expertBytes), gib(m.total), largest, sizes)
	var blockBytes int64
	for li := range m.nBlocks {
		blockBytes += int64(f.PageBytes(f.PageOf(li)))
	}
	fmt.Printf("block pages (non-expert) %.2f GiB; other pages %.2f GiB\n", gib(blockBytes), gib(m.total-m.expertBytes-blockBytes))
	fmt.Printf("header: %d expert pages of %d B from %d\n", f.H.NExpPages, f.H.ExpPageSize, f.H.ExpDataOff)
	var dense int64
	for _, e := range f.Entries() {
		qs, d, sc := f.SpanLen(&e)
		if e.Block == 0 || e.Block == jlm.DenseBlock {
			fmt.Printf("entry block %d %v %v dims %v bytes %d expert page %d\n", e.Block, e.Role, e.Type, e.Dims[:e.NDim], qs+d+sc, f.ExpertPage(&e, 0))
		}
		if e.Block == jlm.DenseBlock {
			dense += int64(qs + d + sc)
		}
	}
	fmt.Printf("dense entries %.2f GiB\n", gib(dense))
	return nil
}

func gib(b int64) float64 { return float64(b) / (1 << 30) }

// readRouters reads every block's router weight as floats.
func readRouters(f *jlm.File, m *model) (*routers, error) {
	rt := &routers{}
	for li := range m.nBlocks {
		e, ok := f.Find(jlm.RoleRouter, int32(li), -1)
		if !ok {
			rt.w = append(rt.w, nil)
			continue
		}
		b, err := f.ReadPayload(e)
		if err != nil {
			return nil, err
		}
		n := e.Rows() * e.K()
		w := make([]float32, n)
		switch e.Type {
		case jlm.TypeF32:
			for i := range w {
				w[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
			}
		case jlm.TypeF16:
			for i := range w {
				w[i] = float32(quant.DecodeHalf(binary.LittleEndian.Uint16(b[2*i:])))
			}
		case jlm.TypeBF16:
			for i := range w {
				w[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
			}
		default:
			return nil, fmt.Errorf("block %d's router is %v, not a verbatim type", li, e.Type)
		}
		rt.w, rt.k = append(rt.w, w), e.K()
	}
	return rt, nil
}

// event is one call of block li over the pages it reads: a prompt chunk's
// rows' union, or a decode step's rows' (one a session decoding).
type event struct {
	li     int
	pages  []int32
	decode bool
	step   int // the decode step it belongs to, -1 for a prompt's
	rows   []rowRef
}

// rowRef is session s's decode row at step t.
type rowRef struct{ s, t int }

type workload struct {
	name     string
	sessions []*session
	events   []event
	steps    int
	measure  int // events before it are the warm-up
	seed     []event
	series   bool
}

func pagesOf(li, nExpert int, picks ...[]uint32) []int32 {
	var ps []int32
	for _, pk := range picks {
		for _, e := range pk {
			p := int32(li*nExpert) + int32(e)
			if !slices.Contains(ps, p) {
				ps = append(ps, p)
			}
		}
	}
	return ps
}

// promptEvents is s's prompt run in chunks of chunk rows, each chunk every
// block in turn.
func promptEvents(s *session, m *model, chunk int) []event {
	var evs []event
	n := s.nPrompt()
	for lo := 0; lo < n; lo += chunk {
		hi := min(n, lo+chunk)
		for li := range m.nBlocks {
			var picks [][]uint32
			rows := s.prompt[li]
			for _, r := range rows[min(lo, len(rows)):min(hi, len(rows))] {
				picks = append(picks, r.picks)
			}
			evs = append(evs, event{li: li, pages: pagesOf(li, m.nExpert, picks...), step: -1})
		}
	}
	return evs
}

// sequential runs sessions one after another, as a server serving one
// request at a time; steps counts from step0.
func sequential(ss []*session, m *model, chunk int, step0 int) ([]event, int) {
	var evs []event
	step := step0
	for si, s := range ss {
		evs = append(evs, promptEvents(s, m, chunk)...)
		for t := range s.steps {
			for li := range m.nBlocks {
				evs = append(evs, event{li: li, pages: pagesOf(li, m.nExpert, s.steps[t][li].picks), decode: true, step: step,
					rows: []rowRef{{si, t}}})
			}
			step++
		}
	}
	return evs, step
}

// concurrent runs sessions as a server with users arriving every stagger
// steps: a prompt runs when its session arrives, then every decoding
// session's next token is one step, each block's rows one call.
func concurrent(ss []*session, m *model, chunk, stagger int, step0 int) ([]event, int) {
	var evs []event
	step := step0
	next := make([]int, len(ss))
	arrived := 0
	for g := 0; ; g++ {
		for arrived < len(ss) && arrived*stagger <= g {
			evs = append(evs, promptEvents(ss[arrived], m, chunk)...)
			arrived++
		}
		var live []int
		for i := range arrived {
			if next[i] < len(ss[i].steps) {
				live = append(live, i)
			}
		}
		if len(live) == 0 {
			if arrived == len(ss) {
				break
			}
			continue
		}
		for li := range m.nBlocks {
			var picks [][]uint32
			var rows []rowRef
			for _, i := range live {
				picks = append(picks, ss[i].steps[next[i]][li].picks)
				rows = append(rows, rowRef{i, next[i]})
			}
			evs = append(evs, event{li: li, pages: pagesOf(li, m.nExpert, picks...), decode: true, step: step, rows: rows})
		}
		for _, i := range live {
			next[i]++
		}
		step++
	}
	return evs, step
}

// predictor names the pages it expects event ev to read, from what is known
// before ev runs.
type predictor struct {
	name string
	fn   func(w *workload, m *model, ev *event) []int32
}

// prevRow is session s's row at block li the token before step t: its
// prompt's last row for its first step.
func prevRow(s *session, li, t int) *row {
	if t > 0 {
		return &s.steps[t-1][li]
	}
	if n := len(s.prompt[li]); n > 0 {
		return &s.prompt[li][n-1]
	}
	return nil
}

func predictors(m *model) []predictor {
	prev := func(extra int) func(w *workload, m *model, ev *event) []int32 {
		return func(w *workload, m *model, ev *event) []int32 {
			var picks [][]uint32
			for _, rr := range ev.rows {
				r := prevRow(w.sessions[rr.s], ev.li, rr.t)
				switch {
				case r == nil:
				case extra == 0:
					picks = append(picks, r.picks)
				case len(r.top32) >= m.k+extra:
					picks = append(picks, r.top32[:m.k+extra])
				default:
					picks = append(picks, r.picks)
				}
			}
			return pagesOf(ev.li, m.nExpert, picks...)
		}
	}
	nextRouter := func(n int) func(w *workload, m *model, ev *event) []int32 {
		return func(w *workload, m *model, ev *event) []int32 {
			if ev.li == 0 {
				return nil
			}
			var picks [][]uint32
			for _, rr := range ev.rows {
				r := &w.sessions[rr.s].steps[rr.t][ev.li-1]
				if len(r.next32) >= n {
					picks = append(picks, r.next32[:n])
				}
			}
			return pagesOf(ev.li, m.nExpert, picks...)
		}
	}
	both := func(a, b func(w *workload, m *model, ev *event) []int32) func(w *workload, m *model, ev *event) []int32 {
		return func(w *workload, m *model, ev *event) []int32 {
			ps := a(w, m, ev)
			for _, p := range b(w, m, ev) {
				if !slices.Contains(ps, p) {
					ps = append(ps, p)
				}
			}
			return ps
		}
	}
	return []predictor{
		{"none", func(w *workload, m *model, ev *event) []int32 { return nil }},
		{"prev top-k", prev(0)},
		{fmt.Sprintf("prev top-%d", m.k+6), prev(6)},
		{"prev top-32", prev(32 - m.k)},
		{"router L on L-1 top-k", nextRouter(m.k)},
		{fmt.Sprintf("router L on L-1 top-%d", m.k+6), nextRouter(m.k + 6)},
		{"prev top-k + router L on L-1 top-k", both(prev(0), nextRouter(m.k))},
	}
}

// result is one replay's counts over the measured events.
type result struct {
	demand, hit           [2]float64 // bytes; [0] prompt, [1] decode
	missLayers, missBytes []float64  // per decode step
	pfBytes, pfUseful     float64
	prompts               int
}

func pct(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	s := slices.Clone(xs)
	sort.Float64s(s)
	return s[min(len(s)-1, int(q*float64(len(s))))]
}

func mean(xs []float64) float64 {
	var t float64
	for _, x := range xs {
		t += x
	}
	return t / float64(max(len(xs), 1))
}

// replay runs w's events through c, prefetching pr's pages before each
// decode call where pr is given.
func replay(w *workload, m *model, c cache, size func(int32) int64, nextUse [][]int64, pr *predictor, fillPrompt bool) *result {
	r := &result{}
	var call int64
	var stepMissL, stepMissB float64
	curStep := -1
	flush := func() {
		if curStep >= 0 {
			r.missLayers = append(r.missLayers, stepMissL)
			r.missBytes = append(r.missBytes, stepMissB)
		}
		stepMissL, stepMissB = 0, 0
	}
	// pf marks a page a prefetch loaded that no demand has read since.
	var pf []bool
	if pr != nil {
		pf = make([]bool, m.nBlocks*m.nExpert)
	}
	for i := range w.events {
		ev := &w.events[i]
		measured := i >= w.measure
		call++
		if ph, ok := c.(setPhaser2); ok {
			ph.setPhase(ev.decode)
		}
		c.begin(ev.li, call)
		clock := float64(ev.step)
		if ev.step < 0 {
			clock = float64(i) / float64(m.nBlocks)
		}
		if measured && ev.decode && ev.step != curStep {
			flush()
			curStep = ev.step
		}
		if pr != nil && ev.decode {
			for _, p := range pr.fn(w, m, ev) {
				if c.has(p) {
					c.use(p, math.MaxInt64, clock)
					continue
				}
				c.load(p, math.MaxInt64, clock)
				pf[p] = true
				if measured {
					r.pfBytes += float64(size(p))
				}
			}
		}
		ph := 0
		if ev.decode {
			ph = 1
		}
		missed := false
		for j, p := range ev.pages {
			b := float64(size(p))
			nu := int64(math.MaxInt64)
			if nextUse != nil {
				nu = nextUse[i][j]
			}
			if c.has(p) {
				c.use(p, nu, clock)
				if pf != nil && !measured {
					pf[p] = false
				}
				if measured {
					r.hit[ph] += b
					if pf != nil && pf[p] {
						r.pfUseful += b
						pf[p] = false
					}
				}
			} else {
				if ev.decode || fillPrompt {
					c.load(p, nu, clock)
				}
				if pf != nil {
					pf[p] = false
				}
				if measured && ev.decode {
					missed = true
					stepMissB += b
				}
			}
			if measured {
				r.demand[ph] += b
			}
		}
		if missed {
			stepMissL++
		}
	}
	if curStep >= 0 {
		flush()
	}
	return r
}

type setPhaser2 interface{ setPhase(bool) }

// nextUses is each event's pages' next demand use, as an event index.
func nextUses(evs []event, nPages int) [][]int64 {
	nu := make([][]int64, len(evs))
	last := make([]int64, nPages)
	for i := range last {
		last[i] = math.MaxInt64
	}
	for i := len(evs) - 1; i >= 0; i-- {
		nu[i] = make([]int64, len(evs[i].pages))
		for j, p := range evs[i].pages {
			nu[i][j] = last[p]
		}
		for _, p := range evs[i].pages {
			last[p] = int64(i)
		}
	}
	return nu
}

// hottest is the pages most read in evs, best first, as many as fit in
// capBytes.
func hottest(evs []event, nPages int, capBytes int64, size func(int32) int64) []bool {
	count := make([]float64, nPages)
	for _, ev := range evs {
		for _, p := range ev.pages {
			count[p]++
		}
	}
	idx := make([]int32, nPages)
	for i := range idx {
		idx[i] = int32(i)
	}
	slices.SortStableFunc(idx, func(a, b int32) int {
		switch {
		case count[a] > count[b]:
			return -1
		case count[a] < count[b]:
			return 1
		}
		return 0
	})
	in := make([]bool, nPages)
	var used int64
	for _, p := range idx {
		if used+size(p) <= capBytes {
			in[p], used = true, used+size(p)
		}
	}
	return in
}

func loadSessions(specs []string, m *model, rt *routers) ([]*session, error) {
	var ss []*session
	for _, p := range specs {
		if p == "" {
			continue
		}
		name := strings.TrimSuffix(p[strings.LastIndex(p, "/")+1:], ".rtr")
		s, err := readSession(name, p, m.nBlocks, rt)
		if err != nil {
			return nil, err
		}
		fmt.Fprintf(os.Stderr, "%s: %d prompt rows, %d decode steps, product top-k agrees with picks %d/%d\n",
			name, s.nPrompt(), len(s.steps), s.agree, s.rows)
		ss = append(ss, s)
	}
	return ss, nil
}

func simCmd(args []string) error {
	fs := flag.NewFlagSet("sim", flag.ExitOnError)
	mpath := fs.String("m", "", "the model's container")
	sizesF := fs.String("sizes", "60,64,68,72,76,80,84,88,92", "expert space sizes, GiB")
	warmF := fs.String("warm", "", "comma-separated traces run before each workload, unmeasured")
	seedF := fs.String("seed", "", "comma-separated traces whose hottest pages start the seeded policies' space")
	chunk := fs.Int("chunk", 512, "a prompt chunk's rows")
	stagger := fs.Int("stagger", 48, "steps between a concurrent workload's arrivals")
	stride := fs.Int64("stride", 0, "a slot's bytes for the slot spaces (0: the largest page, rounded to 256)")
	series := fs.Bool("series", false, "print each policy's missed MB a decode step by step window")
	pf := fs.Bool("prefetch", true, "replay the prefetch predictors")
	budget := stepBudget{3.3, 1, 50, 0.1}
	fs.Float64Var(&budget.computeMs, "compute", budget.computeMs, "an all-hit decode step's ms")
	fs.Float64Var(&budget.syncMs, "sync", budget.syncMs, "a step's blocking read, ms")
	fs.Float64Var(&budget.linkGBs, "link", budget.linkGBs, "the host-to-card link, GB/s")
	fs.Float64Var(&budget.perBlockMs, "perblock", budget.perBlockMs, "a missing block's cost past its bytes, ms")
	fs.Parse(args)
	m, f, err := openModel(*mpath)
	if err != nil {
		return err
	}
	rt, err := readRouters(f, m)
	f.Close()
	if err != nil {
		return err
	}
	var sizes []float64
	for _, s := range strings.Split(*sizesF, ",") {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return err
		}
		sizes = append(sizes, v)
	}
	nPages := m.nBlocks * m.nExpert
	slot := *stride
	for _, b := range m.pageBytes {
		slot = max(slot, (b+255)&^255)
	}
	bytesOf := func(p int32) int64 { return m.pageBytes[int(p)/m.nExpert] }
	slotOf := func(p int32) int64 { return slot }
	fmt.Printf("# routesim\n\nmodel: %d blocks, %d experts, top-%d; expert pages %.2f GiB; slot stride %d B (largest page)\n\n",
		m.nBlocks, m.nExpert, m.k, gib(m.expertBytes), slot)
	fmt.Printf("budget: step = %.2f ms compute + %.2f ms read + missed bytes at %.0f GB/s + %.2f ms a missing block\n\n",
		budget.computeMs, budget.syncMs, budget.linkGBs, budget.perBlockMs)
	seedSS, err := loadSessions(strings.Split(*seedF, ","), m, rt)
	if err != nil {
		return err
	}
	var seedEvs []event
	if len(seedSS) > 0 {
		seedEvs, _ = sequential(seedSS, m, *chunk, 0)
	}
	defWarm, err := loadSessions(strings.Split(*warmF, ","), m, rt)
	if err != nil {
		return err
	}
	scaleChecked := false
	for _, spec := range fs.Args() {
		name, files, ok := strings.Cut(spec, "=")
		if !ok {
			return fmt.Errorf("workload %q is not name=a.rtr,b.rtr", spec)
		}
		kind, name, _ := strings.Cut(name, ":")
		warm := defWarm
		if n, wf, ok := strings.Cut(name, "@"); ok {
			name = n
			if warm, err = loadSessions(strings.Split(wf, "+"), m, rt); err != nil {
				return err
			}
		}
		ss, err := loadSessions(strings.Split(files, ","), m, rt)
		if err != nil {
			return err
		}
		if !scaleChecked {
			scaleChecked = true
			checkScale(files, m, rt)
		}
		w := &workload{name: name, seed: seedEvs, series: *series}
		w.sessions = append(slices.Clone(warm), ss...)
		var evs []event
		step := 0
		if len(warm) > 0 {
			evs, step = sequential(warm, m, *chunk, 0)
		}
		w.measure = len(evs)
		var more []event
		switch kind {
		case "seq":
			more, step = sequentialFrom(ss, len(warm), m, *chunk, step)
		case "conc":
			more, step = concurrentFrom(ss, len(warm), m, *chunk, *stagger, step)
		default:
			return fmt.Errorf("workload kind %q: seq or conc", kind)
		}
		w.events, w.steps = append(evs, more...), step
		report(w, m, budget, sizes, nPages, bytesOf, slotOf, *pf)
	}
	return nil
}

// sequentialFrom and concurrentFrom are sequential and concurrent over
// sessions numbered from off in the workload.
func sequentialFrom(ss []*session, off int, m *model, chunk, step0 int) ([]event, int) {
	evs, step := sequential(ss, m, chunk, step0)
	shift(evs, off)
	return evs, step
}

func concurrentFrom(ss []*session, off int, m *model, chunk, stagger, step0 int) ([]event, int) {
	evs, step := concurrent(ss, m, chunk, stagger, step0)
	shift(evs, off)
	return evs, step
}

func shift(evs []event, off int) {
	for i := range evs {
		for j := range evs[i].rows {
			evs[i].rows[j].s += off
		}
	}
}

// checkScale fits the product's scale over the first trace's decode
// records: the trace's input rows must be what the router multiplies.
func checkScale(files string, m *model, rt *routers) {
	path, _, _ := strings.Cut(files, ",")
	fh, err := os.Open(path)
	if err != nil {
		return
	}
	defer fh.Close()
	var rec record
	n := 0
	var cs []float64
	worst := 0.0
	for n < 200 {
		if err := readRecord(fh, &rec); err != nil {
			break
		}
		if !rec.step || rec.w == 0 || rec.e == 0 {
			continue
		}
		c, res := fitScale(rt, rec.li, rec.in[:rec.w], rec.out[:rec.e])
		cs = append(cs, c)
		worst = max(worst, res)
		n++
	}
	fmt.Printf("router check over %d decode rows: product = c * W * in, c in [%.6f, %.6f], worst residual %.2e of the product's largest\n\n",
		n, pct(cs, 0), pct(cs, 0.999), worst)
}

func report(w *workload, m *model, budget stepBudget, sizes []float64, nPages int, bytesOf, slotOf func(int32) int64, pf bool) {
	measured := w.events[w.measure:]
	nDecode := 0
	for _, ev := range measured {
		if ev.decode && ev.li == 0 {
			nDecode++
		}
	}
	var warmNames, names []string
	for i, s := range w.sessions {
		if i < len(w.sessions)-countMeasured(w) {
			warmNames = append(warmNames, s.name)
		} else {
			names = append(names, s.name)
		}
	}
	fmt.Printf("## %s\n\nmeasured %v after a warm-up of %v (%d events, unmeasured); %d decode steps\n\n", w.name, names, warmNames, w.measure, nDecode)
	nu := nextUses(w.events, nPages)
	fmt.Println("| space | policy | GiB | decode hit | prompt hit | missing blocks/step p50 / p90 / p99 / mean | missed MB/step mean / p90 | est. ms/step mean / p90 | prompt missed GB/prompt |")
	fmt.Println("|---|---|---|---|---|---|---|---|---|")
	nPrompts := 0
	for _, s := range w.sessions[len(w.sessions)-countMeasured(w):] {
		if s.nPrompt() > 0 {
			nPrompts++
		}
	}
	for _, mode := range []reportRow{{"slots", slotOf}, {"bytes", bytesOf}} {
		for _, gb := range sizes {
			capB := int64(gb * (1 << 30))
			train := w.events[:w.measure]
			if len(train) == 0 {
				train = measured
			}
			caches := []cache{
				newLRU(nPages, capB, mode.size),
				newEngine(nPages, m.nExpert, m.nBlocks, capB, mode.size),
				seeded(newEngine(nPages, m.nExpert, m.nBlocks, capB, mode.size), "engine, seeded", w.seed, nPages, capB, mode.size),
				seeded(newLRU(nPages, capB, mode.size), "lru, seeded", w.seed, nPages, capB, mode.size),
				reseeded(newEngine(nPages, m.nExpert, m.nBlocks, capB, mode.size), "engine, reseeded at decode", w.seed, nPages, capB, mode.size),
				reseeded(newLRU(nPages, capB, mode.size), "lru, reseeded at decode", w.seed, nPages, capB, mode.size),
				newScored(nPages, capB, mode.size, "lfu", math.Inf(1), false),
				newScored(nPages, capB, mode.size, "lfu-decay64", 64, false),
				newScored(nPages, capB, mode.size, "lfu-decay256", 256, false),
				newScan(nPages, capB, mode.size, "slru", scanSLRU),
				newScan(nPages, capB, mode.size, "slru-decode", scanSLRUDecode),
				&static{in: hottest(measured, nPages, capB, mode.size), label: "static (in-sample)"},
				&static{in: hottest(train, nPages, capB, mode.size), label: "static (warm-up set)"},
				newScored(nPages, capB, mode.size, "belady", 0, true),
			}
			for _, c := range caches {
				var uses [][]int64
				if c.name() == "belady" {
					uses = nu
				}
				r := replay(w, m, c, mode.size, uses, nil, true)
				printRow(budget, mode.name, c.name(), gb, r, nPrompts)
				if w.series {
					printSeries(mode.name, c, gb, r)
				}
			}
			for _, c := range []cache{newLRU(nPages, capB, mode.size), newEngine(nPages, m.nExpert, m.nBlocks, capB, mode.size),
				newScored(nPages, capB, mode.size, "lfu-decay64", 64, false)} {
				r := replay(w, m, c, mode.size, nil, nil, false)
				printRow(budget, mode.name, c.name()+", prompts stream", gb, r, nPrompts)
			}
		}
	}
	if !pf {
		return
	}
	fmt.Printf("\n### %s: prefetch before each decode call (the predicted pages loaded and kept as just used; prompts fill the space)\n\n", w.name)
	fmt.Println("| space | policy | GiB | predictor | decode hit | missing blocks/step p50 / p90 / p99 / mean | missed MB/step mean | prefetched MB/step (useful) |")
	fmt.Println("|---|---|---|---|---|---|---|---|")
	for _, gb := range sizes {
		capB := int64(gb * (1 << 30))
		for _, pr := range predictors(m) {
			for _, c := range []cache{newLRU(nPages, capB, slotOf), newEngine(nPages, m.nExpert, m.nBlocks, capB, slotOf)} {
				r := replay(w, m, c, slotOf, nil, &pr, true)
				steps := float64(max(len(r.missLayers), 1))
				fmt.Printf("| slots | %s | %.0f | %s | %.2f%% | %.0f / %.0f / %.0f / %.2f | %.1f | %.1f (%.1f) |\n",
					c.name(), gb, pr.name, 100*r.hit[1]/r.demand[1],
					pct(r.missLayers, 0.5), pct(r.missLayers, 0.9), pct(r.missLayers, 0.99), mean(r.missLayers),
					mean(r.missBytes)/1e6, r.pfBytes/steps/1e6, r.pfUseful/steps/1e6)
			}
		}
	}
	fmt.Println()
}

type reportRow struct {
	name string
	size func(int32) int64
}

// stepBudget is the budget's terms (the race card's analysis): an all-hit
// step's compute, the one blocking read a step keeps, the link's rate and
// what each block that misses costs past its bytes. Set by sim's flags.
type stepBudget struct{ computeMs, syncMs, linkGBs, perBlockMs float64 }

// stepMs is a decode step's time under the budget: missed bytes over the
// link and each missing block's driver calls on top of the all-hit step.
func (budget stepBudget) stepMs(missBytes, missBlocks float64) float64 {
	return budget.computeMs + budget.syncMs + missBytes/(budget.linkGBs*1e9)*1e3 + missBlocks*budget.perBlockMs
}

func countMeasured(w *workload) int {
	seen := map[int]bool{}
	for _, ev := range w.events[w.measure:] {
		for _, rr := range ev.rows {
			seen[rr.s] = true
		}
	}
	return len(seen)
}

func printRow(budget stepBudget, space, policy string, gb float64, r *result, nPrompts int) {
	ph := func(i int) string {
		if r.demand[i] == 0 {
			return "-"
		}
		return fmt.Sprintf("%.2f%%", 100*r.hit[i]/r.demand[i])
	}
	est := make([]float64, len(r.missBytes))
	for i := range est {
		est[i] = budget.stepMs(r.missBytes[i], r.missLayers[i])
	}
	fmt.Printf("| %s | %s | %.0f | %s | %s | %.0f / %.0f / %.0f / %.2f | %.1f / %.1f | %.2f / %.2f | %.2f |\n", space, policy, gb, ph(1), ph(0),
		pct(r.missLayers, 0.5), pct(r.missLayers, 0.9), pct(r.missLayers, 0.99), mean(r.missLayers),
		mean(r.missBytes)/1e6, pct(r.missBytes, 0.9)/1e6, mean(est), pct(est, 0.9), (r.demand[0]-r.hit[0])/float64(max(nPrompts, 1))/1e9)
}
