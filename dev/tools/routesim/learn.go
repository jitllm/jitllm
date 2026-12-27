package main

import (
	"cmp"
	"flag"
	"fmt"
	"math"
	"slices"
	"strings"
)

// tokenPicks is session s's rows in stream order, one entry a token: the
// prompt's positions, then the decode steps; each entry's picks by block.
func tokenPicks(s *session, nBlocks int) [][][]uint32 {
	var toks [][][]uint32
	for i := range s.nPrompt() {
		t := make([][]uint32, nBlocks)
		for li := range nBlocks {
			if i < len(s.prompt[li]) {
				t[li] = s.prompt[li][i].picks
			}
		}
		toks = append(toks, t)
	}
	for _, st := range s.steps {
		t := make([][]uint32, nBlocks)
		for li := range nBlocks {
			t[li] = st[li].picks
		}
		toks = append(toks, t)
	}
	return toks
}

// learner is a residency policy replayed token by token: resident reports
// whether it holds an expert before a token, observe feeds it the token's
// picks.
type learner interface {
	name() string
	resident(li int, e uint32) bool
	observe(toks [][][]uint32, t int)
}

// lruLearner is a per-block least-recently-used set of cap experts, empty at
// the start.
type lruLearner struct {
	cap  int
	tick int
	used [][]int
	in   [][]bool
	n    []int
}

func newLRULearner(nBlocks, nExpert, cap int) *lruLearner {
	l := &lruLearner{cap: cap, used: make([][]int, nBlocks), in: make([][]bool, nBlocks), n: make([]int, nBlocks)}
	for li := range l.used {
		l.used[li], l.in[li] = make([]int, nExpert), make([]bool, nExpert)
	}
	return l
}

func (l *lruLearner) name() string                   { return "lru, empty start" }
func (l *lruLearner) resident(li int, e uint32) bool { return l.in[li][e] }
func (l *lruLearner) observe(toks [][][]uint32, t int) {
	l.tick++
	for li, picks := range toks[t] {
		for _, e := range picks {
			if !l.in[li][e] {
				if l.n[li] >= l.cap {
					v, vu := -1, 1<<62
					for x, u := range l.used[li] {
						if l.in[li][x] && u < vu && !slices.Contains(picks, uint32(x)) {
							v, vu = x, u
						}
					}
					l.in[li][v] = false
					l.n[li]--
				}
				l.in[li][e] = true
				l.n[li]++
			}
			l.used[li][e] = l.tick
		}
	}
}

// countLearner holds each block's top cap experts by a prior's pseudo-counts
// plus the picks seen, the set recomputed every period tokens.
type countLearner struct {
	label  string
	cap    int
	period int
	count  scores
	set    [][]bool
}

func newCountLearner(label string, prior scores, priorTokens float64, cap, period, nBlocks, nExpert int) *countLearner {
	l := &countLearner{label: label, cap: cap, period: period, count: make(scores, nBlocks)}
	for li := range l.count {
		l.count[li] = make([]float64, nExpert)
		if prior != nil {
			var sum float64
			for _, v := range prior[li] {
				sum += v
			}
			for e, v := range prior[li] {
				if sum > 0 {
					l.count[li][e] = v / sum * priorTokens * 8
				}
			}
		}
	}
	l.refresh()
	return l
}

func (l *countLearner) name() string                   { return l.label }
func (l *countLearner) resident(li int, e uint32) bool { return l.set[li][e] }
func (l *countLearner) refresh() {
	l.set = residentSet(l.count, float64(l.cap)/float64(len(l.count[0])))
}
func (l *countLearner) observe(toks [][][]uint32, t int) {
	for li, picks := range toks[t] {
		for _, e := range picks {
			l.count[li][e]++
		}
	}
	if (t+1)%l.period == 0 {
		l.refresh()
	}
}

func learnCmd(args []string) error {
	fs := flag.NewFlagSet("learn", flag.ExitOnError)
	mpath := fs.String("m", "", "the model's container")
	frac := fs.Float64("frac", 0.64, "the share of each block's experts held")
	period := fs.Int("period", 4, "tokens between a counted set's recomputations")
	priorTok := fs.Float64("prior", 32, "tokens the prior's counts are worth against the picks seen")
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
	type load struct {
		name string
		s    *session
	}
	var ws []load
	for _, spec := range fs.Args() {
		name, file, ok := strings.Cut(spec, "=")
		if !ok {
			return fmt.Errorf("workload %q is not name=a.rtr", spec)
		}
		ss, err := loadSessions([]string{file}, m, nil)
		if err != nil {
			return err
		}
		ws = append(ws, load{name, ss[0]})
	}
	capN := int(math.Ceil(*frac * float64(m.nExpert)))
	bounds := []int{16, 64, 256, 1024, 1 << 30}
	fmt.Printf("# learn\n\nmodel: %d blocks, %d experts, top-%d; each block holds %d experts (%.0f%%); counted sets recomputed every %d tokens, prior worth %.0f tokens\n\n",
		m.nBlocks, m.nExpert, m.k, capN, 100**frac, *period, *priorTok)
	for ti, test := range ws {
		var others []*session
		for oi, o := range ws {
			if oi != ti {
				others = append(others, o.s)
			}
		}
		otherFreq := freqOf(others, m, true, true)
		toks := tokenPicks(test.s, m.nBlocks)
		ls := []learner{
			newLRULearner(m.nBlocks, m.nExpert, capN),
			newCountLearner("counted, empty start", nil, 0, capN, *period, m.nBlocks, m.nExpert),
			newCountLearner("counted, prior = other workloads", otherFreq, *priorTok, capN, *period, m.nBlocks, m.nExpert),
			newCountLearner("counted, prior = router norm", routerNorms(rt, m), *priorTok, capN, *period, m.nBlocks, m.nExpert),
			newCountLearner("static other workloads", otherFreq, 1e12, capN, *period, m.nBlocks, m.nExpert),
		}
		fmt.Printf("## %s: %d tokens (%d prompt, %d decode); hit rate of picks by token index\n\n| policy |", test.name, len(toks), test.s.nPrompt(), len(test.s.steps))
		lo := 0
		for _, b := range bounds {
			if b == 1<<30 {
				fmt.Printf(" %d+ |", lo)
			} else {
				fmt.Printf(" %d-%d |", lo, b-1)
			}
			lo = b
		}
		fmt.Print(" decode |\n|---|")
		for range len(bounds) + 1 {
			fmt.Print("---|")
		}
		fmt.Println()
		for _, l := range ls {
			hit := make([]float64, len(bounds)+1)
			cnt := make([]float64, len(bounds)+1)
			for t := range toks {
				bi := 0
				for t >= bounds[bi] {
					bi++
				}
				for li, picks := range toks[t] {
					for _, e := range picks {
						cnt[bi]++
						in := l.resident(li, e)
						if in {
							hit[bi]++
						}
						if t >= test.s.nPrompt() {
							cnt[len(bounds)]++
							if in {
								hit[len(bounds)]++
							}
						}
					}
				}
				l.observe(toks, t)
			}
			fmt.Printf("| %s |", l.name())
			for i := range hit {
				if cnt[i] == 0 {
					fmt.Print(" - |")
					continue
				}
				fmt.Printf(" %.3f |", hit[i]/cnt[i])
			}
			fmt.Println()
		}
		fmt.Println()
	}
	return nil
}

// nPrompt is how many positions the prompt ran: the most rows any block
// traced (a dense block traces none).
func (s *session) nPrompt() int {
	n := 0
	for _, rows := range s.prompt {
		n = max(n, len(rows))
	}
	return n
}

// seededCache is a policy started with a ranked set of pages resident.
type seededCache struct {
	cache
	label string
}

func (c seededCache) name() string { return c.label }

// seeded loads the hottest pages of seed into c, least hot first so the
// hottest are the most recent, up to the space's capacity; with no seed it
// is c under a new name.
func seeded(c cache, label string, seed []event, nPages int, capB int64, size func(int32) int64) cache {
	keep := rankedKeep(seed, nPages, capB, size)
	c.begin(0, 0)
	for i := len(keep) - 1; i >= 0; i-- {
		c.load(keep[i], math.MaxInt64, 0)
	}
	return seededCache{c, label}
}

// rankedKeep is the hottest pages of seed, hottest first, as many as fit in
// capB.
func rankedKeep(seed []event, nPages int, capB int64, size func(int32) int64) []int32 {
	count := make([]float64, nPages)
	for _, ev := range seed {
		for _, p := range ev.pages {
			count[p]++
		}
	}
	idx := make([]int32, nPages)
	for i := range idx {
		idx[i] = int32(i)
	}
	slices.SortStableFunc(idx, func(a, b int32) int { return cmp.Compare(count[b], count[a]) })
	var keep []int32
	var used int64
	for _, p := range idx {
		if count[p] == 0 || used+size(p) > capB {
			break
		}
		keep, used = append(keep, p), used+size(p)
	}
	return keep
}

// reseedCache is a policy whose space is refilled with a ranked set of pages
// where the prompt ends and decode begins: the sweep of a prefill has put out
// what decode reads, and the set is put back before its first step.
type reseedCache struct {
	cache
	label string
	keep  []int32
	done  bool
	// loaded is the bytes the refill brought in, which no step's miss counts.
	loaded int64
	size   func(int32) int64
}

func (c *reseedCache) name() string { return c.label }

func (c *reseedCache) setPhase(decode bool) {
	if ph, ok := c.cache.(setPhaser); ok {
		ph.setPhase(decode)
	}
	if !decode || c.done {
		return
	}
	c.done = true
	c.cache.begin(0, 0)
	for i := len(c.keep) - 1; i >= 0; i-- {
		if c.cache.has(c.keep[i]) {
			c.cache.use(c.keep[i], math.MaxInt64, 0)
		} else {
			c.cache.load(c.keep[i], math.MaxInt64, 0)
			c.loaded += c.size(c.keep[i])
		}
	}
}

type setPhaser interface{ setPhase(bool) }

// reseeded is c refilled with seed's hottest pages at the first decode step.
func reseeded(c cache, label string, seed []event, nPages int, capB int64, size func(int32) int64) cache {
	return &reseedCache{cache: c, label: label, keep: rankedKeep(seed, nPages, capB, size), size: size}
}
