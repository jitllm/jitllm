package main

import (
	"cmp"
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strconv"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
)

// scores is a ranking of a model's experts: scores[li][e], larger resident
// first.
type scores [][]float64

// freqOf counts how often each expert of each block is picked over the
// sessions' rows (prompts, decode steps, or both).
func freqOf(ss []*session, m *model, prompt, decode bool) scores {
	c := make(scores, m.nBlocks)
	for li := range c {
		c[li] = make([]float64, m.nExpert)
	}
	for _, s := range ss {
		if prompt {
			for li, rows := range s.prompt {
				for _, r := range rows {
					for _, e := range r.picks {
						c[li][e]++
					}
				}
			}
		}
		if decode {
			for _, st := range s.steps {
				for li, r := range st {
					for _, e := range r.picks {
						c[li][e]++
					}
				}
			}
		}
	}
	return c
}

// readVector reads the verbatim vector of a block's role, nil when the
// block has none.
func readVector(f *jlm.File, role jlm.Role, li int) []float64 {
	e, ok := f.Find(role, int32(li), -1)
	if !ok {
		return nil
	}
	b, err := f.ReadPayload(e)
	if err != nil {
		return nil
	}
	n := e.Rows() * e.K()
	v := make([]float64, n)
	for i := range v {
		switch e.Type {
		case jlm.TypeF32:
			v[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
		case jlm.TypeF16:
			v[i] = float64(quant.DecodeHalf(binary.LittleEndian.Uint16(b[2*i:])))
		case jlm.TypeBF16:
			v[i] = float64(math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16))
		default:
			return nil
		}
	}
	return v
}

// routerNorms is each expert's router row's L2 norm.
func routerNorms(rt *routers, m *model) scores {
	c := make(scores, m.nBlocks)
	for li := range c {
		c[li] = make([]float64, m.nExpert)
		if rt.w[li] == nil {
			continue
		}
		for e := range m.nExpert {
			var a float64
			for _, x := range rt.w[li][e*rt.k : (e+1)*rt.k] {
				a += float64(x) * float64(x)
			}
			c[li][e] = math.Sqrt(a)
		}
	}
	return c
}

// biasScores is the selection bias a block's experts carry (RoleExpProbsB or
// RoleRouterBias), nil when no block has one.
func biasScores(f *jlm.File, m *model) (scores, jlm.Role) {
	for _, role := range []jlm.Role{jlm.RoleExpProbsB, jlm.RoleRouterBias} {
		c := make(scores, m.nBlocks)
		any := false
		for li := range c {
			if v := readVector(f, role, li); len(v) == m.nExpert {
				c[li], any = v, true
			} else {
				c[li] = make([]float64, m.nExpert)
			}
		}
		if any {
			return c, role
		}
	}
	return nil, 0
}

// residentSet is the set a per-block budget of frac of the experts keeps:
// each block's top ceil(frac*E) by score, a tie to the lower index.
func residentSet(sc scores, frac float64) [][]bool {
	in := make([][]bool, len(sc))
	for li, s := range sc {
		n := int(math.Ceil(frac * float64(len(s))))
		idx := make([]int, len(s))
		for i := range idx {
			idx[i] = i
		}
		slices.SortStableFunc(idx, func(a, b int) int { return cmp.Compare(s[b], s[a]) })
		in[li] = make([]bool, len(s))
		for _, e := range idx[:min(n, len(idx))] {
			in[li][e] = true
		}
	}
	return in
}

// globalSet keeps the frac of all pages with the highest score, across
// blocks.
func globalSet(sc scores, frac float64) [][]bool {
	type pg struct {
		li, e int
		s     float64
	}
	var all []pg
	for li, s := range sc {
		for e, v := range s {
			all = append(all, pg{li, e, v})
		}
	}
	slices.SortStableFunc(all, func(a, b pg) int { return cmp.Compare(b.s, a.s) })
	in := make([][]bool, len(sc))
	for li := range in {
		in[li] = make([]bool, len(sc[li]))
	}
	for _, p := range all[:int(math.Ceil(frac*float64(len(all))))] {
		in[p.li][p.e] = true
	}
	return in
}

// hitRate is the share of the sessions' picks the set holds, prompt rows and
// decode rows apart.
func hitRate(ss []*session, in [][]bool) (prompt, decode float64) {
	var ph, pn, dh, dn float64
	for _, s := range ss {
		for li, rows := range s.prompt {
			for _, r := range rows {
				for _, e := range r.picks {
					pn++
					if in[li][e] {
						ph++
					}
				}
			}
		}
		for _, st := range s.steps {
			for li, r := range st {
				for _, e := range r.picks {
					dn++
					if in[li][e] {
						dh++
					}
				}
			}
		}
	}
	return ph / max(pn, 1), dh / max(dn, 1)
}

// spearman is the rank correlation of a and b, ties given their mean rank.
func spearman(a, b []float64) float64 {
	ra, rb := ranks(a), ranks(b)
	var ma, mb float64
	for i := range ra {
		ma += ra[i]
		mb += rb[i]
	}
	ma /= float64(len(ra))
	mb /= float64(len(rb))
	var num, da, db float64
	for i := range ra {
		num += (ra[i] - ma) * (rb[i] - mb)
		da += (ra[i] - ma) * (ra[i] - ma)
		db += (rb[i] - mb) * (rb[i] - mb)
	}
	if da == 0 || db == 0 {
		return 0
	}
	return num / math.Sqrt(da*db)
}

func ranks(v []float64) []float64 {
	idx := make([]int, len(v))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(x, y int) int { return cmp.Compare(v[x], v[y]) })
	r := make([]float64, len(v))
	for i := 0; i < len(idx); {
		j := i
		for j < len(idx) && v[idx[j]] == v[idx[i]] {
			j++
		}
		for k := i; k < j; k++ {
			r[idx[k]] = float64(i+j-1) / 2
		}
		i = j
	}
	return r
}

// meanSpearman is the mean over blocks of the rank correlation between two
// rankings, and the blocks it was computed over.
func meanSpearman(a, b scores) float64 {
	var t float64
	for li := range a {
		t += spearman(a[li], b[li])
	}
	return t / float64(len(a))
}

// skew is the share of the picks the hottest tenth of each block's experts
// take: how concentrated the routing is.
func skew(c scores) float64 {
	var top, all float64
	for _, s := range c {
		v := slices.Clone(s)
		slices.SortFunc(v, func(a, b float64) int { return cmp.Compare(b, a) })
		for i, x := range v {
			all += x
			if i < (len(v)+9)/10 {
				top += x
			}
		}
	}
	return top / max(all, 1)
}

func rankCmd(args []string) error {
	fs := flag.NewFlagSet("rank", flag.ExitOnError)
	mpath := fs.String("m", "", "the model's container")
	fracF := fs.String("frac", "0.25,0.5,0.64,0.75", "the share of each block's experts held")
	seed := fs.Int64("seed", 1, "the random ranking's seed")
	ggufPath := fs.String("gguf", "", "the model's GGUF, for the experts' weight norms")
	fs.Parse(args)
	m, f, err := openModel(*mpath)
	if err != nil {
		return err
	}
	rt, err := readRouters(f, m)
	if err != nil {
		return err
	}
	bias, biasRole := biasScores(f, m)
	f.Close()
	var fracs []float64
	for _, s := range strings.Split(*fracF, ",") {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return err
		}
		fracs = append(fracs, v)
	}
	type load struct {
		name string
		ss   []*session
	}
	var ws []load
	for _, spec := range fs.Args() {
		name, files, ok := strings.Cut(spec, "=")
		if !ok {
			return fmt.Errorf("workload %q is not name=a.rtr,b.rtr", spec)
		}
		ss, err := loadSessions(strings.Split(files, ","), m, nil)
		if err != nil {
			return err
		}
		ws = append(ws, load{name, ss})
	}
	if len(ws) == 0 {
		return fmt.Errorf("rank: no workloads")
	}
	var enorm, edown scores
	if *ggufPath != "" {
		if enorm, edown, err = expertNorms(*ggufPath, m); err != nil {
			return err
		}
	}
	rng := rand.New(rand.NewSource(*seed))
	random := make(scores, m.nBlocks)
	for li := range random {
		random[li] = make([]float64, m.nExpert)
		for e := range random[li] {
			random[li][e] = rng.Float64()
		}
	}
	fmt.Printf("# rank\n\nmodel: %d blocks, %d experts, top-%d; uniform residency of frac of each block's experts\n\n", m.nBlocks, m.nExpert, m.k)
	for _, w := range ws {
		fmt.Printf("workload %s: %d traces, %d prompt rows, %d decode steps; hottest 10%% of experts take %.1f%% of picks\n",
			w.name, len(w.ss), w.ss[0].nPrompt(), len(w.ss[0].steps), 100*skew(freqOf(w.ss, m, true, true)))
	}
	fmt.Println()
	for ti, test := range ws {
		self := freqOf(test.ss, m, true, true)
		type cand struct {
			name string
			sc   scores
		}
		cands := []cand{{"random", random}, {"router-norm", routerNorms(rt, m)}}
		if enorm != nil {
			cands = append(cands, cand{"expert-norm", enorm}, cand{"expert-norm (down)", edown})
		}
		if bias != nil {
			cands = append(cands, cand{fmt.Sprintf("bias(role %d)", biasRole), bias})
		}
		for oi, other := range ws {
			if oi != ti {
				cands = append(cands, cand{"freq from " + other.name, freqOf(other.ss, m, true, true)})
			}
		}
		if len(ws) > 2 {
			var rest []*session
			for oi, other := range ws {
				if oi != ti {
					rest = append(rest, other.ss...)
				}
			}
			cands = append(cands, cand{"freq from all others", freqOf(rest, m, true, true)})
		}
		cands = append(cands, cand{"freq in-sample", self})
		fmt.Printf("## test on %s (hit rate of picks, prompt / decode)\n\n| ranking | rho vs in-sample |", test.name)
		for _, fr := range fracs {
			fmt.Printf(" f=%.2f block | f=%.2f global |", fr, fr)
		}
		fmt.Print("\n|---|---|")
		for range fracs {
			fmt.Print("---|---|")
		}
		fmt.Println()
		for _, c := range cands {
			fmt.Printf("| %s | %.3f |", c.name, meanSpearman(c.sc, self))
			for _, fr := range fracs {
				pp, dd := hitRate(test.ss, residentSet(c.sc, fr))
				gp, gd := hitRate(test.ss, globalSet(c.sc, fr))
				fmt.Printf(" %.3f / %.3f | %.3f / %.3f |", pp, dd, gp, gd)
			}
			fmt.Println()
		}
		fmt.Println()
	}
	return nil
}
