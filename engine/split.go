package engine

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// splitSum and splitPicks are the model.Model.DerivedBlockGraph keys of a
// mixture block's graph taking the host's share of a split step: added to
// its routed experts' sum (graph.SplitAdd), or each pick it runs in place of
// the card's (graph.SplitAddPicks).
const (
	splitSum   = 1 << 9
	splitPicks = 1<<9 + 1
)

// splitBlock is a block's routed experts as the CPU device holds them
// composed apart: the width of the row the card hands over (what they read,
// then its mask over the picks) and of what they write, and what they read
// of the block's page.
type splitBlock struct {
	in, sum, k int
	plan       []jlm.Range
	// missed says the block's experts run one missed pick at a time
	// (graph.SplitMissed), over a row of cut floats: what they read, w wide,
	// then the pick's expert, each pick's output unit floats of sum.
	missed       bool
	w, cut, unit int
}

// splitRest is the CPU device's side of a card's split step (nn.SplitOther).
type splitRest struct{ s *Instance }

// splitsMissed says block li's host half runs the picks the card leaves it
// one at a time (graph.SplitMissed), the card weighing and adding them.
func (s *Instance) splitsMissed(li int) bool {
	return s.opt.missedSplit && s.m.DerivedBlockGraph(li, splitPicks, func(g *graph.Graph) *graph.Graph {
		if _, _, _, err := graph.SplitMissed(g); err != nil {
			return nil
		}
		d, err := graph.SplitAddPicks(g)
		if err != nil {
			return nil
		}
		return d
	}) != nil
}

// splitGraph is mixture block li's graph as a card runs it with its step
// split by where its pages are: the host's share taken in place of the
// card's (graph.SplitAddPicks) where the host runs its picks one at a time,
// else added to the routed experts' sum with each pick's weight masked to the
// card's picks (graph.SplitAdd).
// Nil where the instance splits nothing -- the CPU unlisted runs none of a
// step -- or the block's experts cannot be run apart.
func (s *Instance) splitGraph(li int) *graph.Graph {
	if s.opt.noSplit || !s.listed(routeLanes) || !s.c.MoEAt(li) {
		return nil
	}
	if s.splitsMissed(li) {
		return s.m.DerivedBlockGraph(li, splitPicks, nil)
	}
	return s.m.DerivedBlockGraph(li, splitSum, func(g *graph.Graph) *graph.Graph {
		d, err := graph.SplitAdd(g)
		if err != nil {
			return nil
		}
		return d
	})
}

// composeSplits has the CPU device compose, apart from each block's own
// form, the routed experts of every mixture block of [lo, hi) a card runs
// split (splitGraph), once, and hands the card what a split step fills: a
// one-row step of a block streaming its experts runs the selected experts
// the card's page space holds there and the rest here, from the host's
// pages (splitRest.SplitRest), their output taken on the card. A block
// already composed so keeps its form; a move composes nothing.
func (s *Instance) composeSplits(lo, hi int) {
	sd, card := s.ld.(nn.SplitDevice)
	sp, cpu := s.places[routeLanes].(nn.SplitPlacer)
	if !card || !cpu || s.opt.noSplit || !s.listed(routeLanes) || !s.c.MoE() {
		return
	}
	held := false
	for li := lo; li < hi; li++ {
		if li < len(s.splits) && s.splits[li].in > 0 {
			held = true
			continue
		}
		if s.splitGraph(li) == nil {
			continue
		}
		bg := s.m.Composing().BlockGraph(li)
		missed := s.splitsMissed(li)
		var part *graph.Graph
		var w, k, unit, cut int
		var err error
		if missed {
			part, w, unit, err = graph.SplitMissed(bg)
			k, cut = bg.Values[graph.ExpertSelection(bg)].Width, w+1
		} else {
			part, w, k, err = graph.SplitRouted(bg)
			cut = w + k
		}
		if err != nil || k != s.c.NExpertUsed {
			continue
		}
		spec := s.specOf(li, part)
		spec.Cut = cut
		if missed {
			spec.Rows = k
		}
		if spec.Why != nn.DeclineServes || !sp.PrepSplit(li, &nn.LayerPlan{Spec: &spec}) {
			continue
		}
		if len(s.splits) < len(s.m.Layers) {
			s.splits = append(s.splits, make([]splitBlock, len(s.m.Layers)-len(s.splits))...)
		}
		n := part.Values[part.Out[0]].Width
		if missed {
			n = k * unit
			s.splitRow = grow32(s.splitRow, k*cut)
		}
		s.splits[li] = splitBlock{in: w + k, sum: n, k: k, plan: s.m.RolesPlan(li, boundRoles(part)), missed: missed, w: w, cut: cut, unit: unit}
		if len(s.split.Picks) < k {
			s.split.Sel, s.split.Picks = make([]uint32, k), make([]uint32, k)
		}
		s.split.Row = grow32(s.split.Row, w+k)
		s.split.Sum = grow32(s.split.Sum, n)
		if len(s.split.Ran) == 0 {
			s.split.Ran = make([]bool, 1)
		}
		held = true
	}
	if held {
		s.splitRest.s = s
		s.split.Rest = &s.splitRest
		sd.SetSplit(&s.split)
	}
}

// SplitRest runs on the CPU device the experts a card left to the host of
// block li's split step, from the host's pages, over each row the card read
// back that the host runs (nn.SplitOut.Ran), writing its sum
// (nn.SplitOther); a block whose experts it holds no composition of apart
// runs whole on the card.
func (h *splitRest) SplitRest(li int, out *nn.SplitOut) (bool, error) {
	s := h.s
	if li >= len(s.splits) || s.splits[li].in == 0 {
		return false, nil
	}
	b := s.splits[li]
	n := out.Rows
	if n < 1 || len(out.Row) < n*b.in || len(out.Sum) < n*b.sum || len(out.Sel) < n*b.k || len(out.Picks) < n*b.k || len(out.Ran) < n {
		return false, fmt.Errorf("engine: block %d's split of %d rows reads %d floats a row into a sum of %d, handed %d and %d floats and %d picks",
			li, n, b.in, b.sum, len(out.Row), len(out.Sum), len(out.Picks))
	}
	s.crossCall()
	defer s.crossReturned()
	r := &s.routes[routeLanes]
	sr, ok := r.run.(nn.SplitRunner)
	if !ok {
		return false, fmt.Errorf("engine: the CPU device runs no block's routed experts apart")
	}
	if err := s.openRun(r); err != nil {
		return false, err
	}
	if len(s.cutPlans) < s.hi-s.lo {
		s.cutPlans = append(s.cutPlans, make([][]jlm.Range, s.hi-s.lo-len(s.cutPlans))...)
	}
	was := s.cutPlans[li-s.lo]
	s.cutPlans[li-s.lo] = b.plan
	if b.missed && n > 1 && !s.missedByRow && s.runMissedStep(sr, li, b, out) {
		s.cutPlans[li-s.lo] = was
		return true, nil
	}
	for i := range n {
		if !out.Ran[i] {
			continue
		}
		if b.missed {
			if !s.runMissed(sr, li, b, out, i) {
				s.cutPlans[li-s.lo] = was
				if err := s.runRefusal(r, li); err != nil {
					return false, err
				}
				return false, fmt.Errorf("engine: block %d's missed experts failed on the CPU device", li)
			}
			continue
		}
		agreed, ran := sr.RunSplit(li, s.pos, out.Sum[i*b.sum:(i+1)*b.sum], out.Row[i*b.in:(i+1)*b.in],
			out.Sel[i*b.k:(i+1)*b.k], out.Picks[i*b.k:(i+1)*b.k])
		if !ran {
			s.cutPlans[li-s.lo] = was
			if err := s.runRefusal(r, li); err != nil {
				return false, err
			}
			return false, fmt.Errorf("engine: block %d's missed experts failed on the CPU device", li)
		}
		if !agreed {
			s.cutPlans[li-s.lo] = was
			return false, nil
		}
	}
	s.cutPlans[li-s.lo] = was
	return true, nil
}

// runMissed runs the picks of row i the card left to the host: in one call
// of their form of several rows, a row a pick, each output then moved to
// its pick's place in the row's sum; else one form a pick, each writing
// there. It reports whether they all ran.
func (s *Instance) runMissed(sr nn.SplitRunner, li int, b splitBlock, out *nn.SplitOut, i int) bool {
	card := out.Row[i*b.in : (i+1)*b.in]
	sum := out.Sum[i*b.sum : (i+1)*b.sum]
	m := 0
	for j := range b.k {
		if card[b.w+j] == 0 {
			continue
		}
		row := s.splitRow[m*b.cut : (m+1)*b.cut]
		copy(row, card[:b.w])
		row[b.w] = math.Float32frombits(out.Sel[i*b.k+j])
		m++
	}
	if m == 0 {
		return true
	}
	if sr.RunSplitRows(li, s.pos, m, sum[:m*b.unit], s.splitRow[:m*b.cut]) {
		s.missedCalls++
		r := m - 1
		for j := b.k - 1; j >= 0 && r >= 0; j-- {
			if card[b.w+j] == 0 {
				continue
			}
			if j != r {
				copy(sum[j*b.unit:(j+1)*b.unit], sum[r*b.unit:(r+1)*b.unit])
			}
			r--
		}
		s.missedRuns += m
		return true
	}
	for j, r := 0, 0; j < b.k; j++ {
		if card[b.w+j] == 0 {
			continue
		}
		if _, ran := sr.RunSplit(li, s.pos, sum[j*b.unit:(j+1)*b.unit], s.splitRow[r*b.cut:(r+1)*b.cut], nil, nil); !ran {
			return false
		}
		r++
		s.missedRuns++
	}
	return true
}

// missedPair is a missed pick of a split step: the row that picked it, its
// place among the row's picks, and its expert.
type missedPair struct {
	row, pick int
	expert    uint32
}

// runMissedStep runs every pick the card left to the host of a split step
// of several rows in one call of their form of several rows, a row a pick,
// the picks in expert order: the rows that picked one expert run one after
// another, so its weights are read from memory once for them rather than
// once a row. Each output then lands at its pick's place in its row's sum.
// It reports whether they ran; where not, nothing was written.
func (s *Instance) runMissedStep(sr nn.SplitRunner, li int, b splitBlock, out *nn.SplitOut) bool {
	p := s.missedPairs[:0]
	for i := range out.Rows {
		if !out.Ran[i] {
			continue
		}
		card := out.Row[i*b.in : (i+1)*b.in]
		for j := range b.k {
			if card[b.w+j] != 0 {
				p = append(p, missedPair{row: i, pick: j, expert: out.Sel[i*b.k+j]})
			}
		}
	}
	s.missedPairs = p
	if len(p) == 0 {
		return true
	}
	slices.SortFunc(p, func(x, y missedPair) int { return cmp.Compare(x.expert, y.expert) })
	s.splitRow = grow32(s.splitRow, len(p)*b.cut)
	s.missedOut = grow32(s.missedOut, len(p)*b.unit)
	for q, x := range p {
		row := s.splitRow[q*b.cut : (q+1)*b.cut]
		copy(row, out.Row[x.row*b.in:x.row*b.in+b.w])
		row[b.w] = math.Float32frombits(x.expert)
	}
	if !sr.RunSplitRows(li, s.pos, len(p), s.missedOut, s.splitRow[:len(p)*b.cut]) {
		return false
	}
	for q, x := range p {
		at := x.row*b.sum + x.pick*b.unit
		copy(out.Sum[at:at+b.unit], s.missedOut[q*b.unit:(q+1)*b.unit])
		if q == 0 || x.expert != p[q-1].expert {
			s.missedExperts++
		}
	}
	s.missedCalls++
	s.missedRuns += len(p)
	return true
}
