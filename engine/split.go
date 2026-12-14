package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// splitSum is the model.Model.DerivedBlockGraph key of a mixture block's
// graph adding the host's share of a split step to its routed experts' sum.
const splitSum = 1 << 9

// splitBlock is a block's routed experts as the CPU device holds them
// composed apart: the width of the row they read (graph.SplitRouted's, its
// mask included) and of their sum, and what they read of the block's page.
type splitBlock struct {
	in, sum, k int
	plan       []jlm.Range
}

// splitRest is the CPU device's side of a card's split step (nn.SplitOther).
type splitRest struct{ s *Instance }

// splitGraph is mixture block li's graph as a card runs it with its step
// split by where its pages are: each pick's weight masked to the card's
// picks and the host's share added to the routed experts' sum before the
// rest of the block reads it (graph.SplitAdd).
// Nil where the instance splits nothing -- the CPU unlisted runs none of a
// step -- or the block's experts cannot be run apart.
func (s *Instance) splitGraph(li int) *graph.Graph {
	if s.opt.noSplit || !s.listed(routeLanes) || !s.c.MoEAt(li) {
		return nil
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
// pages (splitRest.SplitRest), their sum added on the card. A block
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
		part, w, k, err := graph.SplitRouted(s.m.Composing().BlockGraph(li))
		if err != nil || k != s.c.NExpertUsed {
			continue
		}
		spec := s.specOf(li, part)
		spec.Cut = w + k
		if spec.Why != nn.DeclineServes || !sp.PrepSplit(li, &nn.LayerPlan{Spec: &spec}) {
			continue
		}
		if len(s.splits) < len(s.m.Layers) {
			s.splits = append(s.splits, make([]splitBlock, len(s.m.Layers)-len(s.splits))...)
		}
		n := part.Values[part.Out[0]].Width
		s.splits[li] = splitBlock{in: w + k, sum: n, k: k, plan: s.m.RolesPlan(li, boundRoles(part))}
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
	for i := range n {
		if !out.Ran[i] {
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
