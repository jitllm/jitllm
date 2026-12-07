package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// composeSplits has the CPU device compose, apart from each block's own
// form, the routed experts of every mixture block of [lo, hi) whose graph
// splits (graph.SplitRouted), once, as a device is attached: a one-row step
// of a block a card streams the experts of may run the selected experts the
// card's page space holds there and the rest here, from the host's pages
// (RunMisses). A block already composed so keeps its form; a move composes
// nothing.
func (s *Instance) composeSplits(lo, hi int) {
	sp, cpu := s.places[routeLanes].(nn.SplitPlacer)
	if !cpu || s.opt.noSplit || !s.c.MoE() {
		return
	}
	for li := lo; li < hi; li++ {
		if !s.c.MoEAt(li) || li < len(s.splitW) && s.splitW[li] > 0 {
			continue
		}
		g := s.m.Composing().BlockGraph(li)
		if g == nil {
			continue
		}
		part, w, err := graph.SplitRouted(g)
		if err != nil {
			continue
		}
		rw := g.Values[g.Out[0]].Width
		spec := s.specOf(li, part)
		spec.Cut = w + rw
		if spec.Why != nn.DeclineServes || !sp.PrepSplit(li, &nn.LayerPlan{Spec: &spec}) {
			continue
		}
		if len(s.splitW) < len(s.m.Layers) {
			s.splitW = append(s.splitW, make([]int, len(s.m.Layers)-len(s.splitW))...)
		}
		if len(s.splitPlans) < s.hi-s.lo {
			s.splitPlans = append(s.splitPlans, make([][]jlm.Range, s.hi-s.lo-len(s.splitPlans))...)
		}
		s.splitW[li], s.splitRW = w, rw
		s.splitPlans[li-s.lo] = s.m.RolesPlan(li, boundRoles(part))
	}
}

// RunMisses runs on the CPU device what a card left to the host of a
// split step of block out.Block (nn.MissRunner), from the host's pages, a
// row at a time: the row the card read back, what the experts read and the
// mask of those the host runs, over a zero residual, so the row's Sum is
// their weighted sum alone, which the card adds to its own. A row the card
// ran every pick of sums zero and runs nothing here. false where the
// block's routed experts are not composed apart.
func (s *Instance) RunMisses(out *nn.SplitOut) (bool, error) {
	li := out.Block
	if li < s.lo || li >= s.hi || li >= len(s.splitW) || s.splitW[li] == 0 || out.Rows < 1 {
		return false, nil
	}
	w, rw, rows := s.splitW[li], s.splitRW, out.Rows
	if len(out.Row) < rows*(w+rw) || len(out.Sum) < rows*rw || len(out.Misses) < rows {
		return false, fmt.Errorf("engine: block %d's split of %d rows reads %d floats and sums %d a row, handed %d, %d and %d rows' misses",
			li, rows, w+rw, rw, len(out.Row), len(out.Sum), len(out.Misses))
	}
	r := &s.routes[routeLanes]
	sr, ok := r.run.(nn.SplitRunner)
	if !ok {
		return false, nil
	}
	if len(s.cutPlans) < s.hi-s.lo {
		s.cutPlans = append(s.cutPlans, make([][]jlm.Range, s.hi-s.lo-len(s.cutPlans))...)
	}
	s.cutPlans[li-s.lo] = s.splitPlans[li-s.lo]
	err := s.splitRows(sr, r, li, out)
	s.cutPlans[li-s.lo] = nil
	return err == nil, err
}

// splitRows is RunMisses' rows, each run on the CPU device through sr.
func (s *Instance) splitRows(sr nn.SplitRunner, r *route, li int, out *nn.SplitOut) error {
	w, rw := s.splitW[li], s.splitRW
	for i := range out.Rows {
		row, sum := out.Row[i*(w+rw):(i+1)*(w+rw)], out.Sum[i*rw:(i+1)*rw]
		if out.Misses[i] == 0 {
			clear(sum)
			continue
		}
		clear(row[w:])
		if !sr.RunSplit(li, s.pos, sum, row) {
			if err := s.runRefusal(r, li); err != nil {
				return err
			}
			return fmt.Errorf("engine: block %d's missed experts failed on the CPU device", li)
		}
		s.splitExperts += out.Misses[i]
	}
	return nil
}
