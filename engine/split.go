package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// composeSplits has the CPU device compose, apart from each block's own
// form, the routed experts of every mixture block of [lo, hi) whose graph
// splits (graph.SplitRouted), once, when a card that splits a step by where
// its pages are (nn.SplitDevice) is attached: a decode step of a block that
// streams its experts runs the selected experts the card's page space holds
// there and the rest here, from the host's pages (splitRest). A block
// already composed so keeps its form; a move composes nothing.
func (s *Instance) composeSplits(lo, hi int) {
	_, card := s.ld.(nn.SplitDevice)
	sp, cpu := s.places[routeLanes].(nn.SplitPlacer)
	if !card || !cpu || s.opt.noSplit || !s.c.MoE() {
		return
	}
	k := s.c.NExpertUsed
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
		if len(s.split.Picks) != k {
			s.split.Picks, s.split.W = make([]uint32, k), make([]float32, k)
		}
		if len(s.split.Row) < w+rw {
			s.split.Row = make([]float32, w+rw)
		}
	}
}

// splitOn says a decode step of block li splits its selection by where its
// pages are: its routed experts are composed apart on the CPU device, it
// runs whole on a card, and the card streams its experts through a page
// space (nn.SplitDevice.SplitsAt).
func (s *Instance) splitOn(li int) bool {
	if li >= len(s.splitW) || s.splitW[li] == 0 || s.cutAt(li) || !s.devAt(li) {
		return false
	}
	sd, ok := s.ld.(nn.SplitDevice)
	return ok && sd.SplitsAt(li)
}

// splitEnd is the end of a decode run of blocks [li, hi) on the card: the
// block after the first that splits its step, whose missed experts the
// CPU device runs before the next block reads the residual, and that block
// (-1 for none).
func (s *Instance) splitEnd(li, hi int) (end, split int) {
	for k := li; k < hi; k++ {
		if s.splitOn(k) {
			return k + 1, k
		}
	}
	return hi, -1
}

// armSplit hands the card the block whose step it splits in the run about
// to be made (li, -1 for none) and what the split fills.
func (s *Instance) armSplit(li int) {
	sd, ok := s.ld.(nn.SplitDevice)
	if !ok {
		return
	}
	if li < 0 {
		sd.SetSplit(nil)
		return
	}
	s.split.Block, s.split.Hits, s.split.Misses = li, 0, -1
	sd.SetSplit(&s.split)
}

// splitRest runs on the CPU device the experts block li's split step left
// to the host, from the host's pages, adding them to the residual the card
// wrote: the row the card read back (what the experts read), then the
// residual, through the graph graph.SplitRouted made.
func (s *Instance) splitRest(li int) error {
	out := &s.split
	if out.Misses <= 0 {
		return nil
	}
	w, rw := s.splitW[li], s.splitRW
	x := s.resid()
	if len(x) < rw {
		return fmt.Errorf("engine: block %d's split adds to a residual of %d floats, %d held", li, rw, len(x))
	}
	row := out.Row[:w+rw]
	copy(row[w:], x[:rw])
	r := &s.routes[routeLanes]
	sr, ok := r.run.(nn.SplitRunner)
	if !ok {
		return fmt.Errorf("engine: the CPU device runs no block's routed experts apart")
	}
	if err := s.openRun(r); err != nil {
		return err
	}
	if len(s.cutPlans) < s.hi-s.lo {
		s.cutPlans = append(s.cutPlans, make([][]jlm.Range, s.hi-s.lo-len(s.cutPlans))...)
	}
	s.cutPlans[li-s.lo] = s.splitPlans[li-s.lo]
	ran := sr.RunSplit(li, s.pos, x, row, out.Picks, out.W)
	s.cutPlans[li-s.lo] = nil
	if !ran {
		if err := s.runRefusal(r, li); err != nil {
			return err
		}
		return fmt.Errorf("engine: block %d's missed experts failed on the CPU device", li)
	}
	s.splitExperts += out.Misses
	return nil
}
