package gpu

import (
	"slices"

	"github.com/jitllm/jitllm/sched"
)

// SetBlockOrder states the order a prompt runs the model's blocks in
// (nn.BlockOrderer): every card's pager reads a block's next use from it.
func (g *GPU) SetBlockOrder(o sched.Order) {
	for _, d := range g.devs {
		d.mu.Lock()
		d.order = slices.Clone(o)
		d.mu.Unlock()
	}
}

// SetBlockOrder is GPU.SetBlockOrder.
func (s *gpuSession) SetBlockOrder(o sched.Order) { s.g.SetBlockOrder(o) }

// blockOrder is the stated order, or where none was stated one range over
// every block the card holds: the order of a model whose blocks one call
// runs. Callers hold g.mu.
func (g *devTier) blockOrder() sched.Order {
	if len(g.order) > 0 {
		return g.order
	}
	g.order1[0] = sched.Range{Lo: 0, Hi: g.layersHi}
	return g.order1[:]
}

// place is the session's place in the run order: where its last call left
// it, or before the first block every token runs where none has. Callers
// hold g.mu.
func (g *devTier) place() sched.At {
	o := g.blockOrder()
	if ds := g.devSess; ds != nil && ds.atSet && ds.at.K < len(o) {
		return ds.at
	}
	return o.Start()
}

// enter moves the session's place to a call running blocks from lo
// (sched.Order.Enter). A call the order does not state leaves it before
// the first block every token runs. Callers do not hold g.mu.
func (g *devTier) enter(lo int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if ds := g.devSess; ds != nil {
		ds.at, _ = g.blockOrder().Enter(g.place(), lo)
		ds.atSet = true
	}
}

// runs is the session's place at block li, about to run: in its call's
// range where that holds li, else where the order places li alone. Callers
// hold g.mu.
func (g *devTier) runs(li int) sched.At {
	o, at := g.blockOrder(), g.place()
	if at.K >= 0 && li >= o[at.K].Lo && li < o[at.K].Hi {
		at.Cur = li
	} else {
		at = o.Locate(li)
	}
	if ds := g.devSess; ds != nil {
		ds.at, ds.atSet = at, true
	}
	return at
}
