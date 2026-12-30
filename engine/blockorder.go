package engine

import (
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// blockOrder is the order a prompt runs the instance's blocks in
// (sched.Order), read from what reads what. A block reads the block before it
// in its call (model.Model.RunBaseAt names the call), so each call is a
// range; a call past the text's writes rows of the prompt, which the text's
// first block reads, so it runs first, the calls in block order; and the
// text's blocks, whose last the output head reads and which every token runs
// again, come last. A block of no range -- a prediction block, read after the
// head -- is one the order does not reach.
func (s *Instance) blockOrder() sched.Order {
	o := s.order[:0]
	top, text := s.blockTop(), min(s.c.NLayer, s.blockTop())
	for li := max(s.heldLo, text); li < top; {
		base, hi := s.m.RunBaseAt(li), li+1
		for hi < top && s.m.RunBaseAt(hi) == base {
			hi++
		}
		if base != 0 {
			o = append(o, sched.Range{Lo: li, Hi: hi})
		}
		li = hi
	}
	if s.heldLo < text {
		o = append(o, sched.Range{Lo: s.heldLo, Hi: text})
	}
	s.order = o
	return o
}

// stateOrder tells ld the order its pager reads next uses from, where it
// pages (nn.BlockOrderer).
func (s *Instance) stateOrder(ld nn.LayerDevice) {
	if bo, ok := ld.(nn.BlockOrderer); ok {
		bo.SetBlockOrder(s.blockOrder())
	}
}
