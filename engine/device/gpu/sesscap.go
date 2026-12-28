package gpu

import (
	"reflect"

	"github.com/jitllm/jitllm/engine/device"
)

// A device serves several sessions over one scratch: their histories are
// paged (pagedattn.go), so no kernel bakes a session's capacity and switching
// sessions is a change of whose pages a call reads, and of the recording.

// moveHead hands the output projection from src to dst. The head is the
// model's, not a capacity's: it rides whichever text scratch is current, and
// src forgets it so that freeing src cannot free the head's buffers.
func moveHead(dst, src *blockScratch) {
	if dst == nil || src == nil || dst == src {
		return
	}
	dst.head, dst.mvHead, dst.heads, dst.sampleGraph = src.head, src.mvHead, src.heads, src.sampleGraph
	dst.sampleWalk, src.sampleWalk = src.sampleWalk, nil
	dst.wholeWalk, src.wholeWalk = src.wholeWalk, nil
	dst.pickGraph, dst.pickHead, src.pickGraph, src.pickHead = src.pickGraph, src.pickHead, nil, nil
	dst.hVecs, dst.hVecBytes, dst.logits, dst.hRaw, dst.hOut = src.hVecs, src.hVecBytes, src.logits, src.hRaw, src.hOut
	dst.embedGraph = src.embedGraph
	dst.embSW, dst.embSV = src.embSW, src.embSV
	dst.embW, dst.posW, dst.embErr = src.embW, src.posW, src.embErr
	// The input rows' buffers are a batch wide whatever the capacity: they
	// move with the head, so a rebuild near the budget does not take them
	// again from a card the history filled.
	dst.embTok, dst.embPos, dst.embCast, dst.embPLE, dst.castViews = src.embTok, src.embPos, src.embCast, src.embPLE, src.castViews
	src.embTok, src.embPos, src.embCast, src.embPLE, src.castViews = nil, nil, nil, nil, nil
	src.head, src.mvHead, src.heads, src.sampleGraph = nil, mv{}, nil, nil
	src.hVecs, src.hVecBytes, src.logits, src.hRaw, src.hOut = nil, 0, nil, nil, nil
}

// sameShape reports that two plans differ at most in capacity, so a scratch
// built for one serves the other once rebuilt at the new capacity -- and the
// scratch built for the old capacity is still right for any session that has
// it.
func sameShape(a, b device.LayerPlan) bool {
	a.MaxSeq, b.MaxSeq = 0, 0
	return reflect.DeepEqual(a, b)
}

// sharesBeyond is sharedBeyond for a caller not holding g.mu.
func (g *devTier) sharesBeyond(li int, sid uint64) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.sharedBeyond(li, sid)
}

// sharedBeyond reports that a session other than sid runs block li or holds
// history on it: the block cannot move between devices or leave the card
// without taking it from that session. Callers hold g.mu.
func (g *devTier) sharedBeyond(li int, sid uint64) bool {
	l := g.layers[li]
	if l == nil {
		return false
	}
	for s := range l.runs {
		if s != sid {
			return true
		}
	}
	for s := range l.kv {
		if s != sid {
			return true
		}
	}
	for s := range l.rec {
		if s != sid {
			return true
		}
	}
	return false
}

// join records that session sid runs block l. Callers hold g.mu.
func (l *layer) join(sid uint64) {
	if l.runs == nil {
		l.runs = map[uint64]struct{}{}
	}
	l.runs[sid] = struct{}{}
}

// heldBy is what session sid holds on this device: its history on every
// block.
func (g *devTier) heldBy(sid uint64) uint64 {
	g.mu.Lock()
	defer g.mu.Unlock()
	var n uint64
	for _, l := range g.layers {
		if l == nil {
			continue
		}
		if kvp := l.kv[sid]; kvp != nil {
			n += kvp.bytes
		}
		if l.rec[sid] != nil {
			n += uint64(g.recSeats[sid].rows) * g.recSlotBytes(l, g.recShared)
		}
	}
	return n + g.pagedHeldBy(sid)
}
