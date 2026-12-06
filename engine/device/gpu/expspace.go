package gpu

import "github.com/jitllm/jitllm/format/jlm"

// expSpace is a card's page space for a model's expert pages: slots of one
// sheet set each, every slot holding one expert page -- the container's unit,
// one per (mixture block, expert) -- of whichever block last missed it. A
// block short of a slot takes the one the pages' order gives up first
// (jlm.EvictsBefore, the host's frames' order), whichever block's page that
// is: the space is the model's on the card, not a block's.
//
// The space is one bank per matrix (bank), shared by every streamed block
// whose sheets have its shape, each block reading it through its page table
// (servedPart.pagesIn).
type expSpace struct {
	bank   [3]*resident
	owner  []expertPage
	used   []uint64
	tick   uint64
	blocks int // the blocks that joined it (streamBank.join)
}

// expertPage is the page a slot holds: expert e of the block st streams;
// st nil for a free slot.
type expertPage struct {
	st *streamBank
	e  int32
}

func newExpSpace(n int) *expSpace {
	return &expSpace{owner: make([]expertPage, n), used: make([]uint64, n)}
}

// slots is how many expert pages the space holds at once.
func (sp *expSpace) slots() int { return len(sp.owner) }

// victim is the slot to give up for a miss: among the slots the call in
// progress has not touched, the first in the pages' order -- a free slot,
// else the least recently used page -- or -1 when every slot is in use.
func (sp *expSpace) victim() int {
	v := -1
	var best jlm.Evictable
	for s, u := range sp.used {
		if u == sp.tick {
			continue
		}
		c := jlm.Evictable{Expert: true, Used: u, ID: s}
		if sp.owner[s].st == nil {
			c.Used = 0
		}
		if v < 0 || jlm.EvictsBefore(c, best) {
			v, best = s, c
		}
	}
	return v
}

// drop frees every slot holding one of st's pages.
func (sp *expSpace) drop(st *streamBank) {
	for s, o := range sp.owner {
		if o.st == st {
			sp.owner[s], sp.used[s] = expertPage{}, 0
		}
	}
	for i := range st.slotOf {
		st.slotOf[i] = -1
	}
}

// bytes is what the space's shared banks hold on the card, charged once
// whatever number of blocks read them.
func (sp *expSpace) bytes() uint64 {
	var n uint64
	for _, r := range sp.bank {
		if r != nil && r.ok {
			n += r.planes()
		}
	}
	return n
}
