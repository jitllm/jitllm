package gpu

import (
	"math/rand/v2"
	"testing"

	"github.com/jitllm/jitllm/composer"
)

// TestAGateTakesNoPageTheTokenStillReads runs the page gates' bookkeeping
// over tokens of random selections in a space far smaller than the experts,
// as the card meets it: each block's gate reads the card's copy of its
// table, a miss rings, the host settles the blocks before it, takes the
// victims its fill would (lookup) and patches every table the move changed
// before the block's experts read. Every page a block then reads must hold
// the expert its table names -- a victim the token still reads, or a table
// left unpatched, reads another's page. It counts the pages taken from
// blocks the token had not run yet that those blocks then read, so the
// case the patch exists for is run.
func TestAGateTakesNoPageTheTokenStillReads(t *testing.T) {
	for _, c := range []struct{ blocks, experts, k, slots int }{
		{4, 8, 2, 5}, {6, 16, 4, 9}, {3, 64, 8, 17}, {8, 4, 1, 3},
	} {
		r := rand.New(rand.NewPCG(uint64(c.blocks), uint64(c.experts)))
		sp := newExpSpace([]spaceClass{{stride: spaceAlign, n: c.slots}})
		g := &devTier{devShared: &devShared{Config: &Config{}}, Stats: &Stats{}}
		d := &doorbell{bellN: cardRound(4 * (c.k + 2)), done: make([]bool, c.blocks)}
		d.host = make([]byte, c.blocks*d.bellN)
		g.door, g.tokGate = d, true
		card := make([][]uint32, c.blocks)
		g.layers = map[int]*layer{}
		for li := range c.blocks {
			st := &streamBank{li: li, nExpert: c.experts, sel: make([]uint32, c.k)}
			st.join(sp, c.experts)
			g.layers[li] = &layer{stream: st}
			d.watch = append(d.watch, li)
		}
		write := func(bi int, tab []uint32) error {
			card[bi] = append(card[bi][:0], tab...)
			return nil
		}
		ahead, rings := 0, 0
		for tok := range 200 {
			// The step's staging (cardStage): every table the space moved.
			for li := range c.blocks {
				if st := g.layers[li].stream; !st.dsync {
					g.cardTable(st, false)
					write(li, st.dmap)
					st.dsync = true
				}
			}
			taken := map[[2]int]bool{}
			for li := range c.blocks {
				st := g.layers[li].stream
				for j, e := range r.Perm(c.experts)[:c.k] {
					*d.slot(li, j) = uint32(e)
				}
				miss := false
				for j := range c.k {
					miss = miss || card[li][*d.slot(li, j)] == composer.PageMiss
				}
				if miss {
					rings++
					before := make([]expertPage, c.slots)
					copy(before, sp.owner)
					if err := g.before(d, li); err != nil {
						t.Fatal(err)
					}
					st.lookup(g)
					st.items = st.items[:0]
					d.done[li] = true
					for s := range sp.owner {
						if o := before[s].st; o != nil && sp.owner[s] != before[s] && o.li > li {
							taken[[2]int{o.li, int(before[s].e)}] = true
						}
					}
					if err := g.patch(c.blocks, write); err != nil {
						t.Fatal(err)
					}
				}
				for j := range c.k {
					e := *d.slot(li, j)
					s := card[li][e]
					if s == composer.PageMiss || sp.owner[s] != (expertPage{st: st, e: int32(e)}) {
						t.Fatalf("%+v token %d: block %d reads expert %d from slot %d, which holds %+v", c, tok, li, e, int32(s), sp.owner[min(s, uint32(c.slots-1))])
					}
					if taken[[2]int{li, int(e)}] {
						ahead++
					}
				}
			}
			for li := range c.blocks {
				if !d.done[li] {
					if err := g.hit(d, li); err != nil {
						t.Fatal(err)
					}
				}
				d.done[li] = false
			}
		}
		t.Logf("%+v: %d rings, %d reads of a page taken from a block the token had not run yet", c, rings, ahead)
		if rings == 0 || ahead == 0 {
			t.Fatalf("%+v: %d gates rang and %d pages a block ahead needed were taken: the case is not run", c, rings, ahead)
		}
	}
}
