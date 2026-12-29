package gpu

import (
	"maps"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// statedPlan is fakePlan with the statement a model's front end gives a
// device that composes a block from its plan alone (nn.BlockSpec): each
// matrix in the Q4_0 blockWeights holds it in, each vector in float32.
func statedPlan() *nn.LayerPlan {
	p := fakePlan()
	f := map[jlm.Role]jlm.Type{}
	for _, o := range p.Graph.Ops {
		for _, w := range o.Weight {
			if w.Rows > 0 {
				f[w.Role] = jlm.TypeQ4
			} else {
				f[w.Role] = jlm.TypeF32
			}
		}
	}
	p.Spec = &nn.BlockSpec{Graph: p.Graph, Formats: f, Page: 1, Keys: 1, Seqs: 1, Rotaries: p.Rotaries}
	return p
}

// codeOnlyBytes is the most a card keeping a model's code may charge with
// none of its blocks, no head and nothing kept for them: the rotary marks
// arena the kept tables read (growMarks' first size) and the every-row word
// the parts bind.
const codeOnlyBytes = 4*1024 + 4

// cardNoBlock is the fixture of the gates below: four blocks of a stated
// plan, a server's 512-row ragged step stated (the card reserves its rows'
// head beside the blocks it places), and what block 1 placed alone, its
// code composed, charges.
type cardNoBlock struct {
	n   int
	p   *nn.LayerPlan
	ws  []*nn.LayerWeights
	lis []int
	ps  []*nn.LayerPlan
	one uint64
}

func newCardNoBlock(t *testing.T) *cardNoBlock {
	t.Helper()
	c := &cardNoBlock{n: 4, p: statedPlan()}
	c.ws = blocks(c.p, c.n)
	for i := range c.n {
		c.lis, c.ps = append(c.lis, i), append(c.ps, c.p)
	}
	g, _ := c.open(t, 1<<34, nil)
	if !g.PrepLayer(1, c.p, c.ws[1]) {
		t.Fatalf("PrepLayer(1) alone: %s", g.Err())
	}
	g.composeCode(c.lis, c.ps)
	c.one = g.VRAM()[0].Used
	return c
}

// least is the smallest card a block is placed on, to 64 KiB: the tier
// narrows its width and withholds what is optional to fit one.
func (c *cardNoBlock) least(t *testing.T) uint64 {
	t.Helper()
	lo, hi := uint64(0), c.one
	for hi-lo > 64<<10 {
		mid := lo + (hi-lo)/2
		if g, _ := c.open(t, mid, nil); g.PrepLayer(1, c.p, c.ws[1]) {
			hi = mid
		} else {
			lo = mid
		}
	}
	return hi
}

// open is a tier on one fake card of budget bytes, spending pool where it
// is given (another model's tier on the same card, as a registry hands it).
func (c *cardNoBlock) open(t *testing.T, budget uint64, pool *Pool) (*GPU, *devTier) {
	t.Helper()
	g, err := New([]Slot{{Dev: &fakeDev{name: "card", api: "ptx"}, Bytes: budget, Pool: pool}},
		WithDeviceTune(TuneOff), WithConfig(func(c *Config) { c.StepRows = 512 }))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(g.Close)
	return g, g.devs[0]
}

// emptied places every block on g, composes their code and moves every one
// off: the card holds no block and no head.
func (c *cardNoBlock) emptied(t *testing.T, g *GPU) {
	t.Helper()
	for li := range c.n {
		if !g.PrepLayer(li, c.p, c.ws[li]) {
			t.Fatalf("PrepLayer(%d): %s", li, g.Err())
		}
	}
	g.composeCode(c.lis, c.ps)
	g.ReleaseLayers(0, c.n)
	v := g.VRAM()[0]
	if placed := g.Placed()[0]; placed != 0 || len(v.Blocks) != 0 || v.Head {
		t.Fatalf("every block released: %d block(s) placed, the report's %v, head %v", placed, v.Blocks, v.Head)
	}
	for li := range c.n {
		if !g.keeps(li, c.p) {
			t.Fatalf("every block released: the card holds no code of block %d: %s", li, g.CodeWhy(li))
		}
	}
}

// kept says what d holds of its own with no block: its scratch, its parts'
// buffers, whether a scratch set is held, and the report's Used and Kept.
type keptBytes struct {
	scratch, inst, used, kept uint64
	sets                      bool
}

func keptOf(g *GPU, d *devTier) keptBytes {
	v := g.VRAM()[0]
	d.mu.Lock()
	defer d.mu.Unlock()
	return keptBytes{d.scratch, d.instBytes, v.Used, v.Kept, d.bs != nil || len(d.bbs) != 0}
}

// setsOf is d's scratch sets: the step's, and each width's.
func setsOf(d *devTier) (*blockScratch, map[int]*blockScratch) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.bs, maps.Clone(d.bbs)
}

// holdsNone fails t unless d, holding no block, gave back all it kept.
func holdsNone(t *testing.T, g *GPU, d *devTier, what string) {
	t.Helper()
	k := keptOf(g, d)
	if k.used > codeOnlyBytes || k.scratch != 0 || k.inst != 0 || k.sets || k.kept != 0 {
		t.Errorf("%s: the card charges %d bytes with no block and no head (at most %d once its need took them): "+
			"scratch %d, parts' buffers %d, scratch sets held %v, reported kept %d",
			what, k.used, codeOnlyBytes, k.scratch, k.inst, k.sets, k.kept)
		for _, l := range g.VRAM()[0].Charged {
			if l.Bytes > 0 {
				t.Logf("    %-45s %d", l.Name, l.Bytes)
			}
		}
	}
	if g.Budgets()[0].Used != k.used {
		t.Errorf("%s: Budgets says %d used, VRAM %d", what, g.Budgets()[0].Used, k.used)
	}
}

// backAndRun moves block 1 back onto d and runs three steps of it: it asks
// the form cache for nothing, charges what it charged placed alone, and its
// first step makes no device buffer (on CUDA one made inside a submission
// deadlocks its goroutine).
func (c *cardNoBlock) backAndRun(t *testing.T, g *GPU, d *devTier) {
	t.Helper()
	asks := d.stats().FormAsks
	if !g.PrepLayer(1, c.p, c.ws[1]) {
		t.Fatalf("block 1 back onto the emptied card: %s", g.Err())
	}
	v := g.VRAM()[0]
	if len(v.Blocks) != 1 || v.Blocks[0] != 1 || v.Kept != 0 {
		t.Fatalf("the report names blocks %v on the card and %d bytes kept, want [1] and 0", v.Blocks, v.Kept)
	}
	if a := d.stats().FormAsks - asks; a != 0 {
		t.Errorf("block 1 moved back asked the device's form cache for %d forms (the last %s): its code was not kept", a, d.stats().AskedLast)
	}
	if v.Used != c.one {
		t.Errorf("block 1 back charges %d, where block 1 placed alone charges %d: the buffers it runs with are not as they were", v.Used, c.one)
	}
	fd := d.dev.(*fakeDev)
	bufs, refills := fd.bufs, d.stats().RefilledAtStep
	x := make([]float32, c.p.NEmbd)
	cs := make([]float32, c.p.NRot)
	for pos := range 3 {
		if !d.Layers(1, 2, pos, 1, x, nn.RopeTables{cs}, nil) {
			t.Fatalf("block 1 back does not run at position %d: %s", pos, d.LastErr)
		}
		if pos == 0 && fd.bufs != bufs {
			t.Errorf("block 1 back made %d device buffers at its first step (%d parts' buffers made again there): what it runs with was not all built when it was placed",
				fd.bufs-bufs, d.stats().RefilledAtStep-refills)
		}
	}
}

// TestACardWithNoBlockGivesItsScratchBack: a card that runs none of a
// model's blocks keeps the scratches its code was formed on, so a block
// moved back lands on them as on a card that never let one go -- and they
// are room any need takes: a budget that does not hold them, a budget
// lowered under them, another model's placement on the card
// (TestAnotherModelTakesAnEmptiedCardsScratch). Taken, the card holds none
// of them, and a block moved back builds them again.
//
// An instance's making composes every block's code on every card
// (ComposeCode), the cards that took no block included, so a block moved
// there later asks the composer for nothing; on a card with no room for one
// block, the scratches that code was formed on were 1.1 GB of a 4 GiB
// laptop card that had 164 MiB free, for a model all of whose blocks ran on
// the CPU.
//
//   - A card whose budget is half the least a block is placed on takes none,
//     keeps every block's code, and charges at most codeOnlyBytes: its
//     budget does not hold the scratches, so they go.
//   - A card emptied of every block keeps them, reports them Kept, and gives
//     none back; block 1 moved back builds none, asks for no form, charges
//     what it charged placed alone, and runs.
//   - The same card, its budget lowered under what it keeps (GPU.SetBudget,
//     how a running model makes room for another), gives them all back;
//     block 1 moved back once the budget returns builds them again, asks for
//     no form, charges the same and runs, its first step making no buffer.
//
// The violations: with nothing given back (giveKept a no-op) the first and
// third arms hold the scratch, 845,700 and 1,568,636 bytes here; with
// the scratches dropped with the last block, the second arm keeps nothing.
func TestACardWithNoBlockGivesItsScratchBack(t *testing.T) {
	c := newCardNoBlock(t)

	t.Run("no room for a block", func(t *testing.T) {
		least := c.least(t)
		budget := least / 2
		t.Logf("the least card a block is placed on is %d bytes (%d with room); this one has %d", least, c.one, budget)
		g, d := c.open(t, budget, nil)
		for li := range c.n {
			if g.PrepLayer(li, c.p, c.ws[li]) {
				t.Fatalf("block %d placed on a card of %d bytes, half the least card a block was placed on (%d)", li, budget, least)
			}
		}
		g.composeCode(c.lis, c.ps)
		for li := range c.n {
			if !g.keeps(li, c.p) {
				t.Errorf("the card holds no code of block %d: %s", li, g.CodeWhy(li))
			}
		}
		holdsNone(t, g, d, "a card with no room for a block, the code composed")
	})

	t.Run("every block moved off and one back", func(t *testing.T) {
		g, d := c.open(t, 1<<34, nil)
		c.emptied(t, g)
		k := keptOf(g, d)
		if k.scratch == 0 || !k.sets || k.kept != k.scratch+k.inst || k.used <= codeOnlyBytes || d.stats().KeptGiven != 0 {
			t.Fatalf("every block released: the card keeps scratch %d (sets %v), parts' buffers %d, reports %d kept of %d used, gave back %d time(s): "+
				"want the scratches kept, reported, and none given back", k.scratch, k.sets, k.inst, k.kept, k.used, d.stats().KeptGiven)
		}
		fd := d.dev.(*fakeDev)
		bufs := fd.bufs
		bs, bbs := setsOf(d)
		c.backAndRun(t, g, d)
		if bs2, bbs2 := setsOf(d); bs2 != bs || len(bbs2) < len(bbs) {
			t.Errorf("block 1 back onto the kept scratches built them again: scratch set %p, then %p; %d widths' sets, then %d", bs, bs2, len(bbs), len(bbs2))
		} else {
			for r, bb := range bbs {
				if bbs2[r] != bb {
					t.Errorf("block 1 back onto the kept scratches built the %d-row set again", r)
				}
			}
		}
		if d.stats().KeptGiven != 0 {
			t.Errorf("the card gave its kept scratches back %d time(s) with no need for the room", d.stats().KeptGiven)
		}
		t.Logf("emptied card keeps %d bytes (%d reported kept); block 1 back made %d buffers, charges %d (%d alone)",
			k.used, k.kept, fd.bufs-bufs, g.VRAM()[0].Used, c.one)
	})

	t.Run("a lowered budget takes them and one back builds them", func(t *testing.T) {
		g, d := c.open(t, 1<<34, nil)
		c.emptied(t, g)
		k := keptOf(g, d)
		if _, err := g.SetBudget(2 * codeOnlyBytes); err != nil {
			t.Fatal(err)
		}
		holdsNone(t, g, d, "the budget lowered under what the emptied card keeps")
		if n := d.stats().KeptGiven; n != 1 {
			t.Errorf("the card gave its kept scratches back %d time(s), want 1", n)
		}
		if _, err := g.SetBudget(1 << 34); err != nil {
			t.Fatal(err)
		}
		c.backAndRun(t, g, d)
		if s := keptOf(g, d).scratch; s == 0 {
			t.Errorf("block 1 back on the card with no scratch built under it")
		}
		t.Logf("emptied card kept %d bytes, gave them back to its lowered budget; block 1 back charges %d (%d alone)",
			k.used, g.VRAM()[0].Used, c.one)
	})
}

// TestAnotherModelTakesAnEmptiedCardsScratch: two models' tiers spend one
// card's pool, as a server's registry hands it. The first holds one block
// there and moves it off, keeping the scratches it ran on; the card's room
// is then exactly what the second model's block charges placed alone and
// what the first holds with nothing kept. The second's block takes the
// first's kept scratches (fromPeers) and is placed, and the first holds
// none of them; once the second's block leaves, the first's block moved
// back builds them again and runs.
//
// The violation, fromPeer passing over an emptied card's scratches as
// main's does, declines the second model's block: the first holds no block
// to page out, only the scratches.
func TestAnotherModelTakesAnEmptiedCardsScratch(t *testing.T) {
	c := newCardNoBlock(t)
	pool := NewPool("card", c.one+codeOnlyBytes)
	ga, da := c.open(t, c.one+codeOnlyBytes, pool)
	if !ga.PrepLayer(1, c.p, c.ws[1]) {
		t.Fatalf("the first model's block 1: %s", ga.Err())
	}
	ga.composeCode(c.lis, c.ps)
	ga.ReleaseLayers(0, c.n)
	k := keptOf(ga, da)
	if k.kept == 0 || len(ga.VRAM()[0].Blocks) != 0 {
		t.Fatalf("the first model's card, its block moved off: %d bytes kept of %d used, blocks %v; want the scratches kept and no block",
			k.kept, k.used, ga.VRAM()[0].Blocks)
	}

	gb, db := c.open(t, c.one+codeOnlyBytes, pool)
	ws := blocks(c.p, c.n)
	if !gb.PrepLayer(1, c.p, ws[1]) {
		t.Fatalf("the second model's block 1 on a card whose room the first model's kept scratches hold (%d of them, %d of %d used in the pool): %s",
			k.kept, pool.Used(), pool.Limit(), gb.Err())
	}
	holdsNone(t, ga, da, "the first model's emptied card, after the second's placement")
	if n := da.stats().KeptGiven; n != 1 {
		t.Errorf("the first model's card gave its kept scratches back %d time(s), want 1", n)
	}
	x := make([]float32, c.p.NEmbd)
	cs := make([]float32, c.p.NRot)
	if !db.Layers(1, 2, 0, 1, x, nn.RopeTables{cs}, nil) {
		t.Fatalf("the second model's block does not run: %s", db.LastErr)
	}
	t.Logf("the second model's block charges %d of the %d-byte pool beside the first's %d (it kept %d)",
		gb.VRAM()[0].Used, pool.Limit(), ga.VRAM()[0].Used, k.kept)

	gb.ReleaseLayers(0, c.n)
	gb.Close()
	c.backAndRun(t, ga, da)
}
