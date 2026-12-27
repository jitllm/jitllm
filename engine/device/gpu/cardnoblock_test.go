package gpu

import (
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
// none of its blocks and no head: the rotary marks arena the kept tables
// read (growMarks' first size) and the every-row word the parts bind.
const codeOnlyBytes = 4*1024 + 4

// TestACardWithNoBlockHoldsNoBuffers: a card that runs none of a model's
// blocks holds none of the buffers they run with. An instance's making
// composes every block's code on every card (ComposeCode), the cards that
// took no block included, so a block moved there later asks the composer for
// nothing; the scratches that code was formed on are buffers, and on a card
// with no room for one block they were the card's memory spent on blocks it
// does not run -- 1.1 GB of a 4 GiB laptop card that had 164 MiB free, for
// a model all of whose blocks ran on the CPU.
//
//   - A card whose budget is below one block takes none, keeps every block's
//     code, and charges at most codeOnlyBytes: no scratch, no part's buffer,
//     no per-row logits of the server's ragged step.
//   - A card that held every block and gave every one back charges the same,
//     keeping the code; a block moved back onto it lands, builds the
//     scratches again, asks the composer for nothing, charges what it did the
//     first time, and runs, its first step making no device buffer.
//
// Against the scratches kept (dropIfEmpty and composeCodes as they were),
// both arms charge the scratch: 1,576,836 and 1,568,636 bytes here.
func TestACardWithNoBlockHoldsNoBuffers(t *testing.T) {
	const n = 4
	p := statedPlan()
	ws := blocks(p, n)
	lis := make([]int, n)
	ps := make([]*nn.LayerPlan, n)
	for i := range n {
		lis[i], ps[i] = i, p
	}
	// The server states its ragged step: the card reserves its rows' head
	// beside the blocks it places.
	steps := WithConfig(func(c *Config) { c.StepRows = 512 })
	open := func(t *testing.T, budget uint64) (*GPU, *devTier) {
		t.Helper()
		g, err := New([]Slot{{Dev: &fakeDev{name: "card", api: "ptx"}, Bytes: budget}}, WithDeviceTune(TuneOff), steps)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		t.Cleanup(g.Close)
		return g, g.devs[0]
	}
	empty := func(t *testing.T, g *GPU, d *devTier, what string) {
		t.Helper()
		v := g.VRAM()[0]
		if placed := g.Placed()[0]; placed != 0 || len(v.Blocks) != 0 || v.Head {
			t.Fatalf("%s: %d block(s) placed, the report's %v, head %v", what, placed, v.Blocks, v.Head)
		}
		d.mu.Lock()
		scratch, inst, sets := d.scratch, d.instBytes, d.bs != nil || len(d.bbs) != 0
		d.mu.Unlock()
		if v.Used > codeOnlyBytes || scratch != 0 || inst != 0 || sets {
			t.Errorf("%s: the card charges %d bytes with no block and no head (at most %d): scratch %d, parts' buffers %d, scratch sets held %v",
				what, v.Used, codeOnlyBytes, scratch, inst, sets)
			for _, l := range v.Charged {
				if l.Bytes > 0 {
					t.Logf("    %-45s %d", l.Name, l.Bytes)
				}
			}
			if fd, ok := d.dev.(*fakeDev); ok {
				for _, b := range fd.liveBufs {
					t.Logf("    live %d bytes from %s", b.n, b.site)
				}
			}
		}
		if g.Budgets()[0].Used != v.Used {
			t.Errorf("%s: Budgets says %d used, VRAM %d", what, g.Budgets()[0].Used, v.Used)
		}
		for li := range n {
			if !g.keeps(li, p) {
				t.Errorf("%s: the card holds no code of block %d: %s", what, li, g.CodeWhy(li))
			}
		}
	}

	// A card with room: every block placed and the code composed, which
	// prices one block and the card's first charge.
	g, d := open(t, 1<<34)
	for li := range n {
		if !g.PrepLayer(li, p, ws[li]) {
			t.Fatalf("PrepLayer(%d): %s", li, g.Err())
		}
	}
	g.composeCode(lis, ps)
	var one uint64
	{
		g1, _ := open(t, 1<<34)
		if !g1.PrepLayer(1, p, ws[1]) {
			t.Fatalf("PrepLayer(1) alone: %s", g1.Err())
		}
		g1.composeCode(lis, ps)
		one = g1.VRAM()[0].Used
	}

	t.Run("no room for a block", func(t *testing.T) {
		budget := one / 8
		g, d := open(t, budget)
		for li := range n {
			if g.PrepLayer(li, p, ws[li]) {
				t.Fatalf("block %d placed on a card of %d bytes, where one block and its buffers charge %d", li, budget, one)
			}
		}
		g.composeCode(lis, ps)
		empty(t, g, d, "a card with no room for a block, the code composed")
	})

	t.Run("every block moved off and one back", func(t *testing.T) {
		g.ReleaseLayers(0, n)
		empty(t, g, d, "every block released")
		asks := d.stats().FormAsks
		if !g.PrepLayer(1, p, ws[1]) {
			t.Fatalf("block 1 back onto the emptied card: %s", g.Err())
		}
		v := g.VRAM()[0]
		if len(v.Blocks) != 1 || v.Blocks[0] != 1 {
			t.Fatalf("the report names blocks %v on the card, want [1]", v.Blocks)
		}
		if a := d.stats().FormAsks - asks; a != 0 {
			t.Errorf("block 1 moved back asked the device's form cache for %d forms (the last %s): its code was not kept", a, d.stats().AskedLast)
		}
		if v.Used != one {
			t.Errorf("block 1 back charges %d, where block 1 placed alone charges %d: the buffers it runs with did not come back as they were", v.Used, one)
		}
		d.mu.Lock()
		scratch := d.scratch
		d.mu.Unlock()
		if scratch == 0 {
			t.Errorf("block 1 back on the card with no scratch built under it")
		}
		// Its first step runs on what the placement built: a buffer made
		// there is the rebuild met by the step it was moved back for.
		fd := d.dev.(*fakeDev)
		bufs, refills := fd.bufs, d.stats().RefilledAtStep
		x := make([]float32, p.NEmbd)
		cs := make([]float32, p.NRot)
		for pos := range 3 {
			if !d.Layers(1, 2, pos, 1, x, nn.RopeTables{cs}, nil) {
				t.Fatalf("block 1 back does not run at position %d: %s", pos, d.LastErr)
			}
			if pos == 0 && fd.bufs != bufs {
				t.Errorf("block 1 back made %d device buffers at its first step (%d parts' buffers made again there): what it runs with was not all built when it was placed",
					fd.bufs-bufs, d.stats().RefilledAtStep-refills)
			}
		}
		t.Logf("card with every block: code kept, %d bytes with none, %d with block 1 back (%d alone)", codeOnlyBytes, v.Used, one)
	})
}
