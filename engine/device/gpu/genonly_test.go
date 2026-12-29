package gpu

import (
	"strings"
	"testing"
)

// TestABlockHeldForGenerationTakesNoPrompt: on a card with no room for a
// prompt chunk's scratch beside a block (Config.NoPromptWidth), the block
// is declined to an instance that prefills, by name and counted at each of
// the offer's passes (Stats.PromptRoomDeclines), and placed for one served for generation
// alone (nn.LayerPlan.NoPrompts), the card's prompts not taken a row a call
// for it (GPU.ChunkRows). An instance that prefills offering the block the
// card holds for generation is declined while no prompt chunk fits, and
// given it once one does.
//
// The violations: the tier reading no NoPrompts declines the block for
// generation; promptOneRow counting it takes every prompt a row a call; the
// shared block given to an instance that prefills with no room is placed.
func TestABlockHeldForGenerationTakesNoPrompt(t *testing.T) {
	p := statedPlan()
	ws := blocks(p, 2)
	g, err := New([]Slot{{Dev: &fakeDev{name: "card", api: "ptx"}, Bytes: 1 << 34}},
		WithDeviceTune(TuneOff), WithConfig(func(c *Config) { c.StepRows, c.NoPromptWidth = 512, true }))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(g.Close)
	d := g.devs[0]

	if g.PrepLayer(1, p, ws[1]) {
		t.Fatalf("block 1 placed for an instance that prefills with no prompt chunk's scratch beside it")
	}
	n1, why := d.stats().PromptRoomDeclines, g.Err()
	if n1 == 0 || !strings.Contains(why, "leaves no prompt chunk's scratch room beside it") {
		t.Fatalf("the decline counted %d time(s) and named %q", n1, why)
	}

	gp := *p
	gp.NoPrompts = true
	if !g.PrepLayer(1, &gp, ws[1]) {
		t.Fatalf("block 1 for an instance served for generation alone: %s", g.Err())
	}
	if r := g.ChunkRows(); r == 1 {
		t.Errorf("block 1 held for generation, and the card takes every prompt a row a call")
	}

	if g.PrepLayer(1, p, ws[1]) {
		t.Errorf("block 1, held for generation, given to an instance that prefills with no prompt chunk's scratch beside it")
	} else if n := d.stats().PromptRoomDeclines; n <= n1 {
		t.Errorf("the second decline not counted: %d in all, %d at the first", n, n1)
	}

	g.NoPromptWidth = false
	if !g.PrepLayer(1, p, ws[1]) {
		t.Fatalf("block 1, held for generation, not given to an instance that prefills once a prompt chunk fits: %s", g.Err())
	}
	d.mu.Lock()
	held := d.layers[1].noPrompts
	d.mu.Unlock()
	if held {
		t.Errorf("block 1 given to an instance that prefills, and still marked held for generation alone")
	}
	t.Logf("declined to the prefill, held for generation at chunk rows %d, given to the prefill once a chunk fits; %d declines", g.ChunkRows(), d.stats().PromptRoomDeclines)
}
