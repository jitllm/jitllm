package server

import (
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestAShortGrowthIsGrownAgain is a promotion whose estimate falls short, on
// a real card, CUDA and Vulkan. A model loaded while another program holds
// all but a little of the card runs its blocks on the CPU, and the program
// frees 2.5 GiB. The card's budget is grown by the blocks' bytes alone and
// the blocks are offered, as a promotion whose estimate (want) missed the
// composer's buffers for the widest step would offer them: the tier declines
// some. The policy's offer, given the card's room, then lands every block in
// its one call.
//
// VIOLATION SIGNATURE. A single growth per offer (offerTries 1) leaves the
// declined blocks off with the room to spare.
func TestAShortGrowthIsGrownAgain(t *testing.T) {
	for _, def := range []string{"cuda:0", "vulkan:0"} {
		api, _, _ := strings.Cut(def, ":")
		t.Run(api, func(t *testing.T) { growShort(t, testdevices.Like(t, def)) })
	}
}

func growShort(t *testing.T, spec string) {
	other := otherProgram(t, spec)
	defer other.Close()
	h := &holding{d: other}
	defer h.release(1 << 62)
	const leave = 400 << 20
	for h.free() > leave+256<<20 && h.take(256<<20) {
	}
	if f := h.free(); f > leave {
		h.take(f - leave)
	}
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoMemoryWatch: true}))
	defer e.Close()
	devs := []string{spec, nn.CPU}
	if testdevices.Selected() {
		devs = []string{"auto"}
	}
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m", DeviceIDs: devs})
	if err != nil {
		t.Fatalf("loading onto %v with %d MiB of the card free: %v", devs, h.free()>>20, err)
	}
	nl := lm.m.Cfg.NLayer
	if lm.gpuTier() == nil || instBlocks(lm) > nl/4 {
		t.Fatalf("%d of %d blocks on a card with %d MiB free at the load (%s): the gate needs them on the CPU", instBlocks(lm), nl, leave>>20, lm.noDevice)
	}
	h.release(eagerFreed)
	read := func() MemoryDevice {
		c := e.memRead()
		if len(c.Cards) != 1 {
			t.Fatalf("the watch read %d cards, want the one", len(c.Cards))
		}
		d := c.Cards[0]
		d.Stable = d.Free + d.Held
		return d
	}
	d := read()
	g, i := cardOf(lm, d.Key)
	p := &DefaultMemoryPolicy{}
	p.Settle(e, MemoryChange{})
	p.mu.Lock()
	defer p.mu.Unlock()

	_, off := want(lm, g)
	var blocks uint64
	for _, li := range off {
		b, _ := lm.m.BlockBytes(li)
		blocks += b
	}
	r := g.Rooms()[i]
	short := sat(r.Used+blocks, r.Limit)
	g.Grow(i, short)
	p.grown[growKey{lm, d.Key}] += short
	e.placeOwed(lm, nl)
	was := instBlocks(lm)
	t.Logf("%s: grown by the blocks' bytes, %d MiB: %d of %d blocks on the card; %s; the tier: %s", spec, short>>20, was, nl, eagerBudget(lm), g.Err())
	if was == nl {
		t.Fatalf("the blocks' bytes alone placed every block: the gate needs a growth short of the composer's buffers")
	}

	d = read()
	pg := &pendingGrow{card: d, was: was, at: markOf(lm), start: time.Now()}
	lm.inst.With(func(in *engine.Instance) {
		for li, at := range in.Locations() {
			if at == nn.CPU {
				pg.off = append(pg.off, li)
			}
		}
	})
	room := d.Room()
	grew := p.offer(e, lm, g, i, pg, room)
	if n := instBlocks(lm); n != nl {
		t.Fatalf("an offer with %d MiB of room grew %d MiB and left %d of %d blocks off: %s; the tier: %s", room>>20, grew>>20, nl-n, nl, eagerBudget(lm), g.Err())
	}
	t.Logf("the offer, %d MiB of room: grew %d MiB, every block on the card; %s", room>>20, grew>>20, eagerBudget(lm))
}
