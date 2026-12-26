package server

import (
	"path"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestAPromotionGrowsUntilItsBlocksLand is one call of the policy's
// promotion on a real card, CUDA and Vulkan, for an attention model and for
// a hybrid most of whose blocks keep no history. A model loaded while
// another program holds all but a little of the card runs its blocks on the
// CPU, and the program frees 2.5 GiB; the promotion, given the card's room,
// lands every block. Its estimate (want) is the blocks, their history at
// histPositions and an eighth. The composer's buffers for the widest step
// are not in it: the attention model's history covers them, and the
// hybrid's does not, so its offer grows again (Regrows).
//
// VIOLATION SIGNATURE. A single growth per offer (offerTries 1) leaves the
// hybrid's last blocks off with the room to spare.
func TestAPromotionGrowsUntilItsBlocksLand(t *testing.T) {
	for _, m := range []struct {
		name  string
		short bool
	}{{"Qwen3-0.6B-Q8_0.jlm", false}, {"lfm2/LFM2-350M-Q4_K_M.jlm", true}} {
		for _, def := range []string{"cuda:0", "vulkan:0"} {
			api, _, _ := strings.Cut(def, ":")
			t.Run(path.Base(m.name)+"/"+api, func(t *testing.T) { promoteOnce(t, testdevices.Like(t, def), m.name, m.short) })
		}
	}
}

func promoteOnce(t *testing.T, spec, name string, short bool) {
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
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, name), ModelID: "m", DeviceIDs: devs})
	if err != nil {
		t.Fatalf("loading onto %v with %d MiB of the card free: %v", devs, h.free()>>20, err)
	}
	nl := lm.m.Cfg.NLayer
	if lm.gpuTier() == nil || instBlocks(lm) > nl/4 {
		t.Fatalf("%d of %d blocks on a card with %d MiB free at the load (%s): the gate needs them on the CPU", instBlocks(lm), nl, leave>>20, lm.noDevice)
	}
	was := instBlocks(lm)
	h.release(eagerFreed)
	c := e.memRead()
	if len(c.Cards) != 1 {
		t.Fatalf("the watch read %d cards, want the one", len(c.Cards))
	}
	d := c.Cards[0]
	d.Stable = d.Free + d.Held
	p := &DefaultMemoryPolicy{}
	p.Settle(e, MemoryChange{})
	need, _ := want(lm, lm.gpuTier())
	p.mu.Lock()
	p.promote(e, e.Models(), d)
	p.mu.Unlock()
	n, regrows := instBlocks(lm), p.Regrows.Load()
	t.Logf("%s, %s: %d of %d blocks on the card at the load; the estimate %d MiB; one promotion with %d MiB of room: %d blocks on the card, %d growths past the first; %s",
		spec, name, was, nl, need>>20, d.Room()>>20, n, regrows, eagerBudget(lm))
	if n != nl {
		t.Fatalf("one promotion with %d MiB of room left %d of %d blocks off: %s; the tier: %s", d.Room()>>20, nl-n, nl, eagerBudget(lm), lm.gpuTier().Err())
	}
	if short && regrows == 0 {
		t.Fatalf("the estimate covered every block: the gate needs one that falls short of the composer's buffers")
	}
}

// TestAStatedCardBudgetIsNotGrown: a load that states its card's budget
// (`=MAX`) keeps that figure. The blocks past it run on the CPU with the rest
// of the card free, and the policy's promotion leaves them there and the
// budget where the load put it.
//
// VIOLATION SIGNATURE. Without the Stated check in promote the budget grows
// past the figure and the blocks land on the card.
func TestAStatedCardBudgetIsNotGrown(t *testing.T) {
	for _, def := range []string{"cuda:0", "vulkan:0"} {
		api, _, _ := strings.Cut(def, ":")
		t.Run(api, func(t *testing.T) {
			spec := testdevices.Like(t, def) + "=" + strconv.FormatUint(512<<20, 10)
			e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoMemoryWatch: true}))
			defer e.Close()
			lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m", DeviceIDs: []string{spec, nn.CPU}})
			if err != nil {
				t.Fatal(err)
			}
			g, nl, was := lm.gpuTier(), lm.m.Cfg.NLayer, instBlocks(lm)
			if g == nil || was == nl {
				t.Fatalf("%d of %d blocks on the card under %s: the gate needs blocks the figure leaves on the CPU", was, nl, spec)
			}
			r0 := g.Rooms()[0]
			if !r0.Stated {
				t.Fatalf("the card's room under %s does not say the load stated its budget", spec)
			}
			c := e.memRead()
			if len(c.Cards) != 1 {
				t.Fatalf("the watch read %d cards, want the one", len(c.Cards))
			}
			d := c.Cards[0]
			d.Stable = d.Free + d.Held
			if d.Room() < 1<<30 {
				t.Fatalf("the card has %d MiB of room: the gate needs room a promotion would spend", d.Room()>>20)
			}
			p := &DefaultMemoryPolicy{}
			p.Settle(e, MemoryChange{})
			p.mu.Lock()
			p.promote(e, e.Models(), d)
			p.mu.Unlock()
			n, r := instBlocks(lm), g.Rooms()[0]
			t.Logf("%s: %d of %d blocks on the card at the load and %d after a promotion with %d MiB of room; budget %d MiB, was %d",
				spec, was, nl, n, d.Room()>>20, r.Limit>>20, r0.Limit>>20)
			if n != was || r.Limit != r0.Limit || p.Promotions.Load() != 0 {
				t.Fatalf("a promotion moved a stated budget from %d to %d MiB and the card's blocks from %d to %d", r0.Limit>>20, r.Limit>>20, was, n)
			}
		})
	}
}
