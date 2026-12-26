package server

import (
	"path"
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
