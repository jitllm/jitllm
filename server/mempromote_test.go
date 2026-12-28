package server

import (
	"path"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestAPromotionLandsInOneGrowth is one call of the policy's promotion on a
// real card, CUDA and Vulkan, for an attention model and for a hybrid most
// of whose blocks keep no history. A model loaded while another program
// holds all but a little of the card runs its blocks on the CPU, and the
// program frees 2.5 GiB; the promotion, given the card's room, lands every
// block and the projection, which the load placed no block to offer it
// beside, in one growth of the model's budget. The placement takes the
// composer's buffers for the widest step beside the blocks -- the hybrid's
// are past its blocks, their history and an eighth -- and the policy then
// trims the growth to what the placement took, with the landed blocks'
// history at histPositions and an eighth of the placement's charge to
// spare: the budget keeps no more. The promotion is logged as going to the
// card, by its backend and ordinal where the load chose it (auto).
//
// VIOLATION SIGNATURE. A growth of the estimate (want) leaves the hybrid's
// last blocks off and grows again: "2 growths". Without the trim the budget
// keeps the card's room: "the budget keeps N MiB past what the placement
// took". Without OfferHead in placeOwed every block lands and the
// projection stays on the CPU. A promotion logged by the card's Name alone
// goes to "" on an auto load.
func TestAPromotionLandsInOneGrowth(t *testing.T) {
	for _, m := range []string{"Qwen3-0.6B-Q8_0.jlm", "lfm2/LFM2-350M-Q4_K_M.jlm"} {
		for _, def := range []string{"cuda:0", "vulkan:0"} {
			api, _, _ := strings.Cut(def, ":")
			t.Run(path.Base(m)+"/"+api, func(t *testing.T) { promoteOnce(t, testdevices.Like(t, def), m) })
		}
	}
}

func promoteOnce(t *testing.T, spec, name string) {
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
		t.Fatalf("%d of %d blocks on a card with %d MiB free at the load (%s): the gate needs them on the CPU", instBlocks(lm), nl, leave>>20, why(lm))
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
	need, _, _ := want(lm, lm.gpuTier())
	r0 := lm.gpuTier().Rooms()[0]
	p.mu.Lock()
	p.promote(e, e.Models(), d)
	p.mu.Unlock()
	n, grows := instBlocks(lm), p.Grows.Load()
	head := headOn(lm)
	r := lm.gpuTier().Rooms()[0]
	var perTok int
	lm.inst.With(func(in *engine.Instance) { perTok = in.KVBytesPerToken() })
	keep := uint64(perTok)*histPositions*uint64(nl-was)/uint64(nl) + sat(r.Used, r0.Used)/8
	t.Logf("%s, %s: %d of %d blocks on the card at the load; the estimate %d MiB; one promotion with %d MiB of room: %d blocks on the card, the projection on it %v, %d growths, %d MiB trimmed; %s; the history's room and an eighth %d MiB",
		spec, name, was, nl, need>>20, d.Room()>>20, n, head, grows, p.Trimmed.Load()>>20, eagerBudget(lm), keep>>20)
	if n != nl || !head {
		t.Fatalf("one promotion with %d MiB of room left %d of %d blocks off, the projection on the card %v: %s; the tier: %s", d.Room()>>20, nl-n, nl, head, eagerBudget(lm), lm.gpuTier().Err())
	}
	if grows != 1 {
		t.Fatalf("the promotion made %d growths of the model's budget, want one", grows)
	}
	if past := sat(r.Limit, r.Used); past > keep+memBand {
		t.Fatalf("the budget keeps %d MiB past what the placement took, want at most the history's room and an eighth (%d MiB) and a band", past>>20, keep>>20)
	}
	var to []string
	for _, m := range e.OrchMoves() {
		if m.Why == whyMemory {
			to = append(to, m.To)
		}
	}
	if len(to) != 1 || to[0] == "" || to[0] != d.called() {
		t.Fatalf("the promotion logged its moves to %q, want one to %q (the card %q, %q)", to, d.called(), d.Name, d.Ref)
	}
	st := lm.gpuTier().DevStats()[0]
	t.Logf("the card's ledger: used %d MiB; scratch %d, composed %d (arena %d), head %d, per-row logits %d, KV pool %d (%d held)",
		st.BudgetUsed>>20, st.ScratchBytes>>20, st.ComposedBytes>>20, st.ComposedArena>>20, st.HeadBytes>>20, st.RowLogitsBytes>>20, st.KVPoolBytes>>20, st.KVBytes>>20)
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

// TestAModelLoadedOnAFullCardTakesItWhenFreed: a load that finds no room for
// a context on its card -- another program holds all but a few MiB of it --
// runs on the CPU with no card the watch can read, and says the card was
// full (LoadedModel.noRoom, gpu.ErrNoRoom). A call of the policy while the
// card is still full opens nothing, and returns while its try of the card
// is still opening: the watch, and an unload waiting for the policy, wait
// for no open. Once the program frees 2.5 GiB, a call's try opens the card
// the load could not and places every block there with the projection, which the open's attach placed no block to offer it beside
// (engine.Instance.OfferHead), and a generate runs on it. auto opens every
// card of its backend, so the gate needs JITLLM_TEST_DEVICES to name the one
// it fills.
//
// VIOLATION SIGNATURE. Without reopen a call with the card full asks for no
// call after it, and the model stays on the CPU with no card. A try run on
// the call's own goroutine: "the call returned with no try opening". Without
// OfferHead in placeOwed the blocks land and the projection stays on the CPU
// ("the projection on it false").
func TestAModelLoadedOnAFullCardTakesItWhenFreed(t *testing.T) {
	for _, def := range []string{"cuda:0", "vulkan:0"} {
		api, _, _ := strings.Cut(def, ":")
		t.Run(api, func(t *testing.T) { reopenOnce(t, testdevices.Like(t, def)) })
	}
}

func reopenOnce(t *testing.T, spec string) {
	if !testdevices.Selected() {
		t.Skip("auto opens every card of its backend: JITLLM_TEST_DEVICES names the one this gate fills")
	}
	other := otherProgram(t, spec)
	defer other.Close()
	h := &holding{d: other}
	defer h.release(1 << 62)
	const leave = 32 << 20
	for h.free() > leave+256<<20 && h.take(256<<20) {
	}
	if f := h.free(); f > leave {
		h.take(f - leave)
	}
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoMemoryWatch: true}))
	defer e.Close()
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m"})
	if err != nil {
		t.Fatal(err)
	}
	if g := lm.gpuTier(); g != nil {
		t.Skipf("%s opened with %d MiB free and %d of %d blocks on it: its driver needs no room for a context, and the case is the promotion's (TestAPromotionLandsInOneGrowth)",
			spec, h.free()>>20, instBlocks(lm), lm.m.Cfg.NLayer)
	}
	if text, full := lm.whyNoDevice(); !full {
		t.Fatalf("the load found no device on %s with %d MiB free and does not say the card was full: %q", spec, h.free()>>20, text)
	}
	ids := lm.m.Vocab.EncodeSpecial("Once upon a time", true)
	o := GenerateOptions{ModelID: "m", Prompt: idsPrompt(ids), MaxTokens: 4, IgnoreEOS: true}
	generate(t, e, o)
	full := &DefaultMemoryPolicy{}
	start := time.Now()
	if again := full.Settle(e, MemoryChange{}); again != reopenEvery {
		t.Fatalf("a call with the card full asked again in %v, want %v", again, reopenEvery)
	}
	call := time.Since(start)
	full.mu.Lock()
	opening := full.trying[lm]
	full.mu.Unlock()
	e.tries.Wait()
	tried := time.Since(start)
	if !opening {
		t.Fatalf("the call returned with no try opening the card: it took %v, the try %v", call, tried)
	}
	full.Settle(e, MemoryChange{})
	if lm.gpuTier() != nil || full.Reopens.Load() != 0 {
		t.Fatalf("the policy opened a card with %d MiB free", h.free()>>20)
	}
	h.release(eagerFreed)
	p := &DefaultMemoryPolicy{}
	start = time.Now()
	p.Settle(e, MemoryChange{})
	e.tries.Wait()
	opened := time.Since(start)
	nl, n := lm.m.Cfg.NLayer, instBlocks(lm)
	text, _ := lm.whyNoDevice()
	head := headOn(lm)
	t.Logf("%s: the load found the card full; a call then returned in %v, its try opened nothing in %v; after %d MiB freed, a try opened it (%d reopen) and placed %d of %d blocks in %v, the projection on the card %v; %s",
		spec, call.Round(time.Millisecond), tried.Round(time.Millisecond), eagerFreed>>20, p.Reopens.Load(), n, nl, opened.Round(time.Millisecond), head, eagerBudget(lm))
	if lm.gpuTier() == nil || p.Reopens.Load() != 1 || n != nl || !head || text != "" {
		t.Fatalf("after %d MiB freed: tier %v, %d reopen(s), %d of %d blocks on the card, the projection on it %v, no device %q", eagerFreed>>20, lm.gpuTier() != nil, p.Reopens.Load(), n, nl, head, text)
	}
	generate(t, e, o)
}

// why is the text of why lm runs with no device.
func why(lm *LoadedModel) string {
	text, _ := lm.whyNoDevice()
	return text
}

// TestAFullCardReachedThroughVulkanMovesToCUDA: an auto load on a card
// another program holds all but a few MiB of, where CUDA's driver refuses a
// context for memory and Vulkan opens the same card with 2 MiB, runs on a
// Vulkan tier that says CUDA was passed over (gpu.GPU.PassedForRoom). Once
// the program frees 2.5 GiB, a call of the policy with the card's reading
// opens the load's devices again on a try of its own: CUDA opens, its tier
// replaces the Vulkan one with every block and its history coming home
// first, and the blocks and the projection land on the CUDA card, measured
// as a promotion; a generate runs on it. JITLLM_TEST_DEVICES names the card
// under both backends (cuda:N,vulkan:M, the same card).
//
// VIOLATION SIGNATURE. A tier that passed CUDA over is never opened again:
// the promotion lands the blocks on Vulkan, "the model's tier is vulkan".
func TestAFullCardReachedThroughVulkanMovesToCUDA(t *testing.T) {
	if !testdevices.Selected() {
		t.Skip("JITLLM_TEST_DEVICES names the card under CUDA and Vulkan")
	}
	cu, vk := testdevices.Like(t, "cuda:0"), testdevices.Like(t, "vulkan:0")
	other := otherProgram(t, cu)
	defer other.Close()
	v := otherProgram(t, vk)
	same := backend.IdentityOf(v).Same(backend.IdentityOf(other))
	v.Close()
	if !same {
		t.Skipf("%s and %s are two cards: the gate needs one card under both backends", cu, vk)
	}
	h := &holding{d: other}
	defer h.release(1 << 62)
	const leave = 32 << 20
	for h.free() > leave+256<<20 && h.take(256<<20) {
	}
	if f := h.free(); f > leave {
		h.take(f - leave)
	}
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoMemoryWatch: true}))
	defer e.Close()
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m"})
	if err != nil {
		t.Fatal(err)
	}
	g := lm.gpuTier()
	if g == nil || g.PassedForRoom() == nil || !strings.HasPrefix(refsOf(g)[0], "vulkan") {
		t.Skipf("with %d MiB of the card free the load opened %v (CUDA passed over: %v): the case is the reopen's or the promotion's", h.free()>>20, refsOf(g), g != nil && g.PassedForRoom() != nil)
	}
	ids := lm.m.Vocab.EncodeSpecial("Once upon a time", true)
	o := GenerateOptions{ModelID: "m", Prompt: idsPrompt(ids), MaxTokens: 4, IgnoreEOS: true}
	generate(t, e, o)
	h.release(eagerFreed)
	c := e.memRead()
	for i := range c.Cards {
		c.Cards[i].Stable = c.Cards[i].Free + c.Cards[i].Held
	}
	p := &DefaultMemoryPolicy{}
	start := time.Now()
	p.Settle(e, c)
	e.tries.Wait()
	took := time.Since(start)
	nl, n := lm.m.Cfg.NLayer, instBlocks(lm)
	now := lm.gpuTier()
	t.Logf("the load opened %v with %d MiB free, CUDA passed over; after %d MiB freed a call's try opened %v in %v (%d swap): %d of %d blocks on it, the projection on it %v; %s",
		refsOf(g), leave>>20, eagerFreed>>20, refsOf(now), took.Round(time.Millisecond), p.Swaps.Load(), n, nl, headOn(lm), eagerBudget(lm))
	if now == nil || !strings.HasPrefix(refsOf(now)[0], "cuda") {
		t.Fatalf("the model's tier is %v once the card has room, want the CUDA device the load passed over", refsOf(now))
	}
	if p.Swaps.Load() != 1 || n != nl || !headOn(lm) {
		t.Fatalf("on CUDA: %d swap(s), %d of %d blocks on the card, the projection on it %v: %s; the tier: %s", p.Swaps.Load(), n, nl, headOn(lm), eagerBudget(lm), now.Err())
	}
	generate(t, e, o)
}

// refsOf is the devices tier g holds, none for no tier.
func refsOf(g *gpu.GPU) []string {
	if g == nil {
		return nil
	}
	return tierNames(g)
}
