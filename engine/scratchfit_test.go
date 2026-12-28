package engine

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// ballast fills a card from a second context until free bytes remain, so a
// tier opened beside it sees a card the size the gate asks for: a budget
// alone is the tier's arithmetic, and the failure these gates exist for is the
// driver's out-of-memory. It returns the release.
type ballast struct {
	dev  backend.Device
	bufs []backend.Buf
}

// openBallast opens the card spec names in a context of its own, or skips: a
// unified-memory device has no card to fill.
func openBallast(t *testing.T, spec string) *ballast {
	t.Helper()
	var d backend.Device
	var err error
	switch api, sel, _ := strings.Cut(spec, ":"); api {
	case "cuda":
		ord, aerr := strconv.Atoi(sel)
		if aerr != nil {
			t.Fatalf("spec %q: %v", spec, aerr)
		}
		d, err = backend.OpenCUDAWith(ord, backend.Opts{Admit: testdevices.Admit()})
	case "vulkan":
		d, err = backend.OpenVulkanWith(sel, backend.Opts{Admit: testdevices.Admit()})
	default:
		t.Skipf("%s: a unified-memory device has no card to fill -- this gate proved nothing here", spec)
	}
	if err != nil || d == nil {
		noDevice(t, spec, err)
	}
	if u, ok := d.(backend.Unified); ok && u.UnifiedMemory() {
		d.Close()
		t.Skipf("%s shares the host's memory: no card to fill -- this gate proved nothing here", spec)
	}
	b := &ballast{dev: d}
	t.Cleanup(b.close)
	return b
}

// fill allocates until free bytes of the card remain, or until the card
// gives no more.
//
// The free figure is the driver's, and on a card the desktop shares it is
// more than the driver will hand out: a 4 GB card driving a display reported
// 130 MiB free and refused 60 MiB of it. A refused piece is halved, down to a
// MiB; a card that refuses even that is as full as a card gets, which is fuller
// than the gate asks for.
func (b *ballast) fill(t *testing.T, free uint64) {
	t.Helper()
	piece := uint64(256 << 20)
	for {
		now, _, err := b.dev.Mem()
		if err != nil {
			t.Fatalf("Mem: %v", err)
		}
		if now <= free {
			return
		}
		n := min(now-free, piece)
		buf, err := b.dev.Alloc(int(n))
		if err != nil {
			if piece = n / 2; piece < 1<<20 {
				t.Logf("the card refused %d bytes with %d reported free: full", n, now)
				return
			}
			continue
		}
		b.bufs = append(b.bufs, buf)
	}
}

func (b *ballast) empty() {
	for _, buf := range b.bufs {
		buf.Free()
	}
	b.bufs = nil
}

func (b *ballast) close() {
	b.empty()
	b.dev.Close()
}

// fitModel opens the gate's model, or skips naming why.
func fitModel(t *testing.T) (*model.Model, []Option) {
	t.Helper()
	const name = "Llama-3.2-1B-Instruct-Q4_K_M"
	p := testmodels.Path(name + ".jlm")
	if src := testmodels.Path(name + ".gguf"); fileExists(src) {
		p = jlmOf(t, src)
	}
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	instOpts := []Option{WithKVF16(false)}
	m, err := model.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m, instOpts
}

// fitTier opens spec with cfg at a budget of limit bytes (0: the card's own).
func fitTier(t *testing.T, spec string, limit uint64, cfg func(*gpu.Config)) *gpu.GPU {
	t.Helper()
	if limit > 0 {
		spec = fmt.Sprintf("%s=%d", spec, limit)
	}
	g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithConfig(cfg))
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	return g
}

// isOOM reports a driver's out-of-memory, in CUDA's or Vulkan's words.
func isOOM(s string) bool {
	s = strings.ToLower(s)
	// VkResult -2 is VK_ERROR_OUT_OF_DEVICE_MEMORY, which the Vulkan
	// backend reports by number.
	return strings.Contains(s, "out of memory") || strings.Contains(s, "out_of_memory") ||
		strings.Contains(s, "out_of_device_memory") || strings.Contains(s, "vkresult -2")
}

// slack is what a full card has left past its budget in these gates: less than
// any batched scratch, so a scratch the budget did not hold is the driver's
// out-of-memory.
const slack = 64 << 20

// TestAPromptFitsBesideAFullCard: a card that holds the whole model and not
// the prompt's scratch, filled to that by a second context, runs a 700-token
// prompt's 512-row chunk as one batched submission -- the reservation charged
// the scratch at placement, so the blocks left it room and fewer of them were
// placed. The violation is the same card without the reservation: the whole
// model goes on, the chunk's scratch is asked of a card with 64 MiB left,
// the driver says out of memory, and the chunk goes in pieces. That is
// a gemma-2-2b on a 4 GB card, built on purpose.
func TestAPromptFitsBesideAFullCard(t *testing.T) {
	m, openOpts := fitModel(t)
	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) { promptFits(t, m, spec, openOpts...) })
	}
}

func promptFits(t *testing.T, m *model.Model, spec string, io ...Option) {
	b := openBallast(t, spec)
	text := strings.Repeat("The river rose every spring until the bridges were islands, "+
		"and the clerk counted barrels of salt on the upper floor. ", 40)
	ids := m.Vocab.Encode(text, true)[:700]
	// Sizing: the whole model on the open card, with and without the
	// reservation.
	size := func(reserve bool) gpu.Stats {
		g := fitTier(t, spec, 0, func(c *gpu.Config) { c.NoScratchReserve = !reserve })
		defer g.Close()
		st := testInstance(t, m, len(ids)+16, io...)
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if st.GPULayers() != m.Cfg.NLayer {
			t.Skipf("CARD TOO SMALL: %d of %d blocks on the open card -- this gate proved nothing here (%s)",
				st.GPULayers(), m.Cfg.NLayer, g.Err())
		}
		return g.Stats()
	}
	sr, sv := size(true), size(false)
	if sr.ReservedPrompt != 512 || sr.ScratchBytes <= sv.ScratchBytes {
		t.Fatalf("the open card reserved %d bytes for %d rows against %d unreserved: the reservation is not running",
			sr.ScratchBytes, sr.ReservedPrompt, sv.ScratchBytes)
	}
	// Room for the whole model and its decode scratch, and not the prompt's:
	// the violation fills the card, the reservation places fewer blocks.
	limit := sv.BudgetUsed + slack
	run := func(reserve bool) (gpu.Stats, int, error) {
		g := fitTier(t, spec, limit, func(c *gpu.Config) { c.NoScratchReserve = !reserve })
		defer g.Close()
		b.fill(t, limit+slack)
		defer b.empty()
		var st *Instance
		if reserve {
			st = testInstance(t, m, len(ids)+16, io...)
		} else {
			// The violation's card fails the step and its blocks go to the
			// CPU: no demotion-free run is asked of it.
			var err error
			if st, err = NewInstance(m, len(ids)+16, io...); err != nil {
				t.Fatal(err)
			}
		}
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			return g.Stats(), 0, err
		}
		_, err := st.Prefill(ids)
		return g.Stats(), st.GPULayers(), err
	}
	st1, n1, err := run(true)
	t.Logf("reserved: budget %d, %d of %d blocks, scratch %d bytes for %d rows, %d split(s), err %v: %s",
		limit, n1, m.Cfg.NLayer, st1.ScratchBytes, st1.ReservedPrompt, st1.PromptSplits, err, st1.LastErr)
	if err != nil || n1 == 0 || st1.PromptSplits != 0 || st1.ReservedPrompt < 512 {
		t.Fatalf("the reserved card split or failed the prompt: %d blocks, %d split(s), %d rows reserved, err %v: %s",
			n1, st1.PromptSplits, st1.ReservedPrompt, err, st1.LastErr)
	}
	st2, n2, err := run(false)
	t.Logf("unreserved: %d of %d blocks, %d split(s), %d upload(s) refused, err %v: %s",
		n2, m.Cfg.NLayer, st2.PromptSplits, st2.NoRoom, err, st2.LastErr)
	// The violation is the card asked for what it does not have, and the
	// driver saying out of memory. Where that lands depends on what the
	// process left on the card: in a fresh process it is the chunk's scratch,
	// and the chunk goes in pieces; after a gate that left the card fuller
	// in the same process it is the head's last planes at placement, and the
	// chunk runs whole on the room the head never took. Both are the driver
	// refusing what the budget admitted. The composer's prompt part may meet
	// the full card first, as the budget refusing it at the chunk: the same
	// violation, caught a step earlier.
	roomRefused := err != nil && strings.Contains(err.Error(), "which the device's budget does not hold")
	// Or the chunk's scratch is a form the placement did not make, which the
	// step may not compose (the seal), and the card hands its blocks back.
	sealed := strings.Contains(st2.LastErr, "was not formed at placement")
	if !roomRefused && !sealed && (!isOOM(st2.LastErr) || st2.PromptSplits == 0 && st2.NoRoom == 0) {
		t.Fatalf("without the reservation the chunk ran whole on %d blocks (%d splits, %d uploads refused, %q): "+
			"the card was not full, so this gate does not discriminate", n2, st2.PromptSplits, st2.NoRoom, st2.LastErr)
	}
}

// TestAStepAtMaxRowsDoesNotOOMAFullCard is the server's step loop on a card
// that is full once its two sessions are placed: a 512-row step (one session's
// prompt chunk beside the other's decode token, MaxStepRows in all)
// needs the step's scratch and 512 rows of logits. With StepRows the device
// reserved them at placement, so the step runs as one across both sessions
// with nothing left to ask for. The violation asks the full card for them at
// the step: out of memory, and the step is an error.
func TestAStepAtMaxRowsDoesNotOOMAFullCard(t *testing.T) {
	m, openOpts := fitModel(t)
	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) { stepFits(t, m, spec, openOpts...) })
	}
}

func stepFits(t *testing.T, m *model.Model, spec string, io ...Option) {
	b := openBallast(t, spec)
	prompt := m.Vocab.Encode(strings.Repeat("The clerk counted barrels of salt on the upper floor. ", 60), true)
	if len(prompt) < MaxStepRows {
		t.Fatalf("the prompt is %d tokens; the gate needs %d", len(prompt), MaxStepRows)
	}
	chunk, lead := prompt[:MaxStepRows-1], m.Vocab.Encode("The capital of France is", true)
	cfgFor := func(reserve bool) func(*gpu.Config) {
		return func(c *gpu.Config) {
			c.Sessions = 2
			if reserve {
				c.StepRows = MaxStepRows
			} else {
				c.NoScratchReserve = true
			}
		}
	}
	// open places two sessions and readies the decoding one.
	// A violation's card fails the step and its blocks go to the CPU: its
	// instances are not asked for a demotion-free run (strict false).
	open := func(g *gpu.GPU, strict bool) (a, d *Instance, next int32, err error) {
		mk := func(n int) *Instance {
			if strict {
				return testInstance(t, m, n, io...)
			}
			in, err := NewInstance(m, n, io...)
			if err != nil {
				t.Fatal(err)
			}
			return in
		}
		a, d = mk(len(chunk)+8), mk(len(lead)+8)
		for _, st := range []*Instance{a, d} {
			if err = st.SetDevice(g); err != nil {
				return
			}
		}
		lg, err := d.Prefill(lead)
		if err == nil {
			next = Greedy(lg)
		}
		return
	}
	size := func(reserve bool) gpu.Stats {
		g := fitTier(t, spec, 0, cfgFor(reserve))
		defer g.Close()
		a, d, _, err := open(g, true)
		defer a.Close()
		defer d.Close()
		if err != nil {
			t.Fatal(err)
		}
		if a.GPULayers() != m.Cfg.NLayer || d.GPULayers() != m.Cfg.NLayer {
			t.Skipf("CARD TOO SMALL: %d and %d of %d blocks on the open card -- this gate proved nothing here (%s)",
				a.GPULayers(), d.GPULayers(), m.Cfg.NLayer, g.Err())
		}
		return g.Stats()
	}
	if sr := size(true); sr.ReservedStep != MaxStepRows {
		t.Fatalf("the open card reserved a %d-row step: %s", sr.ReservedStep, sr.LastErr)
	}
	// Both sessions placed on the open card, then the card filled to 64 MiB
	// by the second context: the placement is the device's own, and whatever
	// the step asks for beyond it is asked of a full card.
	// grew is what the step's scratch took beyond what was charged before it:
	// with the reservation, nothing. A buffer the step sizes for itself is one
	// the full card is asked for, and whether the driver happens to have it
	// depends on the slack.
	var grew int64
	run := func(reserve bool) (gpu.Stats, int, bool, error) {
		g := fitTier(t, spec, 0, cfgFor(reserve))
		defer g.Close()
		a, d, next, err := open(g, reserve)
		defer a.Close()
		defer d.Close()
		if err != nil {
			return g.Stats(), 0, false, err
		}
		// The history the step writes is each session's own and is taken
		// through the budget before the card fills: what is left to ask for
		// at the step is the step's scratch, which is the gate.
		if !a.ld.ReserveKV(len(chunk)) || !d.ld.ReserveKV(len(lead)+1) {
			t.Fatalf("the sessions' history did not fit the open card: %s", g.Err())
		}
		b.fill(t, slack)
		defer b.empty()
		joint := a.Steppable() && d.Steppable()
		before := g.Stats().ScratchBytes
		_, err = StepRuns([]Run{{Instance: a, Tokens: chunk, Logits: true}, {Instance: d, Tokens: []int32{next}, Logits: true}})
		grew = int64(g.Stats().ScratchBytes) - int64(before)
		return g.Stats(), a.GPULayers(), joint, err
	}
	st1, n1, joint1, err := run(true)
	t.Logf("reserved: %d of %d blocks, joint %v, scratch %d bytes (%+d at the step), step %d rows, err %v",
		n1, m.Cfg.NLayer, joint1, st1.ScratchBytes, grew, st1.ReservedStep, err)
	if err != nil || !joint1 || st1.ReservedStep != MaxStepRows {
		t.Fatalf("a %d-row step on the reserved card (joint %v, %d rows reserved): %v",
			MaxStepRows, joint1, st1.ReservedStep, err)
	}
	if grew > 0 {
		t.Fatalf("the reserved step took %d bytes of scratch the placement did not: a full card is asked for them",
			grew)
	}
	st2, n2, joint2, err := run(false)
	t.Logf("unreserved: %d of %d blocks, joint %v, err %v: %s", n2, m.Cfg.NLayer, joint2, err, st2.LastErr)
	// Without the reservation the step's scratch is a form the placement did
	// not make, which the step may not compose (the seal) however its rows
	// are stepped, or a buffer the full card does not have.
	sealed := err != nil && strings.Contains(err.Error(), "was not formed at placement")
	if err == nil || !sealed && (!joint2 || !isOOM(err.Error())) {
		t.Fatalf("without the reservation the %d-row step ran (joint %v, err %v): the card was not full, so this "+
			"gate does not discriminate", MaxStepRows, joint2, err)
	}
}

// TestABlockWithNoPromptRoomRunsOnTheCPU: a card whose budget holds a block
// and its decode scratch and no prompt chunk's scratch beside it leaves the
// block to the CPU, which is listed. The budget is the least that places a
// block, found by halving: on it a block that took the card would leave the
// device no prompt width, and the device would take every prompt a row a
// call (GPU.ChunkRows) -- the CPU's blocks with it, a 512-token prompt then
// costing 512 decode steps. Every budget that places a block leaves a prompt
// chunk room, and a prefill on the least of them runs.
//
// The cards-only arm lists the card alone (WithDevices without the CPU), so
// no block can go to the host: the least budget at which every block is on
// the card, paged through one slot, still runs the prompt in chunks. A
// budget below a slot and one chunk's scratch is refused by name.
//
// The full-card arms are the case as it is met: the tier opens on a free
// card and reads its budget there, another program then takes the card down
// to a few MiB (a ballast context), and the placement is made after -- the
// budget is the card's and the memory is not, so a prompt chunk's scratch is
// the driver's out-of-memory, not the budget's refusal. The free memory is
// searched for the least that places.
//
// Every arm runs twice: on the tier as an engine opens it, and as the server
// does, a ragged step of MaxStepRows reserved (Config.StepRows), whose
// per-row logits are reserved beside the prompt width.
//
// VIOLATION SIGNATURE. Without the decline in prepLayer the least free
// memory places a block with no prompt width: "the device takes a prompt 1
// row a call".
func TestABlockWithNoPromptRoomRunsOnTheCPU(t *testing.T) {
	m, openOpts := fitModel(t)
	cards := func(spec string) []Option { return append(slices.Clone(openOpts), WithDevices(spec)) }
	for _, spec := range stepDevices() {
		for _, tier := range []struct {
			name string
			cfg  func(*gpu.Config)
		}{
			{"", func(*gpu.Config) {}},
			{"/steps", func(c *gpu.Config) { c.StepRows = MaxStepRows }},
		} {
			at := spec + tier.name
			t.Run(at, func(t *testing.T) { noPromptRoom(t, m, spec, false, tier.cfg, openOpts...) })
			t.Run(at+"/cards-only", func(t *testing.T) { noPromptRoom(t, m, spec, true, tier.cfg, cards(spec)...) })
			t.Run(at+"/full", func(t *testing.T) { noPromptRoomOnAFullCard(t, m, spec, false, tier.cfg, openOpts...) })
			t.Run(at+"/full/cards-only", func(t *testing.T) { noPromptRoomOnAFullCard(t, m, spec, true, tier.cfg, cards(spec)...) })
		}
	}
}

// noPromptRoomOnAFullCard is the full-card arm on spec; cfg and cards as in
// noPromptRoom.
func noPromptRoomOnAFullCard(t *testing.T, m *model.Model, spec string, cards bool, cfg func(*gpu.Config), io ...Option) {
	b := openBallast(t, spec)
	ids := m.Vocab.Encode(strings.Repeat("The clerk counted barrels of salt on the upper floor. ", 12), true)[:64]
	nl := m.Cfg.NLayer
	type probe struct {
		n, rows, demoted int
		st               gpu.Stats
		budget, free     uint64
		err              error
	}
	place := func(leave uint64, prefill bool) probe {
		g := fitTier(t, spec, 0, cfg)
		defer g.Close()
		budget := g.Budgets()[0].Limit
		if leave > 0 {
			b.fill(t, leave)
		}
		defer b.empty()
		free, _, _ := b.dev.Mem()
		in, err := NewInstance(m, len(ids)+16, io...)
		if err != nil {
			t.Fatal(err)
		}
		defer in.Close()
		if err := in.SetDevice(g); err != nil {
			return probe{n: in.GPULayers(), st: g.Stats(), budget: budget, free: free, err: err}
		}
		if prefill {
			if _, err := in.Prefill(ids); err != nil {
				t.Fatalf("%d MiB free, %d blocks on the card: %v", free>>20, in.GPULayers(), err)
			}
		}
		return probe{in.GPULayers(), g.ChunkRows(), int(in.DeviceDemotions()), g.Stats(), budget, free, nil}
	}
	placed := func(p probe) bool { return p.err == nil && (p.n == nl || !cards && p.n > 0) }
	open := place(0, false)
	if !placed(open) {
		t.Skipf("CARD TOO SMALL: %d of %d blocks on the open card (%v) -- this gate proved nothing here (%s)", open.n, nl, open.err, open.st.LastErr)
	}
	lo, hi := uint64(0), open.st.BudgetUsed+slack
	for hi-lo > 1<<20 {
		mid := lo + (hi-lo)/2
		if placed(place(mid, false)) {
			hi = mid
		} else {
			lo = mid
		}
	}
	p := place(hi, true)
	t.Logf("%s, cards only %v: the least free memory that places is %d MiB (%d MiB refused), the tier's budget %d MiB, %d MiB free at the placement: %d of %d blocks, %d slot(s), %d page-in(s), prompt width %d, chunk rows %d, %d split(s), %d upload(s) refused, %d demotion(s): %s",
		spec, cards, hi>>20, lo>>20, p.budget>>20, p.free>>20, p.n, nl, p.st.Slots, p.st.PageIns, p.st.ReservedPrompt, p.rows, p.st.PromptSplits, p.st.NoRoom, p.demoted, p.st.LastErr)
	if p.budget <= p.free {
		t.Fatalf("the tier's budget (%d MiB) is within the card's free memory (%d MiB): the card was not taken after the open, and this arm is the budget's", p.budget>>20, p.free>>20)
	}
	if !placed(p) {
		t.Fatalf("%d MiB free placed in the search and %d of %d blocks on the prefill's open: %v", hi>>20, p.n, nl, p.err)
	}
	if p.rows == 1 || p.st.ReservedPrompt < 2 {
		t.Fatalf("%d MiB free places %d block(s) with a prompt width of %d: the device takes a prompt %d row a call", p.free>>20, p.n, p.st.ReservedPrompt, p.rows)
	}
}

// noPromptRoom is the gate's arm on spec, its tiers opened with cfg; cards
// says the CPU is unlisted, so a budget counts as placing when it places
// every block.
func noPromptRoom(t *testing.T, m *model.Model, spec string, cards bool, cfg func(*gpu.Config), io ...Option) {
	ids := m.Vocab.Encode(strings.Repeat("The clerk counted barrels of salt on the upper floor. ", 12), true)[:64]
	nl := m.Cfg.NLayer
	place := func(limit uint64, prefill bool) (int, int, gpu.Stats, error) {
		g := fitTier(t, spec, limit, cfg)
		defer g.Close()
		in := testInstance(t, m, len(ids)+16, io...)
		defer in.Close()
		if err := in.SetDevice(g); err != nil {
			if !cards {
				t.Fatalf("a budget of %d: %v", limit, err)
			}
			return in.GPULayers(), g.ChunkRows(), g.Stats(), err
		}
		if prefill {
			if _, err := in.Prefill(ids); err != nil {
				t.Fatalf("a budget of %d, %d blocks on the card: %v", limit, in.GPULayers(), err)
			}
		}
		return in.GPULayers(), g.ChunkRows(), g.Stats(), nil
	}
	placed := func(n int, err error) bool { return err == nil && (n == nl || !cards && n > 0) }
	n, _, st, err := place(0, false)
	if !placed(n, err) {
		t.Skipf("CARD TOO SMALL: %d of %d blocks on the open card (%v) -- this gate proved nothing here (%s)", n, nl, err, st.LastErr)
	}
	lo, hi := uint64(0), st.BudgetUsed
	for hi-lo > 1<<20 {
		mid := lo + (hi-lo)/2
		if n, _, _, err := place(mid, false); placed(n, err) {
			hi = mid
		} else {
			lo = mid
		}
	}
	n, rows, st, err := place(hi, true)
	t.Logf("%s, cards only %v: the least budget that places is %d bytes (%d refused): %d of %d blocks, %d slot(s), %d page-in(s), prompt width %d, chunk rows %d, %d split(s): %s",
		spec, cards, hi, lo, n, nl, st.Slots, st.PageIns, st.ReservedPrompt, rows, st.PromptSplits, st.LastErr)
	if !placed(n, err) {
		t.Fatalf("a budget of %d placed in the search and %d of %d blocks on the prefill's open: %v", hi, n, nl, err)
	}
	if rows == 1 || st.ReservedPrompt < 2 {
		t.Fatalf("a budget of %d places %d block(s) with a prompt width of %d: the device takes a prompt %d row a call", hi, n, st.ReservedPrompt, rows)
	}
}
