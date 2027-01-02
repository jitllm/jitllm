package engine

import (
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/nn"
)

// TestBlocksPageOnTheListedCard: the CPU is a device the caller lists or does
// not (WithCPU), never a default where blocks land. With one card listed and a
// budget under which its blocks turn over while tokens run, every block runs
// on that card, paged through its slots, at every step of a teacher-forced
// generation (WhereIs over every block after the prompt and after each
// token), with the output projection on the card and the same greedy token at
// every step as the card holding the whole model resident. The budget is
// searched on the card's own placement: cut by two fifths of the blocks from
// what the card charges until the blocks page, then bisected between a budget
// that refuses the projection and one that holds every block -- a projection
// that is most of the model leaves a narrow window. Each block is composed at
// placement and never again however often it pages, and once more when a
// caller moves it to the CPU and back (gpu.Stats.BlockForms); the move back
// finds the slot its streamed neighbours swap through. The CPU's frames read
// and hold no block page, resident or paged: the card reads every block into
// memory of its own. A budget half the smallest block, below the slots a swap
// needs, fails SetDevice by name and leaves nothing placed.
//
// It runs a dense model and a mixture read from safetensors whose projection
// and input rows' tables are nearly all of it.
//
// VIOLATION SIGNATURE. The same card and budget with the CPU listed, cut
// further until it does, spills the blocks the card does not hold to the
// CPU, and the WhereIs check, run on it, must name them; a gate whose check
// never saw a block on the CPU proves nothing.
func TestBlocksPageOnTheListedCard(t *testing.T) {
	t.Run("smolvlm-picture", aPicturePagesOnTheListedCard)
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "synth-hf-ergo"} {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { blocksPageOnTheListedCard(t, path, spec) })
			}
		})
	}
}

func blocksPageOnTheListedCard(t *testing.T, path, spec string) {
	probe, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	var blocks, smallest uint64
	for li := 0; li < probe.Cfg.NLayer; li++ {
		n, _ := probe.BlockBytes(li)
		blocks += n
		if smallest == 0 || n < smallest {
			smallest = n
		}
	}
	probe.Close()
	var budget uint64
	card := nn.DeviceName(spec)
	const ntok = 8

	// closers gives a card back as soon as an arm is done with it: a search
	// that opens one a try leaves the card of every earlier try held, and a
	// model whose search is long ran it out of memory.
	closers := map[*Instance]func(){}

	// attach opens the card under budget (0: none) and an instance of a model
	// with the CPU listed or not.
	attach := func(t *testing.T, budget uint64, cpu bool) (*model.Model, *Instance, *gpu.GPU, error) {
		t.Helper()
		ds := spec
		if budget > 0 {
			ds += "=" + strconv.FormatUint(budget, 10)
		}
		g, err := openGPU(t, gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, ds, err)
		}
		devs := []string{spec}
		if cpu {
			devs = append(devs, "cpu")
		}
		instOpts := []Option{WithKVF16(false), WithDevices(devs...)}
		m, err := model.Open(path)
		if err != nil {
			g.Close()
			t.Fatal(err)
		}
		st := testInstance(t, m, 64, instOpts...)
		err = st.SetDevice(g)
		closers[st] = sync.OnceFunc(func() { st.Close(); g.Close(); m.Close() })
		t.Cleanup(closers[st])
		return m, st, g, err
	}
	// offCard is every block not on the card.
	offCard := func(st *Instance) []string {
		var off []string
		locs := st.Locations()
		for li := st.lo; li < st.hi; li++ {
			if at := st.WhereIs(li); at != card || locs[li] != at {
				off = append(off, strconv.Itoa(li)+"@"+at)
			}
		}
		return off
	}
	// run generates ntok tokens, teacher-forced on ids when given, checking
	// where every block is after each step.
	run := func(t *testing.T, m *model.Model, st *Instance, ids []int32) ([]int32, [][]float32) {
		t.Helper()
		check := func(step int) {
			if off := offCard(st); len(off) > 0 {
				t.Fatalf("step %d: blocks off %s: %v", step, card, off)
			}
			if !st.HeadOnDevice() {
				t.Fatalf("step %d: the output projection is not on %s", step, card)
			}
		}
		logits, err := st.Prefill(m.Vocab.Encode("The capital of France is a city that", true))
		if err != nil {
			t.Fatal(err)
		}
		var toks []int32
		var lg [][]float32
		for i := 0; i < ntok; i++ {
			check(i)
			lg = append(lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			toks = append(toks, next)
			if ids != nil {
				next = ids[i]
			}
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		check(ntok)
		return toks, lg
	}

	// cpuReadNone holds the CPU's frames to having read no chunk of a block
	// page and holding none: the CPU is not listed, so nothing of a block is
	// its to read.
	cpuReadNone := func(t *testing.T, st *Instance) {
		t.Helper()
		// Reads are counted per view: the process's page cache may hold
		// pages within its size, and its reads are not the CPU's.
		if n, held := st.fr.ChunksIn(), st.fr.RetainedPages(); n != 0 || held != 0 {
			t.Errorf("the CPU is not listed, and its frames read %d chunk(s) of block pages and hold %d "+
				"page(s): a card read its blocks through the CPU's memory", n, held)
		}
	}

	m, ctl, cg, err := attach(t, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	nl := m.Cfg.NLayer
	if ctl.devCount() != nl {
		t.Fatalf("the unbudgeted card holds %d of %d blocks: %s", ctl.devCount(), nl, cg.Err())
	}
	want, wantLg := run(t, m, ctl, nil)
	cpuReadNone(t, ctl)
	// The paged arm: the output projection on the card and the blocks
	// turning over, fewer slots than blocks or blocks paged out for the
	// projection. A projection that is most of the model leaves a narrow
	// window between a budget that holds everything and one that refuses the
	// projection, so the cut is bisected once it overshoots.
	try := func(b uint64) (paged, refused bool, used uint64) {
		m, st, g, err := attach(t, b, false)
		defer closers[st]()
		if err != nil || !st.HeadOnDevice() {
			cs := g.Stats()
			t.Logf("at %d bytes, the CPU unlisted: refused (%v; %s; %d bytes charged: head %d, per-row logits %d, scratch %d, composed %d, prompt %d rows)",
				b, err, g.Err(), g.Budgets()[0].Used, cs.HeadBytes, cs.RowLogitsBytes, cs.ScratchBytes, cs.ComposedBytes, cs.ReservedPrompt)
			return false, true, 0
		}
		ps := g.Stats()
		used = g.Budgets()[0].Used
		// Paged is the blocks turning over while tokens run, as the arm
		// asserts, not a page-out placement made once.
		run(t, m, st, nil)
		rs := g.Stats()
		t.Logf("at %d bytes, the CPU unlisted: %d slot(s), %d page-in(s) over %d tokens, %d bytes charged: head %d, per-row logits %d, scratch %d, composed %d, prompt %d rows",
			b, ps.Slots, rs.PageIns-ps.PageIns, ntok, used, ps.HeadBytes, ps.RowLogitsBytes, ps.ScratchBytes, ps.ComposedBytes, ps.ReservedPrompt)
		return rs.PageIns > nl && rs.PageOuts > 0, false, used
	}
	hi, lo := cg.Budgets()[0].Used, uint64(0)
	for used := hi; budget == 0 && lo == 0; {
		if used <= blocks*2/5 {
			t.Fatalf("the card charges %d bytes for a model whose blocks are %d", used, blocks)
		}
		b := used - blocks*2/5
		switch paged, refused, u := try(b); {
		case paged:
			budget = b
		case refused:
			lo = b
		default:
			hi, used = b, u
		}
	}
	for i := 0; budget == 0 && i < 24 && hi-lo > 1; i++ {
		b := lo + (hi-lo)/2
		switch paged, refused, _ := try(b); {
		case paged:
			budget = b
		case refused:
			lo = b
		default:
			hi = b
		}
	}
	if budget == 0 {
		t.Fatalf("no budget between %d (the projection refused) and %d (every block resident) pages the blocks", lo, hi)
	}
	// The violation: blocks the card does not hold on the CPU. It starts at
	// the paged arm's budget, which holds no placement with every block
	// resident -- where the blocks are a sliver of what the card charges,
	// the CPU listed takes the projection home there and keeps every block
	// -- and cuts two fifths of the blocks from what the card charged under
	// the last budget until a block spills.
	spill := budget
	for {
		_, st, g, err := attach(t, spill, true)
		if err != nil {
			t.Fatalf("at %d bytes, the CPU listed: %v", spill, err)
		}
		used := g.Budgets()[0].Used
		t.Logf("at %d bytes, the CPU listed: %d of %d blocks on %s, %d slot(s), %d bytes charged",
			spill, st.devCount(), nl, card, g.Stats().Slots, used)
		if len(offCard(st)) > 0 {
			break
		}
		if min(used, spill) <= blocks*2/5 {
			t.Fatalf("no budget from %d bytes down, the CPU listed, spills a block to the CPU", budget)
		}
		spill = min(used, spill) - blocks*2/5
	}
	t.Run("pages", func(t *testing.T) {
		m, st, g, err := attach(t, budget, false)
		if err != nil {
			t.Fatal(err)
		}
		if !st.HeadOnDevice() {
			t.Fatalf("the output projection is not on %s: %s", card, g.Err())
		}
		formsOf := func(li int) int {
			if f := g.Stats().BlockForms; li < len(f) {
				return f[li]
			}
			return 0
		}
		placed := make([]int, nl)
		for li := range placed {
			placed[li] = formsOf(li)
		}
		got, lg := run(t, m, st, want)
		cpuReadNone(t, st)
		worst := 0.0
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("step %d: token %d paged, %d resident", i, got[i], want[i])
			}
			for j := range lg[i] {
				worst = math.Max(worst, math.Abs(float64(lg[i][j]-wantLg[i][j])))
			}
		}
		ps := g.Stats()
		if ps.PageIns <= nl || ps.PageOuts == 0 {
			t.Errorf("%d page-in(s), %d page-out(s) over %d blocks: the blocks did not page", ps.PageIns, ps.PageOuts, nl)
		}
		t.Logf("%s at %d MiB: %d of %d blocks on the card, %d page-ins, %d page-outs, worst logit diff %.3g",
			card, budget>>20, st.devCount(), nl, ps.PageIns, ps.PageOuts, worst)
		if composedByDefault {
			for i, n := range ps.BlockDeclines() {
				if n > 0 {
					t.Errorf("the composer declined %d paged block step(s): %s", n, gpu.DeclineName(i))
				}
			}
			if n := composedBlockSteps(g); n < ntok*nl {
				t.Errorf("the composer served %d block steps, where %d tokens over %d paged blocks take at least %d", n, ntok, nl, ntok*nl)
			}
		}

		// Composed once, then served: each block's one-row part formed at
		// placement -- more than once where placement put a block back on
		// another footing, a mixture's bank streamed to buy the projection
		// its room -- and never again however often its weights paged or
		// the block moved: the card keeps a block's code when it leaves
		// (Stats.BlockForms). In a build whose composer serves no block,
		// nothing forms.
		for li := 0; li < nl; li++ {
			if composedByDefault && placed[li] < 1 || !composedByDefault && placed[li] != 0 {
				t.Errorf("block %d formed %d time(s) at placement on %s", li, placed[li], card)
			}
			if n := formsOf(li) - placed[li]; n != 0 {
				t.Errorf("block %d formed %d more time(s) on %s over %d page-ins, want none", li, n, card, ps.PageIns)
			}
		}
		// A caller's move of the last block to the CPU and back: the check
		// names the block while it is on the CPU, and coming back forms
		// nothing.
		last := nl - 1
		if mv, err := st.MoveBlocks(last, nl, nn.CPU); err != nil || len(mv.Moved) != 1 {
			t.Fatalf("block %d to the CPU: %v (%+v)", last, err, mv)
		}
		if off := offCard(st); len(off) != 1 || off[0] != strconv.Itoa(last)+"@"+nn.CPU {
			t.Fatalf("with block %d moved to the CPU the check names %v", last, off)
		}
		if _, err := st.Forward(want[ntok-1]); err != nil {
			t.Fatal(err)
		}
		if mv, err := st.MoveBlocks(last, nl, card); err != nil || len(mv.Moved) != 1 {
			t.Fatalf("block %d back to %s: %v (%+v)", last, card, err, mv)
		}
		if _, err := st.Forward(want[0]); err != nil {
			t.Fatal(err)
		}
		if off := offCard(st); len(off) != 0 {
			t.Fatalf("blocks off %s after the move back: %v", card, off)
		}
		if n := formsOf(last) - placed[last]; n != 0 {
			t.Errorf("block %d formed %d time(s) for one relocation, want none", last, n)
		}
	})

	t.Run("too-small-fails-by-name", func(t *testing.T) {
		_, st, _, err := attach(t, smallest/2, false)
		if err == nil || !strings.Contains(err.Error(), "run on no listed card even paged") ||
			!strings.Contains(err.Error(), "CPU is not one of the devices listed") {
			t.Fatalf("a card of %d bytes, half the smallest block, with the CPU unlisted: err %v", smallest/2, err)
		}
		// The reason is the one the card gave the block it refused again,
		// not the device's last word on another block.
		if e := err.Error(); !strings.Contains(e, "block 0 ") && !strings.Contains(e, "block 0:") {
			t.Fatalf("the refusal does not name block 0's own reason: %v", err)
		}
		if st.devCount() != 0 {
			t.Fatalf("%d blocks left placed after the refusal", st.devCount())
		}
		t.Logf("refused: %v", err)
	})

	t.Run("violation-cpu-listed-spills", func(t *testing.T) {
		_, st, _, err := attach(t, spill, true)
		if err != nil {
			t.Fatal(err)
		}
		off := offCard(st)
		if len(off) == 0 {
			t.Fatalf("with the CPU listed every block is on %s at %d bytes: "+
				"the check never saw a block off the card", card, spill)
		}
		t.Logf("the CPU listed: %d block(s) off %s, which the check names: %v", len(off), card, off)
	})
}

// TestASecondModelPagesOnTheListedCard: two models, each its own tier, on one
// card whose pool they share (gpu.WithPoolRegistry), neither listing the CPU.
// The first takes the card whole; the budget leaves the second its output
// projection and less than a block beside it. The second opens all the same,
// paged through the card by taking the first's pages (Stats.PeerPageOuts),
// every block and the projection on the card, and answers each step as it
// does alone on the card; the first answers after it as before, paging its
// blocks back in.
//
// VIOLATION SIGNATURE. A device that pages only its own tier's blocks
// (fromPeers without the pool's other members) leaves the second model's
// projection off the card it alone lists: "step 0: the output projection is
// not on cuda:0". With room for its projection and a few blocks beside the
// first (jitllmd, two models on demand on cuda:0=1500M) it refuses the model
// instead: "blocks [13 ... 27] run on no listed card even paged (... nothing
// can be paged out (368057600 of 1572864000 used) ...)", its own charge far
// below the budget and the pool full of the first model's.
func TestASecondModelPagesOnTheListedCard(t *testing.T) {
	pa := jlmOf(t, testmodels.Path("Qwen3-0.6B-Q8_0.gguf"))
	pb := jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { secondModelPagesOnTheListedCard(t, pa, pb, spec) })
	}
}

func secondModelPagesOnTheListedCard(t *testing.T, pa, pb, spec string) {
	card := nn.DeviceName(spec)
	const ntok = 6
	// open places path's model on a tier of its own over the card, the CPU
	// unlisted: budget 0 is none, reg the pool registry or nil.
	open := func(t *testing.T, path string, budget uint64, reg *gpu.PoolRegistry) (*model.Model, *Instance, *gpu.GPU, error) {
		t.Helper()
		ds := spec
		if budget > 0 {
			ds += "=" + strconv.FormatUint(budget, 10)
		}
		opts := []gpu.Option{gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff)}
		if reg != nil {
			opts = append(opts, gpu.WithPoolRegistry(reg))
		}
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, ds, err)
		}
		m, err := model.Open(path)
		if err != nil {
			g.Close()
			t.Fatal(err)
		}
		st := testInstance(t, m, 64, WithKVF16(false), WithDevices(spec))
		err = st.SetDevice(g)
		t.Cleanup(func() { st.Close(); g.Close(); m.Close() })
		return m, st, g, err
	}
	// run is ntok greedy tokens after a prompt, every block and the
	// projection on the card after each step.
	run := func(t *testing.T, m *model.Model, st *Instance) []int32 {
		t.Helper()
		check := func(step int) {
			for li := 0; li < m.Cfg.NLayer; li++ {
				if at := st.WhereIs(li); at != card {
					t.Fatalf("step %d: block %d on %s, not %s", step, li, at, card)
				}
			}
			if !st.HeadOnDevice() {
				t.Fatalf("step %d: the output projection is not on %s", step, card)
			}
		}
		logits, err := st.Prefill(m.Vocab.Encode("The capital of France is a city that", true))
		if err != nil {
			t.Fatal(err)
		}
		var toks []int32
		for i := 0; i < ntok; i++ {
			check(i)
			next := Greedy(logits)
			toks = append(toks, next)
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		check(ntok)
		return toks
	}
	// Each model alone on the card: its tokens, and what it charges.
	ma, sa, ga, err := open(t, pa, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantA := run(t, ma, sa)
	usedA := ga.Budgets()[0].Used
	mb, sb, gb, err := open(t, pb, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantB := run(t, mb, sb)
	cs := gb.Stats()
	var widest uint64
	for li := 0; li < mb.Cfg.NLayer; li++ {
		n, _ := mb.BlockBytes(li)
		widest = max(widest, n)
	}
	// The first model whole, the second's projection and half a block: no
	// room beside the first for the second's logits, scratch or a slot. A
	// budget a card cannot meet the first at is raised by half a block until
	// it does.
	var budget uint64
	var reg *gpu.PoolRegistry
	for k := range 4 {
		budget = usedA + cs.HeadBytes + widest/2 + uint64(k)*widest/2
		reg = gpu.NewPoolRegistry()
		ma, sa, ga, err = open(t, pa, budget, reg)
		if err == nil && sa.GPULayers() == ma.Cfg.NLayer {
			break
		}
		t.Logf("at %d bytes the first model holds %d of %d blocks (%v; %s)", budget, sa.GPULayers(), ma.Cfg.NLayer, err, ga.Err())
	}
	t.Logf("first alone charges %d, the second's projection %d, widest block %d: budget %d", usedA, cs.HeadBytes, widest, budget)
	if n := sa.GPULayers(); n != ma.Cfg.NLayer {
		t.Fatalf("the first model holds %d of %d blocks on %s at %d bytes: %s", n, ma.Cfg.NLayer, card, budget, ga.Err())
	}
	if got := run(t, ma, sa); !slices.Equal(got, wantA) {
		t.Fatalf("the first model on the shared card answers %v, alone %v", got, wantA)
	}
	mb, sb, gb, err = open(t, pb, budget, reg)
	if err != nil {
		t.Fatalf("the second model on the card the first holds: %v", err)
	}
	if got := run(t, mb, sb); !slices.Equal(got, wantB) {
		t.Fatalf("the second model paged beside the first answers %v, alone %v", got, wantB)
	}
	bs := gb.Stats()
	t.Logf("shared: the second charges %d (projection %d, logits %d, scratch %d, composed %d), %d slot(s), %d page-in(s); the first %d",
		gb.Budgets()[0].Used, bs.HeadBytes, bs.RowLogitsBytes, bs.ScratchBytes, bs.ComposedBytes, bs.Slots, bs.PageIns, ga.Budgets()[0].Used)
	if n := bs.PeerPageOuts; n == 0 {
		t.Fatalf("the second model took none of the first's pages: the budget left it room, so the gate saw nothing")
	}
	if got := run(t, ma, sa); !slices.Equal(got, wantA) {
		t.Fatalf("the first model after the second answers %v, before %v", got, wantA)
	}
	t.Logf("the second paged out %d of the first's blocks; the first paged in %d, the second %d",
		gb.Stats().PeerPageOuts, ga.Stats().PageIns, gb.Stats().PageIns)
}
