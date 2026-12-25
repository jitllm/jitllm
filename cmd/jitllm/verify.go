package main

// The verification harness: decode the same prompt on both tiers and diff the
// token ids before printing any rate, and run the paired A/Bs. A rate from a
// tier that computes something else is worthless, so the diff comes first.

import (
	"flag"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/dev/bench"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

func verifyCmd(args []string) error {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	migrate := fs.Bool("migrate", false, "move the CPU/GPU seam during the teacher-forced diff")
	// Off by default: no single constant covers every model and seam (a fully
	// placed dense model can move logits more than a deep hybrid's partial
	// seam), so the caller states the band.
	band := fs.Float64("dlogit", 0, "the largest per-logit CPU/device difference to "+
		"accept, 0 to not check it. Setting it also lets an argmax flip inside that "+
		"movement count as a TIE rather than a disagreement")
	// "The device agrees with the host" is a claim about one device, so the
	// harness takes the same device grammar as run.
	dev := fs.String("devices", "auto", "which device(s) to verify; the -devices grammar")
	n := fs.Int("n", 32, "tokens to generate")
	// 0 asks the device, like run's.
	vram := memoryFlag(fs, "vram", "device weight budget, bytes or 3G/512M, or a percent of the device's total; 0 asks the device")
	maxmem := memoryFlag(fs, "maxmem", "host weight residency budget, bytes or 3G/512M, or a percent of the host's total; 0 works it out")
	ab := fs.String("ab", "", "instead of verifying, run a paired A/B: split, submit, head, graph, softmax, fuse, actfuse, ropetab, persist, persistdeps, persistdeps-grid, persist-aa, gateup, gateup-aa, gateup2, gateup2-aa, addnorm, addnorm-aa, qkvgemm, qkvgemm-aa, attnchunk, attnpair, cardhits, cardhits-force, cardhits-aa, spaceclasses, spaceclasses-aa, chain, chain-aa, pieces, pieces-aa, ldmatrix, ldmatrix-aa, sync-spin, sync-block, sync-yield, sync-aa, gate, gate-hits, gate-aa or regs")
	rounds := fs.Int("rounds", 21, "A/B rounds")
	prefill := fs.Int("prefill", 0, "gate the BATCHED device prefill: prefill this many tokens on both tiers and diff; with -ab ldmatrix, the prompt each arm is timed on (default 512)")
	depth := fs.Int("depth", 0, "context depth to run an -ab arm at; attention is 1% of a token at 0 and 30% at 1536")
	registers := fs.Bool("registers", false, "instead of verifying, run decode and the batched prefill on the "+
		"device and report every compiled kernel's registers, spill, shared memory and occupancy")
	asJSON := fs.Bool("json", false, "with -registers, print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: jitllm verify [flags] <model.jlm>")
	}
	// The same option set every other command gets: the model and nn packages
	// read no environment, so JITLLM_* reaches them only through here.
	hostMax, err := hostBytes("-maxmem", *maxmem)
	if err != nil {
		return err
	}
	mo, io := loadOpts(nil, hostMax)
	m, err := model.Open(fs.Arg(0), mo...)
	if err != nil {
		return err
	}
	defer m.Close()
	// One CPU device for the run: every instance it makes takes turns on its
	// workers and shares the model's forms.
	cd, err := engine.OpenCPU(io...)
	if err != nil {
		return err
	}
	defer cd.Close()
	io = append(io, engine.WithCPU(cd))
	// A composition knob's arms are each a tier of their own, so this one
	// opens no shared tier: a third would hold a third copy of the weights.
	if *ab == "ldmatrix" || *ab == "ldmatrix-aa" {
		return abPrefill(m, io, *dev, *vram, *ab, *prefill, *rounds)
	}
	// The split tuner is pinned: a k-split is the f32 reduction order, so two
	// instances that tuned separately differ in the last bits, and on a deep
	// hybrid that difference is amplified past any useful diff. It goes before
	// gpuOptions so JITLLM_GPU_TUNE still overrides it; the rate below is
	// therefore a fitted-split rate.
	g, err := gpu.OpenWith(append([]gpu.Option{
		gpu.WithDevices(*dev), gpu.WithBudget(*vram),
		gpu.WithDeviceTune(gpu.TuneOff)}, gpuOptions()...)...)
	if err != nil {
		return err
	}
	defer g.Close()
	fmt.Printf("device: %s\n", g.Name())
	fmt.Printf("model:  %s  L=%d d=%d\n", fs.Arg(0), m.Cfg.NLayer, m.Cfg.NEmbd)

	if *registers {
		// The kernels a model runs are the ones it compiles: decode, then the
		// batched prefill (diffed against per-token decode, so a report is never
		// read off a path that computes something else).
		benchRun(m, io, nil, *n)
		benchRun(m, io, g, *n)
		if err := prefillDiff(m, io, g, max(*prefill, 40), 4); err != nil {
			// The diff is printed above it; the report still describes the
			// kernels that ran, which is what was asked for here.
			fmt.Printf("  (prefill diff: %v)\n", err)
		}
		return registerReport(os.Stdout, cd.Kernels(m.Id), g.KernelResources(), *asJSON)
	}
	if *ab != "" {
		abRun(m, io, g, *ab, *n, *rounds, *depth)
		return nil
	}
	if *prefill > 0 {
		return prefillDiff(m, io, g, *prefill, *n)
	}
	cpuRate := benchRun(m, io, nil, *n)
	fmt.Printf("\ncpu        %7.2f tok/s\n", cpuRate)

	gpuRate := benchRun(m, io, g, *n)
	// Stats() sums the per-device counters; DevStats() below keeps them apart.
	st := g.Stats()
	fmt.Printf("gpu        %7.2f tok/s   %.2fx\n", gpuRate, gpuRate/cpuRate)
	fmt.Printf("  device weights: %.2f GiB   (prep: %.0f ms pack + %.0f ms upload)\n",
		float64(g.Bytes())/(1<<30),
		float64(st.TPack.Microseconds())/1000, float64(st.TUpload.Microseconds())/1000)
	if g.Devices() > 1 {
		// Which card took what: the totals cannot tell "both took half" from
		// "the second took nothing".
		per := g.DevStats()
		for i, n := range g.Placed() {
			served, _ := per[i].ServedPart(nn.EveryPart)
			fmt.Printf("  device %-28s %d block(s), %d composed part step(s), %.2f GiB of KV\n",
				per[i].Device, n, served, float64(per[i].KVBytes)/(1<<30))
		}
		fmt.Printf("  %d device change(s) per token (the residual stream crosses the host at each)\n",
			g.Crossings())
	}
	if st.NoRoom > 0 {
		fmt.Printf("  ! %d tensors the DEVICE refused (out of memory); those matvecs ran on the CPU,\n"+
			"    so this number is not comparable with a run that had the card to itself\n", st.NoRoom)
	}
	served, _ := st.ServedPart(nn.EveryPart)
	fmt.Printf("  %d composed part step(s) on device, %d block offer(s) over budget\n", served, st.Declined)
	if st.LastErr != "" {
		fmt.Printf("  kernel compilation failed: %s\n", st.LastErr)
	}
	if st.Blocks > 0 {
		fn := float64(*n)
		// Say where the projection is: under a partial seam placeHead gives up
		// blocks for the head, so the block count alone is misleading.
		where := nn.CPU
		if g.HeadResident() {
			where = "device"
		}
		fmt.Printf("  %d blocks on device (%.1f per token), output projection on the %s, %.2f ms per token in Layers\n",
			st.Blocks, float64(st.Blocks)/fn, where, float64(st.TLayer.Microseconds())/1e3/fn)
		// One capture per prompt plus one per scoreGrain tokens is the design;
		// one per token means the launch sequence is moving and the recording
		// is pure overhead.
		fmt.Printf("  %d launch-sequence captures\n", st.Captures)
		// Encode time is what a recording (for example an indirect command
		// buffer) could remove, so it is the ceiling on that change.
		if st.TEmit > 0 {
			em := float64(st.TEmit.Microseconds()) / 1e3 / fn
			fmt.Printf("  %.2f ms per token encoding launches (%.0f%% of Layers) -- the ceiling on a recording\n",
				em, 100*em/(float64(st.TLayer.Microseconds())/1e3/fn))
		}
		// The subgroup guarantee that selected it: every kernel that needs a
		// subgroup is chosen from this one device fact.
		switch {
		case st.Lanes == 1:
			fmt.Printf("  subgroup: no %d-lane guarantee, scalar twins (%s)\n",
				ir.SubgroupLanes, st.LanesWhy)
		case st.Lanes > 0 && st.LanesWhy != "":
			fmt.Printf("  subgroup: %d lanes -- %s\n", st.Lanes, st.LanesWhy)
		case st.Lanes > 0:
			fmt.Printf("  subgroup: %d lanes guaranteed for the compute stage\n", st.Lanes)
		}
	}

	// A device that took no blocks makes the "gpu" arm run on the host, where
	// it agrees perfectly with the CPU arm. Fail instead of reporting that.
	if st.Blocks == 0 && served == 0 {
		fmt.Printf("\n! the device took NO blocks and served NO matvecs: this is a CPU-vs-CPU\n" +
			"  comparison and both the rate and the agreement below are meaningless\n")
		if st.LastErr != "" {
			return fmt.Errorf("device declined everything: %s", st.LastErr)
		}
		return fmt.Errorf("device declined everything and reported no error")
	}
	return forcedDiff(m, io, g, *n, *migrate, *band)
}

// abPrefill is the paired A/B of a COMPOSITION knob, which no instance can
// alternate inside itself: each arm is a tier and an instance of its own on the
// same device, as -ab regs does, and the step is a PROMPT rather than a token
// because the matrix unit's staged operand loads are a prefill lever.
//
// "ldmatrix-aa" opens both arms alike -- two tiers, two instances, the same
// kernels -- which is the self-control the row above it is worth nothing
// without, on this harness and not another's (RULE 2).
//
// Each arm holds the weights, so the card needs room for two copies; an arm
// that could not place every block says which it placed rather than measuring
// a different model.
//
// Stats.CollectiveTiles says which arm ran. Both arms place every block, run
// the same prompt and return the same answer at nearly the same speed, so
// without the counter a knob that reached nothing would read exactly like one
// that did (RULE 10): the run refuses rather than prints a ratio if arm A
// formed no collective load, or arm B formed one.
func abPrefill(m *model.Model, io []engine.Option, dev string, vram sched.Mem, which string, p, rounds int) error {
	if p <= 0 {
		p = 512
	}
	aa := strings.HasSuffix(which, "-aa")
	ids := make([]int32, p)
	for i := range ids {
		ids[i] = int32(1 + i%(m.Cfg.NVocab-1))
	}
	type side struct {
		g    *gpu.GPU
		s    *engine.Instance
		tile int
	}
	open := func(off bool) (*side, error) {
		opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithBudget(vram), gpu.WithDeviceTune(gpu.TuneOff)}
		opts = append(opts, gpuOptions()...)
		if off {
			opts = append(opts, gpu.WithoutLdMatrix())
		}
		g, err := gpu.OpenWith(opts...)
		if err != nil {
			return nil, err
		}
		s, err := engine.NewInstance(m, p+4, io...)
		if err != nil {
			g.Close()
			return nil, err
		}
		if err := s.SetDevice(g); err != nil {
			s.Close()
			g.Close()
			return nil, err
		}
		if s.GPULayers() != m.Cfg.NLayer {
			err := fmt.Errorf("the arm placed %d of %d blocks: %s", s.GPULayers(), m.Cfg.NLayer, g.Err())
			s.Close()
			g.Close()
			return nil, err
		}
		return &side{g: g, s: s, tile: g.Stats().CollectiveTiles}, nil
	}
	a, err := open(false)
	if err != nil {
		return err
	}
	defer func() { a.s.Close(); a.g.Close() }()
	b, err := open(!aa)
	if err != nil {
		return err
	}
	defer func() { b.s.Close(); b.g.Close() }()
	if a.tile == 0 {
		return fmt.Errorf("the shipping arm formed no collective operand load on %s: either the device has none "+
			"(then there is nothing to measure) or JITLLM_GPU_LDMATRIX turned it off", a.g.Name())
	}
	if !aa && b.tile != 0 {
		return fmt.Errorf("the arm asked to form word loads formed %d collective loads", b.tile)
	}
	run := func(s *engine.Instance) func(int) {
		return func(iters int) {
			for i := 0; i < iters; i++ {
				s.Reset()
				if _, err := s.Prefill(ids); err != nil {
					panic(err)
				}
			}
		}
	}
	names := [2]string{"collective operand loads", "word operand loads"}
	if aa {
		names[1] = "collective operand loads (again)"
	}
	r := bench.AB(bench.Case{Name: names[0], Fn: run(a.s)}, bench.Case{Name: names[1], Fn: run(b.s)}, rounds, 1)
	fmt.Printf("\n%d blocks on device, prompt of %d tokens\n", a.s.GPULayers(), p)
	fmt.Printf("A: %d collective operand loads formed, B: %d\n", a.tile, b.tile)
	fmt.Printf("A %.1f tok/s, B %.1f tok/s\n",
		float64(p)/r.AMedian.Seconds(), float64(p)/r.BMedian.Seconds())
	fmt.Printf("%s\n", r)
	return nil
}

// prefillDiff is the gate on the batched device prefill.
//
// It diffs the device against itself, batched against per-token, not against
// the host: the two device paths run the same kernels in the same order (the
// mask is -inf and the surplus AttnAcc terms are 0*v), so any row-mapping bug
// is a wide-margin disagreement rather than a tie.
//
// It keeps decoding after the prompt, teacher-forced from a fixed token
// stream, because a chunk writes ntok rows of K and V but returns one row of
// logits; decode reads every position the chunk wrote.
//
// The length is deliberately not a multiple of the batch width: the ragged last
// chunk writes K and V past the prompt, and decode must overwrite them.
func prefillDiff(m *model.Model, io []engine.Option, g *gpu.GPU, ntok, n int) error {
	if ntok < 2 {
		return fmt.Errorf("verify -prefill: want at least 2 tokens")
	}
	// Both splits are pinned to one segment, which removes the two
	// reassociations unrelated to batching and makes the batched path
	// bit-identical to the per-token one; the gate is equality. Set before the
	// first PrepLayer, which is where initScratch reads them.
	os.Setenv("JITLLM_GPU_SPLIT", "1")
	os.Setenv("JITLLM_GPU_ACCSPLIT", "1")
	// Real text, not random ids: a random stream is off-distribution and sits
	// on argmax ties. The text must also vary within a chunk, since identical
	// rows hide a broken row mapping.
	toks := naturalPrompt(m, ntok)
	if len(toks) < ntok {
		return fmt.Errorf("verify -prefill: could only tokenize %d of %d tokens", len(toks), ntok)
	}
	drive := make([]int32, n)
	for i := range drive {
		drive[i] = toks[(i*29)%len(toks)]
	}

	arm := func(noBatch bool) ([][]float32, error) {
		g.NoBatch = noBatch
		s, err := engine.NewInstance(m, ntok+n+16, io...)
		if err != nil {
			return nil, err
		}
		defer s.Close()
		if err := s.SetDevice(g); err != nil {
			return nil, err
		}
		// Hand the blocks back before the next arm: a tier holds one KV cache
		// per block, and a second instance's PrepLayer would decline on budget.
		defer s.SetGPULayers(0)
		if s.GPULayers() == 0 {
			return nil, fmt.Errorf("verify -prefill: the device took no blocks: %s", g.Err())
		}
		out := make([][]float32, 0, n+1)
		keep := func(l []float32) { out = append(out, append([]float32(nil), l...)) }
		l, err := s.Prefill(toks)
		if err != nil {
			return nil, fmt.Errorf("%w (device: %s)", err, g.Err())
		}
		keep(l)
		for i := 0; i < n; i++ {
			if l, err = s.Forward(drive[i]); err != nil {
				return nil, err
			}
			keep(l)
		}
		return out, nil
	}
	batched, err := arm(false)
	if err != nil {
		return err
	}
	perTok, err := arm(true)
	if err != nil {
		return err
	}
	// The control is the per-token arm run twice; it must be bit-identical,
	// or nothing here is measurable.
	control, err := arm(true)
	if err != nil {
		return err
	}
	g.NoBatch = false

	top2 := func(l []float32) (int32, float64) {
		bi, best, second := int32(0), l[0], float32(math.Inf(-1))
		for j, v := range l[1:] {
			if v > best {
				best, second, bi = v, best, int32(j+1)
			} else if v > second {
				second = v
			}
		}
		return bi, float64(best - second)
	}
	// decided counts flips where the model was NOT undecided: the winning
	// margin was wider than the whole perturbation at that position, so no
	// amount of rounding could have moved it.
	decided := 0
	cmp := func(label string, x, y [][]float32, show bool) (int, float64) {
		worst, bad := 0.0, 0
		for i := range x {
			a, b := x[i], y[i]
			d := 0.0
			for j := range a {
				if e := math.Abs(float64(a[j] - b[j])); e > d {
					d = e
				}
			}
			if d > worst {
				worst = d
			}
			ai, am := top2(a)
			bi, bm := top2(b)
			if ai != bi {
				if am > d && bm > d {
					decided++
				}
				if show && bad < 5 {
					where := "prompt"
					if i > 0 {
						where = fmt.Sprintf("decode %d", i-1)
					}
					fmt.Printf("  %s %s: %d (margin %.3g) vs %d (margin %.3g), max|dlogit| %.3g\n",
						label, where, ai, am, bi, bm, d)
				}
				bad++
			}
		}
		return bad, worst
	}
	bad, worst := cmp("batched", batched, perTok, true)
	cbad, cworst := cmp("control", perTok, control, false)
	fmt.Printf("\nprefill %d tok + %d decode, splits pinned to 1\n", ntok, n)
	fmt.Printf("  batched vs per-token   %d/%d disagree, max|dlogit| %.3g\n", bad, len(batched), worst)
	fmt.Printf("  per-token vs itself    %d/%d disagree, max|dlogit| %.3g   CONTROL\n", cbad, len(control), cworst)
	if cworst != 0 {
		return fmt.Errorf("the control is not bit-identical (max|dlogit| %g), so nothing here is measurable", cworst)
	}
	// The bar depends on the arithmetic the batched path ran. Without binary16
	// operands it is bit equality. Matrix-instruction attention scores and
	// matvecs that read the activation as binary16 (GemmTile, sm_70's twins)
	// cannot match the int8 per-token path exactly, so there the bar is token
	// ids and a bounded max|dlogit|.
	if st := g.Stats(); st.MatrixPart(nn.EveryPart) == 0 && st.AttendPart(nn.EveryPart) == 0 {
		if worst != 0 {
			return fmt.Errorf("batched prefill is not bit-identical to per-token: max|dlogit| %g, %d/%d argmax flips",
				worst, bad, len(batched))
		}
		return nil
	}
	fmt.Printf("  (the batched path runs binary16 operands -- the scores on the matrix\n" +
		"   instruction or the matvecs on binary16 activations -- so the bar is token\n" +
		"   ids and a bounded max|dlogit|, not equality)\n")
	// A flip counts only when the winning margin exceeds the whole
	// perturbation at that position; narrower flips are ties.
	if decided > 0 {
		return fmt.Errorf("binary16 prefill changed %d token ids on a WIDE margin, "+
			"which rounding cannot explain", decided)
	}
	if bad > 0 {
		fmt.Printf("  %d/%d ids differ, every one of them on a margin narrower than the\n"+
			"   perturbation at that position -- ties, not defects\n", bad, len(batched))
	}
	// Far past the per-token arm's own float32 rounding band: a wrong
	// fragment, not a rounding.
	if worst > 8 {
		return fmt.Errorf("binary16 prefill moved a logit by %g, which is past rounding", worst)
	}
	return nil
}

// naturalPrompt returns at least n token ids of ordinary prose, tokenized by
// the model's own vocabulary so the ids are ones it has actually seen together.
// Falls back to a strided walk of the vocabulary where the file carries no
// usable tokenizer.
func naturalPrompt(m *model.Model, n int) []int32 {
	const para = "The city grew along the river, and every spring the water rose " +
		"until the bridges were islands. Merchants kept their ledgers on the upper " +
		"floors. A clerk named Aldis counted barrels of salt, wool, and dried fish, " +
		"and wrote the totals in a small hand that nobody else could read. In winter " +
		"the ice held long enough for carts to cross, and the tolls were collected " +
		"on the far bank by a man who never gave change. "
	if m.Vocab != nil {
		text := ""
		for len(text) < n*8 {
			text += para
		}
		if ids := m.Vocab.Encode(text, true); len(ids) >= n {
			return ids[:n]
		}
	}
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(1 + (i*7919)%(m.Cfg.NVocab-1))
	}
	return out
}

// isFinite is the guard every logit comparison in this file needs before it
// subtracts: an Inf or a NaN makes every ordering test below silently false.
func isFinite(v float32) bool {
	f := float64(v)
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

// forcedDiff drives both tiers with the same token ids (the CPU's argmax) and
// compares the logits at every position. Two free-running chains cannot
// localise a disagreement: one tie broken differently changes every later id.
// Per position, the margin between the top two logits says whether a flip is a
// computation error or a tie.
func forcedDiff(m *model.Model, io []engine.Option, g *gpu.GPU, n int, doMigrate bool, band float64) error {
	cs, err := engine.NewInstance(m, n+16, io...)
	if err != nil {
		return err
	}
	defer cs.Close()
	gs, err := engine.NewInstance(m, n+16, io...)
	if err != nil {
		return err
	}
	defer gs.Close()
	if err := gs.SetDevice(g); err != nil {
		return err
	}

	top2 := func(l []float32) (int32, float64) {
		bi, best, second := int32(0), l[0], float32(math.Inf(-1))
		for j, v := range l[1:] {
			if v > best {
				best, second, bi = v, best, int32(j+1)
			} else if v > second {
				second = v
			}
		}
		return bi, float64(best - second)
	}

	// -migrate moves the seam while the chains are compared, since a stale KV
	// cache or a replayed graph over freed buffers yields plausible logits. The
	// pattern walks the seam down to zero and back up to where it started.
	//
	// This instance's own placement is printed: a full card can give this second
	// Instance fewer blocks than the benchmark session.
	full := gs.GPULayers()
	fmt.Printf("  teacher-forced arm: %d block(s) on the device, runs %v\n",
		full, gs.DeviceBlocks())
	migrate := func(i int) {
		if !doMigrate || full == 0 || i == 0 || i%4 != 0 {
			return
		}
		steps := []int{full / 2, 0, full / 2, full}
		want := steps[(i/4-1)%len(steps)]
		got := gs.SetGPULayers(want)
		fmt.Printf("  pos %d: seam -> %d blocks (asked %d)\n", i, got, want)
	}

	// Start at the model's own BOS, not id 1 (which is <eos> on gemma): an
	// off-distribution first token is ill-conditioned and amplifies legitimate
	// rounding at every later position.
	tok, bad, ties := int32(1), 0, 0
	if m.Vocab != nil && m.Vocab.BOS >= 0 && int(m.Vocab.BOS) < m.Cfg.NVocab {
		tok = m.Vocab.BOS
	}
	worst := 0.0
	// Every position's error is kept, not just the flips: its shape tells a
	// cache written wrong once (diverges and stays) from a scratch read before
	// it is written (alternates).
	trace := make([]float64, 0, n)
	for i := 0; i < n; i++ {
		migrate(i)
		cl, err := cs.Forward(tok)
		if err != nil {
			return err
		}
		gl, err := gs.Forward(tok)
		if err != nil {
			return err
		}
		// Non-finite first: math.Abs(NaN) > d is false, so a NaN row would
		// score max|dlogit| 0. A non-finite logit is a hard failure.
		for j := range cl {
			if !isFinite(cl[j]) || !isFinite(gl[j]) {
				return fmt.Errorf("pos %d: logit %d is non-finite (cpu %v, gpu %v) -- "+
					"a NaN row scores max|dlogit| 0 here, so this must fail before the diff",
					i, j, cl[j], gl[j])
			}
		}
		d := 0.0
		for j := range cl {
			if e := math.Abs(float64(cl[j] - gl[j])); e > d {
				d = e
			}
		}
		if d > worst {
			worst = d
		}
		trace = append(trace, d)
		ci, cm := top2(cl)
		gi, gm := top2(gl)
		if ci != gi {
			// A flip is a tie when the CPU's gap between the two candidates is
			// within the error on exactly those two logits: device reduction
			// order legitimately moves logits, more so across a deep seam.
			// band anchors it: without a ceiling on movement, a device wrong
			// everywhere would explain every flip.
			gap := math.Abs(float64(cl[ci] - cl[gi]))
			moved := math.Abs(float64(gl[ci]-cl[ci])) + math.Abs(float64(gl[gi]-cl[gi]))
			tie := band > 0 && gap <= moved && moved <= band
			if tie {
				ties++
			} else {
				bad++
			}
			if ties+bad <= 5 {
				what := "DISAGREES"
				if tie {
					what = "tie"
				}
				fmt.Printf("  pos %d: %s -- cpu %d (margin %.3g), gpu %d (margin %.3g), "+
					"gap %.3g against %.3g of movement on those two, max|dlogit| %.3g\n",
					i, what, ci, cm, gi, gm, gap, moved, d)
			}
		}
		tok = ci // the CPU drives BOTH chains, so position i+1 sees one input
	}
	if doMigrate && full > 0 {
		// Regrow the whole prefix twice from empty, cold and prewarmed; the
		// difference is the stall a service feels when it takes memory back.
		regrow := func(prewarm bool) time.Duration {
			gs.SetGPULayers(0)
			g.DropStage()
			if prewarm {
				<-gs.PrewarmGPU(full)
			}
			t0 := time.Now()
			gs.SetGPULayers(full)
			return time.Since(t0)
		}
		cold := regrow(false)
		warm := regrow(true)
		fmt.Printf("\nregrow to %d blocks:  cold %.0f ms   prewarmed %.0f ms   (%.2fx)\n",
			full, float64(cold.Microseconds())/1000, float64(warm.Microseconds())/1000,
			float64(cold)/float64(warm))
	}
	if worst > 0 {
		fmt.Printf("\nmax|dlogit| by position:")
		for i, d := range trace {
			if i%8 == 0 {
				fmt.Printf("\n  %3d:", i)
			}
			fmt.Printf(" %8.3g", d)
		}
		fmt.Println()
	}
	how := "no -dlogit band, so every flip counts"
	if band > 0 {
		how = fmt.Sprintf("against a %.3g band", band)
	}
	fmt.Printf("\nteacher-forced: %d/%d positions disagree, %d tie(s) inside the "+
		"arithmetic, max|dlogit| %.3g %s\n", bad, n, ties, worst, how)
	if bad > 0 {
		return fmt.Errorf("%d/%d positions disagree", bad, n)
	}
	// The size is checked even when no argmax moved: a device wrong everywhere
	// still picks the same token when margins are wide.
	if band > 0 && worst > band {
		return fmt.Errorf("max|dlogit| %.3g is outside the %.3g band, so the two "+
			"tiers are not running the same arithmetic however the argmaxes fell "+
			"(-dlogit raises it)", worst, band)
	}
	return nil
}

// benchRun generates n tokens greedily and returns the decode rate. The first
// few tokens are discarded: codegen, tuning, weight upload and first-touch page
// faults are not per-token costs. Correctness is forcedDiff's job, not this
// one's -- a free-running chain is the right thing to TIME and the wrong thing
// to DIFF.
func benchRun(m *model.Model, io []engine.Option, dev *gpu.GPU, n int) float64 {
	s, err := engine.NewInstance(m, n+16, io...)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 0
	}
	defer s.Close()
	if dev != nil {
		if err := s.SetDevice(dev); err != nil {
			panic(err)
		}
	}
	tok := int32(1)
	const warm = 8
	firstBad := -1
	var start time.Time
	for i := 0; i < warm+n; i++ {
		if i == warm {
			start = time.Now()
		}
		logits, err := s.Forward(tok)
		if err != nil {
			panic(err)
		}
		// v > best is false for NaN, so a NaN row would leave the argmax at 0
		// and report an ordinary rate. Say so.
		if !isFinite(logits[0]) && firstBad < 0 {
			firstBad = i
			fmt.Printf("  ! the benchmark arm is NON-FINITE from position %d; "+
				"the rate below is the speed of computing NaN\n", i)
		}
		best, bi := logits[0], int32(0)
		for j, v := range logits {
			if v > best {
				best, bi = v, int32(j)
			}
		}
		tok = bi
	}
	return float64(n) / time.Since(start).Seconds()
}

// abRun runs a paired A/B of `which`, interleaved in one process on one instance,
// starting at a context depth of `depth`. Depth matters for attention arms,
// which are a small share of a token at short context.
//
// The state is sized for the whole run rather than reset back to depth,
// because re-prefilling to depth would be timed as part of an arm.
func abRun(m *model.Model, io []engine.Option, g *gpu.GPU, which string, n, rounds, depth int) {
	s, err := engine.NewInstance(m, depth+rounds*n*2+16, io...)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return
	}
	defer s.Close()
	// attnchunk and attnpair compare host attention layouts, which do not run
	// at all with the blocks on a device; every other arm needs the device.
	hostArm := which == "attnchunk" || which == "attnpair"
	if !hostArm {
		if err := s.SetDevice(g); err != nil {
			panic(err)
		}
		if s.GPULayers() == 0 {
			panic(fmt.Errorf("the device took no blocks; there is nothing to compare"))
		}
	}
	if depth > 0 {
		ids := make([]int32, depth)
		for i := range ids {
			ids[i] = int32(1 + i%(m.Cfg.NVocab-1))
		}
		if _, err := s.Prefill(ids); err != nil {
			panic(err)
		}
	}
	lim := s.MaxSeq() - 2
	// The context grows over the A/B; -depth is where it starts. For a
	// measurement at a depth, keep rounds*n*2 small against depth.
	fmt.Printf("  context runs %d..%d over the whole A/B (-depth is the START)\n",
		depth, min(depth+rounds*n*2, lim))
	runOn := func(s *engine.Instance, iters int) {
		tok := int32(1)
		for i := 0; i < iters; i++ {
			logits, err := s.Forward(tok)
			if err != nil {
				panic(err)
			}
			best, bi := logits[0], int32(0)
			for j, v := range logits {
				if v > best {
					best, bi = v, int32(j)
				}
			}
			tok = bi
			// Only when the cache is actually full (the state is sized so it
			// is not); the depth is then restored.
			if s.Pos() >= lim {
				s.Reset()
				if depth > 0 {
					ids := make([]int32, depth)
					for j := range ids {
						ids[j] = int32(1 + j%(m.Cfg.NVocab-1))
					}
					if _, err := s.Prefill(ids); err != nil {
						panic(err)
					}
				}
			}
		}
	}
	step := func(iters int) { runOn(s, iters) }
	var a, b bench.Case
	switch which {
	case "regs":
		// B is a second tier on the same card whose every CUDA kernel is
		// capped at JITLLM_AB_MAXREGS registers (.maxnreg), with an instance of
		// its own. 0 caps nothing, which makes this the A/A self-control: two
		// tiers, two instances, the same kernels.
		maxRegs, _ := strconv.Atoi(os.Getenv("JITLLM_AB_MAXREGS"))
		g2, err := gpu.OpenWith(append([]gpu.Option{gpu.WithDevices("cuda:0"),
			gpu.WithDeviceTune(gpu.TuneOff)}, append(gpuOptions(), gpu.WithCUDAMaxRegs(maxRegs))...)...)
		if err != nil {
			panic(err)
		}
		defer g2.Close()
		s2, err := engine.NewInstance(m, depth+rounds*n*2+16, io...)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return
		}
		defer s2.Close()
		if err := s2.SetDevice(g2); err != nil {
			panic(err)
		}
		if s2.GPULayers() != s.GPULayers() {
			panic(fmt.Errorf("the capped tier took %d blocks and the shipped one %d: not one comparison",
				s2.GPULayers(), s.GPULayers()))
		}
		if depth > 0 {
			ids := make([]int32, depth)
			for i := range ids {
				ids[i] = int32(1 + i%(m.Cfg.NVocab-1))
			}
			if _, err := s2.Prefill(ids); err != nil {
				panic(err)
			}
		}
		a = bench.Case{Name: "shipped registers", Fn: step}
		b = bench.Case{Name: fmt.Sprintf("capped at %d registers", maxRegs), Fn: func(it int) { runOn(s2, it) }}
	case "attnchunk":
		// Needs -depth to mean anything. With GQA, adjacent query heads share
		// a kv head; one head per task scatters them across workers.
		// JITLLM_AB_CHUNK sets B's width: only chunk == gqa puts a whole
		// sharing group on one worker, at a cost in parallelism.
		bc := 2
		if v := os.Getenv("JITLLM_AB_CHUNK"); v != "" {
			if k, err := strconv.Atoi(v); err == nil && k > 0 {
				bc = k
			}
		}
		a = bench.Case{Name: "1 head per task", Fn: func(it int) { s.SetAttnChunk(1); step(it) }}
		b = bench.Case{Name: fmt.Sprintf("%d heads per task", bc), Fn: func(it int) { s.SetAttnChunk(bc); step(it) }}
	case "kvlayout":
		// The KV layout is baked at NewInstance, so it cannot be alternated
		// inside one Instance. This case exists only to say so.
		panic(fmt.Errorf("use -kvlayout, not -ab kvlayout: the layout is fixed " +
			"when a State is created, so it cannot be alternated inside one"))
	case "attnpair":
		// Both arms at a chunk of 2, which pairing requires, so the only
		// difference is whether one K (and V) load serves two heads.
		//
		// JITLLM_AB_PAIR selects what B shares: 1 scores, 2 accumulate, 3 both.
		bp := 3
		if v := os.Getenv("JITLLM_AB_PAIR"); v != "" {
			if k, err := strconv.Atoi(v); err == nil && k >= 1 && k <= 3 {
				bp = k
			}
		}
		// JITLLM_AB_SHIP=1 makes A the shipping configuration (one head per
		// task, unpaired), which prices the chunk change too. Do not compose
		// the two ratios.
		// JITLLM_AB_PAIR_A sets what A shares, so the marginal value of one
		// half is measured on top of the other (A=2 against B=3 prices scores
		// pairing on top of accumulate pairing).
		ap := -1
		if v := os.Getenv("JITLLM_AB_PAIR_A"); v != "" {
			if k, err := strconv.Atoi(v); err == nil && k >= 0 && k <= 3 {
				ap = k
				if k == 0 {
					ap = -1
				}
			}
		}
		an, ac := fmt.Sprintf("paired(%d), 2 heads/task", ap), 2
		if ap < 0 {
			an = "unpaired, 2 heads/task"
		}
		if os.Getenv("JITLLM_AB_SHIP") != "" {
			an, ac = "shipping: 1 head/task, unpaired", 1
		}
		a = bench.Case{Name: an, Fn: func(it int) { s.SetAttnChunk(ac); s.SetAttnPair(ap); step(it) }}
		b = bench.Case{Name: fmt.Sprintf("paired(%d), 2 heads/task", bp), Fn: func(it int) { s.SetAttnChunk(2); s.SetAttnPair(bp); step(it) }}
	case "head":
		if !s.HeadOnDevice() {
			panic(fmt.Errorf("the device did not take the head; there is nothing to compare"))
		}
		a = bench.Case{Name: "head on cpu", Fn: func(it int) { s.SetHeadOnDevice(false); step(it) }}
		b = bench.Case{Name: "head in the block submission", Fn: func(it int) { s.SetHeadOnDevice(true); step(it) }}
	case "submit":
		// Graphs off on both arms: layersOnce disables capture under
		// PerLayerSubmit, so leaving graphs on would measure two changes at
		// once. The graph's own cost is -ab graph.
		g.NoGraph = true
		a = bench.Case{Name: "one submission per block", Fn: func(it int) { g.PerLayerSubmit = true; step(it) }}
		b = bench.Case{Name: "one submission per token", Fn: func(it int) { g.PerLayerSubmit = false; step(it) }}
	case "graph":
		// Both arms share the CAPTURED graph -- flipping the flag only decides
		// whether the token replays it or reissues the launches -- so no round
		// pays for a capture that the other round caused.
		a = bench.Case{Name: "launch by launch", Fn: func(it int) { g.NoGraph = true; step(it) }}
		b = bench.Case{Name: "one replayed graph", Fn: func(it int) { g.NoGraph = false; step(it) }}
	case "chain":
		// Both arms share the recordings -- a chain's is keyed by every
		// segment's key in order (chainRec), a run's by its own -- so no round
		// pays for a capture the other round caused. The knob decides only
		// whether a card's consecutive runs go as one submission or one each.
		a = bench.Case{Name: "one submission a run", Fn: func(it int) { g.NoChain = true; step(it) }}
		b = bench.Case{Name: "one submission a card", Fn: func(it int) { g.NoChain = false; step(it) }}
	case "chain-aa":
		// The self-control for -ab chain, on the same harness: both arms chain.
		// A row from the arm above is worth nothing until this one reads flat
		// (RULE 2), and it does not transfer between harnesses.
		a = bench.Case{Name: "one submission a card", Fn: func(it int) { g.NoChain = false; step(it) }}
		b = bench.Case{Name: "one submission a card (again)", Fn: func(it int) { g.NoChain = false; step(it) }}
	case "pieces", "pieces-aa":
		// The stretches of a streamed block's cut form replayed against issued
		// launch by launch (gpu.Config.NoPieces), every selection read back
		// mid-block on both arms. Both arms share the recordings, which the
		// flag decides only whether a token replays; -aa runs the replay in both.
		g.CardHits = -1
		off := which == "pieces"
		a = bench.Case{Name: map[bool]string{true: "stretches issued launch by launch", false: "stretches replayed"}[off], Fn: func(it int) { g.NoPieces = off; step(it) }}
		b = bench.Case{Name: map[bool]string{true: "stretches replayed", false: "stretches replayed (again)"}[off], Fn: func(it int) { g.NoPieces = false; step(it) }}
	case "persist":
		// Both arms keep their recording (the graph key carries the arm), so
		// no round pays for the other's capture or composition.
		a = bench.Case{Name: "per-op launches", Fn: func(it int) { g.Persist = false; step(it) }}
		b = bench.Case{Name: "persistent block kernels", Fn: func(it int) { g.Persist = true; step(it) }}
	case "persistdeps":
		// Dependency counters against the per-op path (Config.PersistDeps).
		a = bench.Case{Name: "per-op launches", Fn: func(it int) { g.Persist, g.PersistDeps = false, false; step(it) }}
		b = bench.Case{Name: "dependency-counter block kernels", Fn: func(it int) { g.Persist, g.PersistDeps = true, true; step(it) }}
	case "persistdeps-grid":
		// Dependency counters against grid barriers, both composed.
		a = bench.Case{Name: "grid-barrier block kernels", Fn: func(it int) { g.Persist, g.PersistDeps = true, false; step(it) }}
		b = bench.Case{Name: "dependency-counter block kernels", Fn: func(it int) { g.Persist, g.PersistDeps = true, true; step(it) }}
	case "cardhits", "cardhits-force", "cardhits-aa":
		// A streamed block's step on the card alone, its selection read once
		// the token is through, against the selection read back mid-block
		// (gpu.Config.CardHits): as shipped, or -force on every token; -aa
		// runs the old way in both arms. Each arm's counters are its own,
		// summed over its rounds.
		bOn := map[string]int{"cardhits": 0, "cardhits-force": 1, "cardhits-aa": -1}[which]
		var acc [2]cardCounts
		arm := func(i, on int) func(int) {
			return func(it int) {
				g.CardHits = on
				s0 := g.Stats()
				step(it)
				acc[i].add(s0, g.Stats(), it)
			}
		}
		a = bench.Case{Name: "selections read back mid-block", Fn: arm(0, -1)}
		b = bench.Case{Name: map[bool]string{true: "selections read back mid-block (again)", false: "hits run on the card"}[bOn < 0], Fn: arm(1, bOn)}
		defer func() {
			for i, name := range [2]string{a.Name, b.Name} {
				fmt.Printf("%s: %s\n", name, acc[i])
			}
		}()
	case "spaceclasses", "spaceclasses-aa":
		// The expert page space in a class of slots a page size, against one
		// class of the widest page (gpu.Config.UniformSpace): B is a second
		// tier with an instance of its own on JITLLM_AB_DEVICES (the -devices
		// grammar, a budget included), each arm its own space. -aa lays B
		// out as A, the self-control of the two tiers. Each arm's counters
		// are its own, summed over its rounds.
		spec := os.Getenv("JITLLM_AB_DEVICES")
		if spec == "" {
			panic(fmt.Errorf("-ab %s needs JITLLM_AB_DEVICES, the second tier's devices", which))
		}
		uniform := which == "spaceclasses"
		g2, err := gpu.OpenWith(append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)},
			append(gpuOptions(), gpu.WithConfig(func(c *gpu.Config) { c.UniformSpace = uniform }))...)...)
		if err != nil {
			panic(err)
		}
		defer g2.Close()
		s2, err := engine.NewInstance(m, depth+rounds*n*2+16, io...)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return
		}
		defer s2.Close()
		if err := s2.SetDevice(g2); err != nil {
			panic(err)
		}
		if s2.GPULayers() != s.GPULayers() {
			panic(fmt.Errorf("the second tier took %d blocks and the first %d: not one comparison", s2.GPULayers(), s.GPULayers()))
		}
		if depth > 0 {
			ids := make([]int32, depth)
			for i := range ids {
				ids[i] = int32(1 + i%(m.Cfg.NVocab-1))
			}
			if _, err := s2.Prefill(ids); err != nil {
				panic(err)
			}
		}
		var acc [2]cardCounts
		arm := func(i int, gg *gpu.GPU, si *engine.Instance) func(int) {
			return func(it int) {
				s0 := gg.Stats()
				runOn(si, it)
				acc[i].add(s0, gg.Stats(), it)
			}
		}
		a = bench.Case{Name: "a class of slots a page size", Fn: arm(0, g, s)}
		b = bench.Case{Name: map[bool]string{true: "one class of the widest page", false: "a class of slots a page size (again)"}[uniform], Fn: arm(1, g2, s2)}
		defer func() {
			for i, x := range [2]struct {
				name string
				g    *gpu.GPU
			}{{a.Name, g}, {b.Name, g2}} {
				st := x.g.Stats()
				fmt.Printf("%s: %s; a space of %d slots in %d classes, %d bytes, %d pages held\n", x.name, acc[i], st.SpaceSlots, st.SpaceClasses, st.StreamCacheBytes, st.SpaceHeld)
			}
		}()
	case "gate", "gate-hits", "gate-aa":
		// A streamed block's misses filled behind its page gate
		// (gpu.Config.NoCardGate false) against the old way (CardHits -1),
		// or -hits against the selections read back once the token is
		// through, a miss running the step again (NoCardGate); -aa is the
		// gate in both arms. Each arm counts its own.
		var acc [2]cardCounts
		arm := func(i, hits int, noGate bool) func(int) {
			return func(it int) {
				g.CardHits, g.NoCardGate = hits, noGate
				s0 := g.Stats()
				r0, _ := g.Counters().HostReads()
				d0 := g.Counters().DriverCalls()
				step(it)
				s1 := g.Stats()
				acc[i].add(s0, s1, it)
				acc[i].gates += s1.CardGates - s0.CardGates
				acc[i].missBlocks += s1.MissUpBlocks - s0.MissUpBlocks
				acc[i].gateSecs += s1.GateSecs - s0.GateSecs
				acc[i].missSecs += s1.MissUpSecs - s0.MissUpSecs
				r1, _ := g.Counters().HostReads()
				acc[i].hostReads += int(r1 - r0)
				acc[i].syncs += int(g.Counters().DriverCalls().Syncs - d0.Syncs)
			}
		}
		switch which {
		case "gate":
			a = bench.Case{Name: "selections read back mid-block", Fn: arm(0, -1, false)}
		case "gate-hits":
			a = bench.Case{Name: "hits on the card, misses run again", Fn: arm(0, 0, true)}
		default:
			a = bench.Case{Name: "misses filled behind the gate", Fn: arm(0, 0, false)}
		}
		b = bench.Case{Name: map[bool]string{true: "misses filled behind the gate (again)", false: "misses filled behind the gate"}[which == "gate-aa"], Fn: arm(1, 0, false)}
		defer func() {
			for i, name := range [2]string{a.Name, b.Name} {
				fmt.Printf("%s: %s\n", name, acc[i])
			}
		}()
	case "sync-spin", "sync-block", "sync-yield", "sync-aa":
		// How the host waits for the card (backend.SyncSchedule): the
		// driver's choice in A against one set in B; -aa is the driver's in
		// both. Each arm's waits are counted: the reads back and the syncs.
		bm := map[string]backend.SyncSchedule{"sync-spin": backend.SyncSpin, "sync-block": backend.SyncBlock,
			"sync-yield": backend.SyncYield, "sync-aa": backend.SyncAuto}[which]
		var acc [2]cardCounts
		arm := func(i int, m backend.SyncSchedule) func(int) {
			return func(it int) {
				if n, err := g.SetSyncSchedule(m); err != nil || n == 0 {
					panic(fmt.Errorf("no device took the wait schedule %s (%d): %v", m, n, err))
				}
				s0 := g.Stats()
				r0, _ := g.Counters().HostReads()
				d0 := g.Counters().DriverCalls()
				step(it)
				acc[i].add(s0, g.Stats(), it)
				r1, _ := g.Counters().HostReads()
				acc[i].hostReads += int(r1 - r0)
				acc[i].syncs += int(g.Counters().DriverCalls().Syncs - d0.Syncs)
			}
		}
		a = bench.Case{Name: "waits: " + backend.SyncAuto.String(), Fn: arm(0, backend.SyncAuto)}
		b = bench.Case{Name: "waits: " + bm.String(), Fn: arm(1, bm)}
		defer func() {
			for i, name := range [2]string{a.Name, b.Name} {
				fmt.Printf("%s: %s\n", name, acc[i])
			}
		}()
	case "persist-aa":
		// The A/A self-control for "persist": the same arm twice through the
		// same harness (RULE 2).
		a = bench.Case{Name: "per-op launches", Fn: func(it int) { g.Persist = false; step(it) }}
		b = bench.Case{Name: "per-op launches (again)", Fn: func(it int) { g.Persist = false; step(it) }}
	default:
		panic(fmt.Errorf("jitllm: -ab takes regs, attnchunk, kvlayout, attnpair, head, submit, graph, persist, persistdeps, persistdeps-grid, persist-aa, cardhits, cardhits-force, cardhits-aa, spaceclasses, spaceclasses-aa, sync-spin, sync-block, sync-yield, sync-aa, gate, gate-hits or gate-aa, not %q", which))
	}
	r := bench.AB(a, b, rounds, n)
	fmt.Printf("\n%d blocks on device\n%s\n", s.GPULayers(), r)
	if strings.HasPrefix(which, "persist") {
		st := g.Stats()
		fmt.Printf("persistent: %d launches (%d with dependency counters, %d tile edges) ran %d per-op launches in %d phases; %d built, %d fell back%s\n",
			st.PersistLaunches, st.PersistDepLaunches, st.PersistDepTiles, st.PersistParts, st.PersistPhases, st.PersistCompiles, st.PersistFallbacks,
			map[bool]string{true: "; declined: " + st.PersistWhy, false: ""}[st.PersistWhy != ""])
	}
	if which == "chain" || which == "chain-aa" {
		st := g.Stats()
		fmt.Printf("%d chain(s) over %d run(s) of several scratch sets, %d submission(s) over the whole A/B\n",
			st.Chains, st.ChainRuns, st.Submits)
	}
	if which == "graph" {
		fmt.Printf("%d captures over the whole A/B\n", g.Stats().Captures)
		if e := g.Err(); e != "" {
			fmt.Printf("last device error: %s\n", e)
		}
	}
	if !r.Stable() {
		fmt.Println("rejected: the spread is too wide to decide")
		return
	}
	switch {
	case r.Median > 1.02:
		fmt.Printf("%s wins by %.1f%%\n", r.B, 100*(r.Median-1))
	case r.Median < 0.98:
		fmt.Printf("%s LOSES by %.1f%%\n", r.B, 100*(1-r.Median))
	default:
		fmt.Println("no difference worth the code")
	}
}

// cardCounts is an arm's device counters over its tokens: what a decode
// token costs the host on a model whose experts page.
type cardCounts struct {
	tokens                                                          int
	submits, mid, reads, replays, captures, blocks, resumes, redone int
	steps, clean, hits, misses                                      int
	hostReads, syncs, gates, missBlocks                             int
	// gateSecs and missSecs are what the card waited on a missing block,
	// filled behind its gate or after a mid-block read.
	gateSecs, missSecs float64
	bytes              int64
}

func (c *cardCounts) add(a, b gpu.Stats, tokens int) {
	c.tokens += tokens
	c.submits += b.Submits - a.Submits
	c.mid += b.MidReads - a.MidReads
	c.reads += b.CardReads - a.CardReads
	c.replays += b.Replays - a.Replays
	c.captures += b.Captures - a.Captures
	c.blocks += b.CardBlocks - a.CardBlocks
	c.resumes += b.CardResumes - a.CardResumes
	c.redone += b.CardRedone - a.CardRedone
	c.bytes += b.StreamBytes - a.StreamBytes
	c.steps += b.StreamSteps - a.StreamSteps
	c.clean += b.CleanSteps - a.CleanSteps
	c.hits += b.StreamCacheHits - a.StreamCacheHits
	c.misses += b.StreamCacheMisses - a.StreamCacheMisses
}

func (c cardCounts) String() string {
	n := float64(max(c.tokens, 1))
	per := func(secs float64, k int) float64 { return 1e3 * secs / float64(max(k, 1)) }
	return fmt.Sprintf("per token: %.2f submissions, %.2f selections read mid-block, %.2f logs read, %.2f replays, %.2f captures; "+
		"%.2f blocks on the card, %.3f resumes (%.2f blocks run again); %.0f bytes of experts uploaded; "+
		"%.2f streamed submissions, %.3f every selection held; selections %.4f held; "+
		"%.2f reads back, %.2f syncs, %.2f gates filled (%.3f ms each), %.2f blocks missed after a mid-block read (%.3f ms each) (%d tokens)",
		float64(c.submits)/n, float64(c.mid)/n, float64(c.reads)/n, float64(c.replays)/n, float64(c.captures)/n,
		float64(c.blocks)/n, float64(c.resumes)/n, float64(c.redone)/n, float64(c.bytes)/n,
		float64(c.steps)/n, float64(c.clean)/n, float64(c.hits)/float64(max(c.hits+c.misses, 1)),
		float64(c.hostReads)/n, float64(c.syncs)/n, float64(c.gates)/n, per(c.gateSecs, c.gates),
		float64(c.missBlocks)/n, per(c.missSecs, c.missBlocks), c.tokens)
}
