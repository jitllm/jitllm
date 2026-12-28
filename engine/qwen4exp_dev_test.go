package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestQwen4ExpOnEveryDevice runs each fixture with every block and the head
// on each device present against the host -- the hyper-connections' mixes
// and placements, the sigmoid-gated delta rule over a state slot that carries
// the n-gram tail, the n-gram block, QSA's pooled-key selection and the
// mixture -- on decode and on a prefill chunk.
// Then each violation alone, which the device must run rather than decline.
func TestQwen4ExpOnEveryDevice(t *testing.T) {
	for _, fx := range q4eFixtures() {
		t.Run(fx.name, func(t *testing.T) {
			m, g, openOpts := openQ4E(t, fx.name)
			defer m.Close()
			fixtureOnEveryDeviceWithin(t, m, g, q4eViolations(), 1e-5, openOpts...)
		})
	}
}

// TestQwen4ExpDeviceRunsTheChunkWhole is the device gate's selection check: a
// prompt goes to the device as one batched submission -- every mix, the
// n-gram block and both QSA selections -- and a decode token runs them all
// there too. Without it, a block declined or a chunk replayed a row at a time
// would pass TestQwen4ExpOnEveryDevice as well.
func TestQwen4ExpDeviceRunsTheChunkWhole(t *testing.T) {
	m, g, openOpts := openQ4E(t, "synth-qwen4exp")
	defer m.Close()
	c := m.Cfg
	nl, qsa := c.NLayer, 0
	for li := 0; li < nl; li++ {
		if c.SelectAt(li) {
			qsa++
		}
	}
	ran := 0
	for _, spec := range stepDevices() {
		// A replayed graph issues a token's launches without emitting them,
		// and the counters count emits: graphs off, so every call counts.
		gpux, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec),
			gpu.WithDeviceTune(gpu.TuneOff), gpu.WithConfig(func(c *gpu.Config) { c.NoGraph = true })},
			testTierOpts(t)...)...)
		if err != nil || gpux == nil {
			t.Logf("%s: not present (%v)", spec, err)
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			defer gpux.Close()
			st := testInstance(t, m, len(g.IDs)+2, openOpts...)
			defer st.Close()
			st.SetDeviceLayers(gpux, -1)
			if st.GPULayers() != cardBlocks(m) {
				t.Fatalf("placed %d of %d blocks: %v %v", st.GPULayers(), cardBlocks(m), st.DeviceDeclines(), gpux.Err())
			}
			s0 := gpux.Stats()
			lg, err := st.Prefill(g.IDs)
			if err != nil {
				t.Fatal(err)
			}
			s1 := gpux.Stats()
			if _, err := st.Forward(Greedy(lg)); err != nil {
				t.Fatal(err)
			}
			s2 := gpux.Stats()
			ps0, pd0 := s0.ServedPart(device.ComposedPrompt)
			ps1, pd1 := s1.ServedPart(device.ComposedPrompt)
			bs1, bd1 := s1.ServedPart(device.ComposedBlock)
			bs2, bd2 := s2.ServedPart(device.ComposedBlock)
			t.Logf("prefill of %d: %d composed block steps, %d declined; a decode token: %d, %d (%d QSA blocks)",
				len(g.IDs), ps1-ps0, pd1-pd0, bs2-bs1, bd2-bd1, qsa)
			cb := cardBlocks(m)
			if ps1-ps0 < cb || (ps1-ps0)%cb != 0 || pd1 != pd0 || bs2-bs1 != cb || bd2 != bd1 {
				t.Fatalf("the composer did not serve every block of the prompt and of the decode token on the device")
			}
		})
	}
	if ran == 0 {
		t.Skip("no device on this host")
	}
}

// TestQwen4ExpQSATurnsByTheMarks holds the device's QSA to the host where a
// picture has moved the positions after it (M-RoPE's marks): the pooled keys
// of the blocks past the mark turn by their position plus its delta, a turn
// the device composes from two tables. A mark is set on both arms at
// position 6, ahead of the decode that selects (from position 12), once
// moving the positions back and once forward; each must move the host's
// logits, or the comparison could not see the device ignore it.
func TestQwen4ExpQSATurnsByTheMarks(t *testing.T) {
	m, g, openOpts := openQ4E(t, "synth-qwen4exp")
	defer m.Close()
	const at = 6
	run := func(st *Instance, delta int) [][]float32 {
		var out [][]float32
		for p, id := range g.IDs {
			if p == at && delta != 0 {
				st.markRope(0, at, delta)
			}
			lg, err := st.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, append([]float32(nil), lg...))
		}
		return out
	}
	nmse := func(a, b [][]float32) float64 {
		w := 0.0
		for p := range a {
			var num, den float64
			for i := range a[p] {
				d := float64(a[p][i] - b[p][i])
				num, den = num+d*d, den+float64(a[p][i])*float64(a[p][i])
			}
			w = max(w, num/den)
		}
		return w
	}
	host := func(delta int) [][]float32 {
		st := testInstance(t, m, len(g.IDs)+1, openOpts...)
		defer st.Close()
		return run(st, delta)
	}
	plain := host(0)
	ran := 0
	for _, spec := range stepDevices() {
		gpux, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec),
			gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
		if err != nil || gpux == nil {
			t.Logf("%s: not present (%v)", spec, err)
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			defer gpux.Close()
			for _, delta := range []int{-3, 5} {
				want := host(delta)
				if moved := nmse(plain, want); !(moved > 1e-4) {
					t.Fatalf("delta %d: the mark moves the host's logits by %.3e, which no gate could see", delta, moved)
				}
				st := testInstance(t, m, len(g.IDs)+1, openOpts...)
				st.SetDeviceLayers(gpux, -1)
				if st.GPULayers() != cardBlocks(m) {
					t.Fatalf("placed %d of %d blocks: %v", st.GPULayers(), m.Cfg.NLayer, gpux.Err())
				}
				got := run(st, delta)
				st.Close()
				if w := nmse(want, got); !(w < 1e-6) {
					t.Fatalf("delta %d: worst logit NMSE %.3e against the host", delta, w)
				} else {
					t.Logf("delta %d: worst logit NMSE %.3e", delta, w)
				}
			}
		})
	}
	if ran == 0 {
		t.Skip("no device on this host")
	}
}

// TestBatchSeamMovesCarryEveryRowQwen4Exp is the batch seam gate on
// Qwen3.8-Flash-Next: every move carries each row's linear blocks' state slot
// (the delta rule's and the n-gram block's history after it), its QSA blocks'
// cached rows with the raw indexer key, and the streams across the seam.
func TestBatchSeamMovesCarryEveryRowQwen4Exp(t *testing.T) {
	w := fusedRunsCheck(t, false)
	defer w.done()
	p, ok := existingModel(testmodels.Path("synth-qwen4exp.gguf"))
	if !ok {
		testmodels.Missing(t, "%s", "MODEL MISSING: "+testmodels.Path("synth-qwen4exp.gguf")+
			" (set JITLLM_MODELS to the model directory) -- run "+q4eGoldScript+" (RULE 11)")
	}
	batchSeamMoves(t, p, 1e-3, true, w)
}

// cardBlocks is how many of m's blocks a card takes: every one its front
// end states, the n-gram block's among them, whose table's rows the card
// reads in a call at a time.
func cardBlocks(m *model.Model) int {
	n := 0
	for li := range m.Cfg.NLayer {
		if m.Composing().BlockGraph(li) != nil {
			n++
		}
	}
	return n
}

// TestQwen4ExpPromptsLastRowEndsInTheHead streams the mixtures' experts with
// no cache, every block on the card: a call holds the rows a streamed block's
// pages hold, one, so the prompt runs a row a call and the last carries the
// head. The last block selects its keys and runs in a scratch set of its own
// geometry, apart from the home set that holds the head, so that row is
// folded into the home set for the head, as a chunk folds its last. The
// head on the card is held to the head on the host over the same blocks.
func TestQwen4ExpPromptsLastRowEndsInTheHead(t *testing.T) {
	m, g, openOpts := openQ4E(t, "synth-qwen4exp")
	defer m.Close()
	if !m.Cfg.SelectAt(m.Cfg.NLayer - 1) {
		t.Fatalf("the fixture's last block does not select its keys: the gate needs it in a set of its own")
	}
	ran := 0
	for _, spec := range stepDevices() {
		prefill := func(onCard bool) ([]float32, int) {
			gpux, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff),
				gpu.WithConfig(func(c *gpu.Config) { c.StreamExperts, c.SpacePages = true, -1 })}, testTierOpts(t)...)...)
			if err != nil || gpux == nil {
				return nil, -1
			}
			defer gpux.Close()
			st := testInstance(t, m, len(g.IDs)+2, openOpts...)
			defer st.Close()
			st.SetDeviceLayers(gpux, -1)
			st.SetHeadOnDevice(onCard)
			if st.GPULayers() != cardBlocks(m) || st.HeadOnDevice() != onCard {
				t.Fatalf("placed %d of %d blocks, head on the device %v, want %v: %v %v", st.GPULayers(), cardBlocks(m), st.HeadOnDevice(), onCard, st.DeviceDeclines(), gpux.Err())
			}
			lg, err := st.Prefill(g.IDs)
			if err != nil {
				t.Fatal(err)
			}
			return append([]float32(nil), lg...), gpux.Stats().PromptSplits
		}
		if lg, _ := prefill(false); lg == nil {
			t.Logf("%s: not present", spec)
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			want, _ := prefill(false)
			got, splits := prefill(true)
			if splits == 0 {
				t.Fatalf("the %d-row prompt ran whole: it was not cut to the streamed blocks' rows", len(g.IDs))
			}
			if e, _ := nmse32(want, got); !(e < 1e-5) {
				t.Errorf("the prompt's logits with the head on the card: NMSE %.3e against the head on the host", e)
			}
		})
	}
	if ran == 0 {
		t.Skip("no device on this host")
	}
}

// TestQwen4ExpOneSubmissionPerBlock runs gpu.Config.PerLayerSubmit, the other
// arm of the submission comparison, over the placements that cut a token's
// submissions: every block and the head on the card; half the blocks with
// the head, whose call then carries no block; and the mixtures' experts in a
// page space of one selection a block with their misses priced to the host,
// a step cut at each block whose picks go there. Each arm is held to the host
// on decode and on a prompt, and opens a submission for every block of a
// decode token: a knob no gate ran on such a placement stopped placing one.
func TestQwen4ExpOneSubmissionPerBlock(t *testing.T) {
	m, g, openOpts := openQ4E(t, "synth-qwen4exp")
	defer m.Close()
	cb, mix := cardBlocks(m), mixtureBlocks(m)
	if cb < 2 || mix < 1 {
		t.Fatalf("%d blocks on a card, %d of them mixtures: the gate needs two and one", cb, mix)
	}
	host := func(prefill bool) [][]float32 {
		st := testInstance(t, m, len(g.IDs)+1, openOpts...)
		defer st.Close()
		return submitRun(t, st, g.IDs, prefill)
	}
	want := map[bool][][]float32{false: host(false), true: host(true)}
	ran := 0
	for _, spec := range stepDevices() {
		probe, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || probe == nil {
			t.Logf("%s: not present (%v)", spec, err)
			continue
		}
		probe.Close()
		ran++
		for _, arm := range []submitArm{{"whole", cb, false}, {"seam", cb / 2, false}, {"space", cb, true}} {
			for _, prefill := range []bool{false, true} {
				name := spec + "/" + arm.name + "/decode"
				if prefill {
					name = spec + "/" + arm.name + "/prefill"
				}
				t.Run(name, func(t *testing.T) { arm.run(t, m, spec, g.IDs, want[prefill], prefill, openOpts) })
			}
		}
	}
	if ran == 0 {
		t.Skip("no device on this host")
	}
}

// submitArm is a placement TestQwen4ExpOneSubmissionPerBlock runs one
// submission a block over: blocks on the card with the head, and whether the
// mixtures' experts are in a page space whose misses go to the host.
type submitArm struct {
	name   string
	blocks int
	space  bool
}

// run places m as the arm states on a tier of spec submitting a block at a
// time and holds ids' logits through it to want, the host's.
func (a submitArm) run(t *testing.T, m *model.Model, spec string, ids []int32, want [][]float32, prefill bool, io []Option) {
	opts := append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.PerLayerSubmit, c.FlashRemainders = true, true })}, testTierOpts(t)...)
	if a.space {
		opts = append(append(opts, hostMisses()), streamedSpace(splitSlots(m))...)
		io = append(slices.Clip(io), WithMissedPicks(true))
	}
	g, err := openGPU(t, opts...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	st := testInstance(t, m, len(ids)+1, io...)
	defer st.Close()
	if err := st.SetDeviceLayers(g, a.blocks); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	if st.GPULayers() != a.blocks || !st.HeadOnDevice() {
		t.Fatalf("placed %d of %d blocks, the head on the card %v: %v %s", st.GPULayers(), a.blocks,
			st.HeadOnDevice(), st.DeviceDeclines(), g.Err())
	}
	if s := g.Stats(); a.space && (s.Streaming != mix || s.SpaceBlocks != mix) {
		t.Fatalf("%d of %d mixture blocks streaming, %d in the space: the configuration under test was not selected",
			s.Streaming, mix, s.SpaceBlocks)
	}
	s0 := g.Stats()
	got := submitRun(t, st, ids, prefill)
	s1 := g.Stats()
	if st.GPULayers() != a.blocks {
		t.Fatalf("the run fell to the host (%d blocks left): %s", st.GPULayers(), g.Err())
	}
	// The bounds of the host comparisons these placements have elsewhere:
	// f32's on decode, binary16 tiles' on a prompt (TestQwen4ExpOnEveryDevice),
	// and the card's band where the host runs the missed picks
	// (TestSplitSelectionRunsWhereItsPagesAre).
	bound := 1e-6
	if prefill {
		bound = 1e-5
	}
	if a.space {
		bound = cardBand
	}
	worst := 0.0
	for p := range want {
		e := logitNMSE(got[p], want[p])
		if !(e <= bound) || Greedy(got[p]) != Greedy(want[p]) {
			t.Fatalf("row %d: logit NMSE %.3e (bound %.0e), greedy %d against the host's %d",
				p, e, bound, Greedy(got[p]), Greedy(want[p]))
		}
		worst = max(worst, e)
	}
	// A decode token is a submission a block and one for the head. Without
	// the knob the whole card and the seam take fewer; the space's steps are
	// cut at every block either way.
	subs := s1.Submits - s0.Submits
	if !prefill && subs != (a.blocks+1)*len(ids) {
		t.Fatalf("%d submissions over %d tokens of %d blocks and the head: the knob did not submit a block at a time",
			subs, len(ids), a.blocks)
	}
	if a.space && !prefill && s1.SplitMisses == s0.SplitMisses {
		t.Fatalf("no pick went to the host: no step was cut at a block")
	}
	t.Logf("%d of %d blocks and the head, %d submissions, worst NMSE %.3e", a.blocks, cardBlocks(m), subs, worst)
}

// submitRun is ids through st: each position's logits, teacher-forced, or
// the prompt's last row's.
func submitRun(t *testing.T, st *Instance, ids []int32, prefill bool) [][]float32 {
	t.Helper()
	if prefill {
		lg, err := st.Prefill(ids)
		if err != nil {
			t.Fatal(err)
		}
		return [][]float32{slices.Clone(lg)}
	}
	var out [][]float32
	for _, id := range ids {
		lg, err := st.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, slices.Clone(lg))
	}
	return out
}
