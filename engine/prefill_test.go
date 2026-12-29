//go:build amd64 || arm64

package engine

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/nn"
)

// TestPrefillMatchesForward is the gate for the whole batched path.
//
// Prefill must leave the session in EXACTLY the state a loop of Forward calls
// would: the same logits for the last token, the same position, and -- the part
// that actually catches bugs -- a KV cache that makes subsequent decode produce
// identical tokens. Attention is the one op the batch cannot flatten, because
// token i may only see positions up to p0+i, and an off-by-one there does not
// crash; it silently lets a token attend to its own future and produces fluent,
// wrong text.
func TestPrefillMatchesForward(t *testing.T) { prefillMatchesForward(t) }

// prefillMatchesForward is TestPrefillMatchesForward with opts on every model it opens.
func prefillMatchesForward(t *testing.T, opts ...Option) {
	path := benchModel(t)
	// On the float forms Prefill differs from a Forward loop by the forms'
	// folding order alone, so this mode holds them to floatFormsNMSE, a bar
	// far below what a wrong position or mask reads.
	t.Run("no-gemm", func(t *testing.T) {
		prefillVsForward(t, path, true, opts...)
	})
	// The float forms without the GEMM option, held the same way. The
	// shipping int8 forms are left to the NMSE tripwire.
	t.Run("exact-gemm", func(t *testing.T) {
		prefillVsForwardOpts(t, path, true, append([]Option{withCPUFloat()}, opts...)...)
	})
	t.Run("shipped", func(t *testing.T) {
		prefillVsForward(t, path, false, opts...)
	})
	// The prompt and the forward loop both on the composed CPU's blocks --
	// the prompt's rows through its form of several rows -- held to the
	// shipped mode's bar.
	t.Run("composed-cpu", func(t *testing.T) {
		// Models the composer serves every block of on the CPU
		// (cpuServedModels), not the bench model, which may be one it
		// declines by name, and the mixtures, whose prompts' calls hold the
		// experts their rows pick.
		for _, file := range append([]string{"Qwen3-0.6B-Q8_0.gguf"}, cpuMixtureRowsModels()...) {
			t.Run(file, func(t *testing.T) {
				instOpts := opts
				m, err := model.Open(jlmOf(t, testmodels.Path(file)))
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				var states []*Instance
				prefillVsForwardModel(t, m, false, 0, func(s *Instance) { states = append(states, s) }, instOpts...)
				served := 0
				for _, s := range states {
					n, d := s.Account(nn.CPU).Steps.Of(nn.ComposedBlock)
					served += n
					for i, k := range d {
						if k > 0 {
							t.Errorf("%d block steps declined: %s (%v)", k, nn.DeclineName(i), s.Account(nn.CPU).FormErr)
						}
					}
				}
				if served == 0 || len(states) == 0 {
					t.Fatalf("the composed CPU served %d block steps over %d sessions: this arm ran nothing", served, len(states))
				}
				t.Logf("composed CPU: %d block steps served over %d sessions, the prompts' and the decodes'", served, len(states))
			})
		}
	})
	// On each device, both sessions on one tier: the composer serving the
	// decode's blocks, the prompt's at the chunk's rows and the head
	// (ComposedPrompt); tinyllama's Q3_K blocks; gemma-3-1b's sliding
	// layers over a prompt past their window, whose rows read the windowed
	// descriptors; and mamba-130m's recurrent blocks, over the whole prompt
	// and over calls of a few rows, where a producer runs in its
	// projection's workgroups for the rows each reads: a state a prompt's
	// call leaves wrong reads at every token after it. The shipped mode's
	// bar: a block whose output a neighbour's held add overwrote, a windowed
	// row that read the whole history, or a call making another tile's rows
	// misses it by orders.
	t.Run("device", func(t *testing.T) {
		arms := prefillCardArms()
		for _, a := range arms {
			if _, ok := existingModel(a.path); !ok {
				testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", a.path)
			}
		}
		for _, dev := range stepDevices() {
			for _, arm := range arms {
				t.Run(dev+"/"+arm.name, func(t *testing.T) {
					prefillOnDevice(t, dev, arm)
				})
			}
		}
	})
}

// prefillArm is a model the device arm of TestPrefillMatchesForward holds
// to its own Forward loop on a card: its prompt past its sliding window
// where windows, of at least least tokens, cut to rows tokens where rows is
// not 0, and its whole prompt's attention on the matrix unit where it
// attends. Its calls are of at most chunk rows, 64 where chunk is 0;
// vector says its projections at that width are the vector band's on an
// sm_70 card.
type prefillArm struct {
	name, path               string
	windows, attends, vector bool
	rows, least, chunk       int
}

// recurrentPromptRows is the recurrent arm's least prompt. mamba-130m's
// projections are narrow: an sm_70 card's composer prices its calls of 64
// rows below the matrix unit's tiles and runs them in the vector band, and
// a call of 256 rows is past that band.
const recurrentPromptRows = 256

// prefillCardArms is the device arm's models.
func prefillCardArms() []prefillArm {
	llama, gemma := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"), testmodels.Path("gemma-3-1b-it-Q4_K_M.gguf")
	tiny, mamba := testmodels.Path("tinyllama-1.1b-q3_K_M.gguf"), testmodels.Path("mamba/mamba-130m-hf.Q8_0.gguf")
	arms := []prefillArm{{name: "composed", path: llama, attends: true}, {name: "windowed", path: gemma, windows: true, attends: true},
		{name: "tinyllama composed", path: tiny, attends: true}, {name: "recurrent", path: mamba, least: recurrentPromptRows, vector: true},
		{name: "recurrent/256-row calls", path: mamba, least: recurrentPromptRows, chunk: 256}}
	for _, rows := range []int{2, 5, 9} {
		arms = append(arms, prefillArm{name: fmt.Sprintf("recurrent/%d rows", rows), path: mamba, rows: rows})
	}
	return arms
}

// prefillOnCard opens arm's model and a tier of device dev, opts beside the
// arm's own, and reads Prefill against a Forward loop there: both sessions
// on the one tier, every block on it.
func prefillOnCard(t *testing.T, dev string, arm prefillArm, opts ...gpu.Option) (*model.Model, *gpu.GPU, prefillReading) {
	m, err := model.Open(jlmOf(t, arm.path))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	minTok := 0
	if arm.windows {
		if windowOf(m) == 0 {
			t.Fatalf("%s states no sliding window: this arm would read no windowed descriptor", arm.path)
		}
		minTok = windowOf(m) + 96
	}
	minTok = max(minTok, arm.least)
	// JITLLM_TEST_MINTOK lengthens the prompt to at least that many tokens,
	// which JITLLM_TEST_NTOK then cuts to the length a run holds.
	if k, err := strconv.Atoi(os.Getenv("JITLLM_TEST_MINTOK")); err == nil && k > minTok {
		minTok = k
	}
	// The prompt goes in chunks of at most chunk rows: the device reserves
	// and warms the widths up to it, each a form of the composer's.
	chunk := 64
	if arm.chunk > 0 {
		chunk = arm.chunk
	}
	opts = append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.PromptRows = chunk })}, opts...)
	g, err := openGPU(t, append(opts, testTierOpts(t)...)...)
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	t.Cleanup(func() { g.Close() })
	r := measurePrefill(t, m, minTok, arm.rows, chunk, func(s *Instance) {
		// A device that fails is an error here, never a sequence finished at home.
		s.SetDeviceFallback(false)
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if s.GPULayers() != m.Cfg.NLayer {
			t.Fatalf("%s took %d of %d blocks: %s", dev, s.GPULayers(), m.Cfg.NLayer, g.Err())
		}
	})
	return m, g, r
}

// prefillOnDevice is prefillVsForward on device dev (prefillOnCard): the
// composer served every prompt block step it was asked for.
func prefillOnDevice(t *testing.T, dev string, arm prefillArm) {
	const parts = nn.ComposedBlock | nn.ComposedHead | nn.ComposedPrompt
	m, g, r := prefillOnCard(t, dev, arm)
	r.hold(t, false)
	composedRan(t, parts, nil, g)
	st := g.Stats()
	np, dp := st.ServedPart(nn.ComposedPrompt)
	if per := m.Cfg.NLayer; np == 0 || np%per != 0 || dp != 0 {
		t.Fatalf("the composer served %d block steps of the prompt, %d of a chunk, and declined %d", np, per, dp)
	}
	if hs, hd := st.ServedPart(nn.ComposedHead); hs == 0 || hd != 0 {
		t.Fatalf("the composer served the head %d times and declined it %d (%s)", hs, hd, declinesOf(st))
	}
	// A device whose matrix unit takes the composer's tiles runs the whole
	// prompt's projections there; a call of a few rows, or of a width the
	// card's band prices below the tiles, runs in the vector band. Another
	// architecture's band ends at a width of its own.
	mx := st.MatrixPart(nn.ComposedPrompt)
	if arm.vector && strings.Contains(g.Name(), "(sm_70)") && mx != 0 {
		t.Fatalf("%s: the prompt's %d composed block steps ran %d kernels on the matrix unit, "+
			"where the card's band runs calls of this width in the vector form", dev, np, mx)
	}
	if arm.rows == 0 && !arm.vector && strings.HasPrefix(dev, "cuda") && mx == 0 {
		t.Fatalf("%s: the prompt's %d composed block steps ran no kernel on the matrix unit", dev, np)
	}
	// And the prompt's attention, where a block's rows share their first
	// position: every attending block's of these models but a sliding
	// window's.
	at := st.AttendPart(nn.ComposedPrompt)
	if arm.rows == 0 && arm.attends && strings.HasPrefix(dev, "cuda") && at == 0 {
		t.Fatalf("%s: the prompt's %d composed block steps ran no attention on the matrix unit", dev, np)
	}
	t.Logf("the composer served %d block steps of the prompt (%d launches on the matrix unit, %d of them attentions)",
		np, mx+at, at)
}

// prefillVsForward compares Prefill against a Forward loop. exact runs the
// float forms and holds them to floatFormsNMSE; otherwise the NMSE tripwire
// applies.
func prefillVsForward(t *testing.T, path string, exact bool, opts ...Option) {
	if exact {
		prefillVsForwardOpts(t, path, true, append([]Option{withCPUFloat()}, opts...)...)
		return
	}
	prefillVsForwardOpts(t, path, false, opts...)
}

// prefillVsForwardOpts is prefillVsForward with the options that select the
// batched path under test; exact holds them to floatFormsNMSE.
func prefillVsForwardOpts(t *testing.T, path string, exact bool, extra ...Option) {
	// The tuner is pinned so both sessions run the same kernels: it advances
	// on Forward calls and Prefill makes none.
	opts := extra
	instOpts := opts
	m, err := model.Open(jlmOf(t, path))
	if err != nil {
		t.Skip(err)
	}
	defer m.Close()
	prefillVsForwardModel(t, m, exact, 0, nil, instOpts...)
}

// prefillVsForwardModel compares m's Prefill against a Forward loop, each
// session given to attach first where it is not nil, over a prompt of at
// least minTok tokens where minTok is not 0 (measurePrefill), and holds it
// to the bar (prefillReading.hold).
func prefillVsForwardModel(t *testing.T, m *model.Model, exact bool, minTok int, attach func(*Instance), io ...Option) {
	measurePrefill(t, m, minTok, 0, 64, attach, io...).hold(t, exact)
}

// prefillReading is how far a session fed its prompt by Prefill reads from
// one fed it a Forward at a time: the NMSE of the prompt's last logits, the
// decode steps after it both picked alike, and, where they then parted,
// how, and whether either side was surer than the gap between them.
type prefillReading struct {
	nmse      float64
	agreed    int
	parted    string
	confident bool
}

// prefillBound is the bar on the prompt's last logits. On the float forms
// the composed CPU's prompt forms and its decode forms fold a block in
// another order and nothing else (RULE 8: the bar across forms is a band,
// not bit-identity). The shipped GEMM sums a tile where MatVec sums a row,
// and that reassociation compounds over layers (measured up to ~3e-3 across
// models): 1e-2 is a gross-error tripwire, the exact modes the gates with
// teeth.
func prefillBound(exact bool) float64 {
	if exact {
		return floatFormsNMSE
	}
	return 1e-2
}

// misses says r is outside the bar: the last logits past prefillBound (or
// not finite), or a decode step parting with either side surer than the
// gap.
func (r prefillReading) misses(exact bool) bool {
	return !(r.nmse <= prefillBound(exact)) || r.confident
}

// hold fails t where r is outside the bar.
func (r prefillReading) hold(t *testing.T, exact bool) {
	t.Helper()
	switch {
	case exact && !(r.nmse <= floatFormsNMSE):
		t.Errorf("last-token logits: NMSE %.3e on the float forms -- "+
			"prefill and decode differ past their folding order (bound %.0e)", r.nmse, floatFormsNMSE)
	case !exact && !(r.nmse <= prefillBound(false)):
		t.Errorf("last-token logits: NMSE %.3e between Prefill and Forward -- too far to be reassociation", r.nmse)
	}
	t.Logf("last-token logits NMSE %.3e (bound %.0e)", r.nmse, prefillBound(exact))
	switch {
	case r.confident:
		t.Fatal(r.parted)
	case r.parted != "":
		t.Log(r.parted)
	default:
		t.Logf("%d decode steps after prefill agree token for token", r.agreed)
	}
}

// measurePrefill is the reading of m's Prefill against a Forward loop, each
// session given to attach first where it is not nil, over a prompt of at
// least minTok tokens where minTok is not 0, cut to rows tokens where rows
// is not 0.
func measurePrefill(t *testing.T, m *model.Model, minTok, rows, width int, attach func(*Instance), io ...Option) prefillReading {
	t.Helper()
	var err error
	newState := func(n int) *Instance {
		s := testInstance(t, m, n, io...)
		if attach != nil {
			attach(s)
		}
		return s
	}

	// A prompt longer than one chunk, so the cross-chunk causal bound is
	// exercised rather than assumed.
	text := "The capital of France is Paris, and the capital of " +
		"Germany is Berlin, and the capital of Italy is Rome, and the capital " +
		"of Spain is Madrid, and the capital of Portugal is"
	full := m.Vocab.Encode(text, true)
	if minTok > 0 {
		if full = m.Vocab.Encode(strings.Repeat(text+" Lisbon. ", minTok/len(full)+1), true); len(full) < minTok {
			t.Fatalf("%d prompt tokens, %d wanted", len(full), minTok)
		}
		full = full[:minTok]
	}
	n := len(full)
	if rows > 0 && rows < n {
		n = rows
	}
	if v := os.Getenv("JITLLM_TEST_NTOK"); v != "" {
		if k, err := strconv.Atoi(v); err == nil && k > 0 && k <= n {
			n = k
		}
	}
	ids := full[:n]
	t.Logf("prompt is %d tokens, max chunk %d", len(ids), MaxPrefillChunk)

	ref := newState(len(ids) + 40)
	defer ref.Close()
	var want []float32
	for _, id := range ids {
		if want, err = ref.Forward(id); err != nil {
			t.Fatal(err)
		}
	}
	batch := newState(len(ids) + 40)
	defer batch.Close()
	// A long prompt goes in prompts of width tokens, each a chunk of a width
	// the device warmed; one lengthened by JITLLM_TEST_MINTOK goes whole.
	chunk := len(ids)
	if minTok > 0 && os.Getenv("JITLLM_TEST_MINTOK") == "" {
		chunk = width
	}
	var got []float32
	for off := 0; off < len(ids); off += chunk {
		if got, err = batch.Prefill(ids[off:min(off+chunk, len(ids))]); err != nil {
			t.Fatal(err)
		}
	}
	if batch.Pos() != ref.Pos() {
		t.Fatalf("position %d after Prefill, want %d", batch.Pos(), ref.Pos())
	}
	var sse, sy2 float64
	for i := range want {
		d := float64(got[i] - want[i])
		sse += d * d
		sy2 += float64(want[i]) * float64(want[i])
	}
	r := prefillReading{nmse: sse / sy2}

	// The KV cache is the real product of prefill: decode from both sessions
	// and require identical token ids. A wrong cache diverges at step 0 or 1;
	// 16 steps stays short of where rounding-level gaps flip greedy argmaxes.
	const steps = 16
	for i := 0; i < steps; i++ {
		a, b := Greedy(want), Greedy(got)
		if a != b {
			// A flip where both sides won by less than the perturbation
			// between the two logit vectors is the model being undecided; a
			// flip with either side more confident than that is a defect.
			mA, mB, d := margin(want), margin(got), maxAbsDiff(want, got)
			if mA <= d && mB <= d {
				r.parted = fmt.Sprintf("decode step %d: ids diverge (%d vs %d) on margins "+
					"%.4f and %.4f against a %.4f perturbation -- undecided, "+
					"not a defect", i, b, a, mB, mA, d)
				return r
			}
			r.parted, r.confident = fmt.Sprintf("decode step %d: Prefill gave %d (margin %.4f), Forward %d "+
				"(margin %.4f), perturbation %.4f -- too confident to be rounding",
				i, b, mB, a, mA, d), true
			return r
		}
		if want, err = ref.Forward(a); err != nil {
			t.Fatal(err)
		}
		if got, err = batch.Forward(b); err != nil {
			t.Fatal(err)
		}
		r.agreed++
	}
	return r
}

// margin is how far the argmax won by: the gap to the runner-up.
func margin(l []float32) float64 {
	best, second := float32(math.Inf(-1)), float32(math.Inf(-1))
	for _, v := range l {
		if v > best {
			best, second = v, best
		} else if v > second {
			second = v
		}
	}
	return float64(best - second)
}

// maxAbsDiff is the largest single-logit disagreement between two evaluations
// of the same model -- the size of the perturbation a flip has to beat.
func maxAbsDiff(a, b []float32) float64 {
	d := 0.0
	for i := range a {
		if x := math.Abs(float64(a[i] - b[i])); x > d {
			d = x
		}
	}
	return d
}

// TestSlidingWindowIsHonouredEverywhere: a local layer must attend to the same
// keys in Prefill, ForwardBatch and Forward. It checks the window arithmetic the
// three paths share on a synthetic config with alternating local and global
// layers.
func TestSlidingWindowIsHonouredEverywhere(t *testing.T) {
	const window = 8
	wins := []int{window, 0, window, 0}
	slide := func(li int) bool { return wins[li] > 0 }
	// The pattern must actually alternate, or every layer is global and the
	// comparison below is between two identical things.
	local, global := 0, 0
	for li := range wins {
		if slide(li) {
			local++
		} else {
			global++
		}
	}
	if local == 0 || global == 0 {
		t.Fatalf("%d local and %d global layer(s): this config cannot show the window "+
			"being applied to some layers and not others", local, global)
	}

	// The window arithmetic the three paths share; decode's form (forward.go)
	// is the reference.
	win := func(li, n int) (w0, an int) { return attnWindow(wins[li], false, n-1) }
	for _, n := range []int{1, 7, 8, 9, 64} {
		for li := range wins {
			w0, an := win(li, n)
			if w0+an != n {
				t.Fatalf("layer %d at n=%d: window [%d,%d) does not end at the current "+
					"position -- a local layer must include the token being generated",
					li, n, w0, w0+an)
			}
			if slide(li) && n > window && an != window {
				t.Fatalf("layer %d at n=%d: local layer read %d keys, want the %d-key window",
					li, n, an, window)
			}
			if !slide(li) && an != n {
				t.Fatalf("layer %d at n=%d: a GLOBAL layer was narrowed to %d keys", li, n, an)
			}
		}
	}
}
