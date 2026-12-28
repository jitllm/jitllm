package engine

import (
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestStepDrawsEachRowsSampler: the rows of a joint step that each draw by
// their own sampler (Run.Draw) -- top-k with top-p, min-p, typical-p, XTC
// and a dynamic temperature, the penalties, the penalties under greedy, and
// with no top-k a draw over the whole row, one cut by top-p and one by min-p
// under the penalties -- beside a greedy row (Run.Argmax), a row wanting its
// logits, a draw of a k past the card's and top-n-sigma, draw on the card:
// each row's token is the one the host's sampler draws, at the same seed,
// from the logits the same step reads back without the draws, and its draw
// stepping alone (StepJoint) is the host's over the logits of the same
// one-row step read back: a step of more rows may run the blocks in another
// form, whose logits differ from a one-row step's in the f32 reduction-order
// band, which moves a draw over a whole row. Every arm is fed the read-back
// arm's tokens. The drawn rows' logits never leave the card: the step reads
// back the row wanting them and the host's draws', four rows of the
// vocabulary, where the read-back step reads every row's; a row with no
// top-k whose survivors pass the card's candidates comes back with its
// logits (nn.RowDraw), and most do not. The violation: the last drawn row
// of each form draws by the first's sampler (rowDrawFault), and the min-p
// row's and the last top-k row's tokens part from their own.
func TestStepDrawsEachRowsSampler(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) { rowDraws(t, m, spec) })
	}
}

// TestRowWalksRunAChunkAtATime is TestStepDrawsEachRowsSampler's step with
// its rows' walks formed at four rows (gpu.Config.RowWalkRows): the seven
// drawn rows run the walk in two chunks and the whole row's walk in one,
// each row's token still the host's draw. The violation: only each walk's
// first chunk runs, and the rows past it keep no token of their own.
func TestRowWalksRunAChunkAtATime(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const walk = 4
	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) {
			st := rowDraws(t, m, spec, gpu.WithConfig(func(c *gpu.Config) { c.RowWalkRows = walk }))
			t.Logf("walks at %d rows: %d rows drawn in %d chunks, %d withheld", st.RowWalkFormed, st.RowWalkDraws, st.RowWalkChunks, st.RowWalksWithheld)
			if st.RowWalkFormed != walk || st.RowWalksWithheld != 0 || st.RowWalkChunks == 0 {
				t.Fatalf("the walks formed at %d rows, %d withheld, %d chunks run: want them at %d rows, a step's rows in chunks",
					st.RowWalkFormed, st.RowWalksWithheld, st.RowWalkChunks, walk)
			}
		})
	}
}

// rowDrawSamplers are the gate's rows: nil for the greedy row and the row
// wanting its logits, which the gate draws on the host at hostRow's
// sampler.
func rowDrawSamplers() []*Sampler {
	return []*Sampler{
		{Temp: 0.8, TopK: 40, TopP: 0.95, Seed: 11},
		{Temp: 1.3, TopK: 30, TypicalP: 0.85, XTCProbability: 0.5, XTCThreshold: 0.08, DynatempRange: 0.4, Seed: 12},
		{RepeatPen: 1.3, RepeatLastN: 64},
		{Temp: 0.7, TopK: 10, MinP: 0.05, RepeatPen: 1.2, PresencePen: 0.4, FreqPen: 0.2, Seed: 14},
		nil,
		nil,
		{Temp: 0.9, TopK: 300, Seed: 17},
		{Temp: 0.6, Seed: 18},
		{Temp: 0.8, TopP: 0.95, Seed: 19},
		{Temp: 0.7, MinP: 0.05, RepeatPen: 1.15, RepeatLastN: 64, PresencePen: 0.3, Seed: 20},
		{Temp: 1, TopNSigma: 1, Seed: 21},
	}
}

const (
	argmaxRow = 4
	hostRow   = 5
	// drawnRows is the rows the card draws: every one but the greedy row,
	// the row wanting its logits, the draw of a k past the card's and
	// top-n-sigma's; hostRows the rows the step reads back.
	drawnRows = 7
	hostRows  = 3
	// lastWalkRow and lastCutRow are the rows the violation gives another
	// row's sampler: the last walk, the greedy row, and the last cut row
	// with no top-k.
	lastWalkRow = argmaxRow
	lastCutRow  = 9
)

func rowDraws(t *testing.T, m *model.Model, spec string, tier ...gpu.Option) gpu.Stats {
	g, err := openGPU(t, slices.Concat([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)},
		testTierOpts(t), tier)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	const steps = 10
	vocab := uint64(m.Cfg.NVocab)
	texts := []string{"The capital of France is", "Water boils at a temperature of", "Once upon a time, in a",
		"The clerk counted barrels of salt on the upper floor, and", "def fibonacci(n):", "My favourite colour is",
		"The three primary colours are", "In the morning the market opened with", "She opened the letter and read",
		"The best way to learn a language is", "Rain fell on the roof all night, and"}
	type arm struct {
		sts  []*Instance
		smp  []*Sampler
		next []int32
	}
	open := func(opts ...Option) *arm {
		a := &arm{}
		for i, tx := range texts {
			ids := m.Vocab.Encode(tx, true)
			st := testInstance(t, m, len(ids)+steps+2, append([]Option{WithKVF16(false)}, opts...)...)
			t.Cleanup(func() { st.Close() })
			if err := st.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if st.GPULayers() != m.Cfg.NLayer || !st.HeadOnDevice() {
				t.Skipf("CARD TOO SMALL: %d of %d blocks, head %v -- this gate proved nothing here (%s)",
					st.GPULayers(), m.Cfg.NLayer, st.HeadOnDevice(), g.Err())
			}
			lg, err := st.Prefill(ids)
			if err != nil {
				t.Fatal(err)
			}
			smp := rowDrawSamplers()[i]
			if i == hostRow {
				smp = &Sampler{Temp: 0.9, TopK: 50, Seed: 16}
			}
			if smp != nil {
				smp.Prime(ids)
			}
			a.sts, a.smp, a.next = append(a.sts, st), append(a.smp, smp), append(a.next, Greedy(lg))
		}
		return a
	}
	run := func(a *arm, i int, draw bool) Run {
		r := Run{Instance: a.sts[i], Tokens: a.next[i : i+1], Logits: true, Argmax: draw && i == argmaxRow}
		if draw && i != argmaxRow && i != hostRow {
			r.Draw = a.smp[i]
		}
		return r
	}
	// token is row i's next token after its step: the one the step left,
	// or the host's draw over the logits it handed back.
	token := func(a *arm, i int, lg []float32) int32 {
		if lg == nil {
			tok, ok := a.sts[i].Session.StepArgmax()
			if !ok {
				t.Fatalf("row %d: neither logits nor a token", i)
			}
			return tok
		}
		if a.smp[i] == nil {
			return Greedy(lg)
		}
		tok, err := a.sts[i].Sample(a.smp[i], lg)
		if err != nil {
			t.Fatal(err)
		}
		return tok
	}
	together := func(a *arm, draw bool) ([]int32, uint64) {
		runs := make([]Run, len(a.sts))
		for i := range a.sts {
			runs[i] = run(a, i, draw)
		}
		_, b0 := g.Counters().HostReads()
		out, err := StepRuns(runs)
		if err != nil {
			t.Fatal(err)
		}
		_, b1 := g.Counters().HostReads()
		toks := make([]int32, len(a.sts))
		for i := range a.sts {
			toks[i] = token(a, i, out[i])
		}
		return toks, b1 - b0
	}
	alone := func(a *arm, draw bool) []int32 {
		toks := make([]int32, len(a.sts))
		for i := range a.sts {
			out, err := StepJoint([]Run{run(a, i, draw)}, nil)
			if err != nil {
				t.Fatal(err)
			}
			toks[i] = token(a, i, out[0])
		}
		return toks
	}
	feed := func(a *arm, toks []int32) {
		for i, tok := range toks {
			a.next[i] = tok
			if a.smp[i] != nil {
				a.smp[i].Observe(tok)
			}
		}
	}
	back, drawn, apart, apartBack, bad := open(), open(), open(), open(), open(withRowDrawFault())
	sampled := func(a *arm) (n int64) {
		for _, st := range a.sts {
			n += st.SampledOnDevice
		}
		return n
	}
	handed := func(a *arm) (n int64) {
		for _, st := range a.sts {
			n += st.SampledBack
		}
		return n
	}
	rows0, s0, h0 := g.Stats().SessionRows, sampled(drawn), handed(drawn)
	parted := map[int]bool{}
	for s := range steps {
		want, readBack := together(back, false)
		b0 := handed(drawn)
		got, read := together(drawn, true)
		// A row handed back is read with the rows before it of its form.
		limit := uint64(hostRows+1) * 4 * vocab
		if handed(drawn) > b0 {
			limit = uint64(hostRows+1+drawnRows) * 4 * vocab
		}
		lone, loneBack := alone(apart, true), alone(apartBack, false)
		wrong, _ := together(bad, true)
		if read >= limit || readBack < uint64(len(texts))*4*vocab {
			t.Fatalf("step %d: the drawn step read %d bytes back and the read-back step %d, a row of logits is %d",
				s, read, readBack, 4*vocab)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("step %d row %d: drawn together %d, the host's draw over the step's logits %d", s, i, got[i], want[i])
			}
			if lone[i] != loneBack[i] {
				t.Errorf("step %d row %d: drawn alone %d, the host's draw over the one-row step's logits %d", s, i, lone[i], loneBack[i])
			}
		}
		for _, i := range []int{lastWalkRow, lastCutRow} {
			parted[i] = parted[i] || wrong[i] != want[i]
		}
		for _, a := range []*arm{back, drawn, apart, apartBack, bad} {
			feed(a, want)
		}
	}
	if got := g.Stats().SessionRows - rows0; got < 3*steps*len(texts) {
		t.Fatalf("%d rows ran as rows of joint steps, want %d: a step went one session after another", got, 3*steps*len(texts))
	}
	n, home := sampled(drawn)-s0, handed(drawn)-h0
	for i, st := range drawn.sts {
		if st.SampledBack > 0 {
			t.Logf("row %d: %d of %d steps handed back", i, st.SampledBack, steps)
		}
	}
	t.Logf("the card drew %d rows' tokens over %d steps and handed %d back", n, steps, home)
	if n+home != drawnRows*steps || home*4 > n {
		t.Fatalf("the card drew %d rows' tokens over %d steps and handed %d back, want %d drawn, a fifth at most back: the draws came home",
			n, steps, home, drawnRows*steps)
	}
	for _, i := range []int{lastWalkRow, lastCutRow} {
		if !parted[i] {
			t.Errorf("row %d drawn by another row's sampler drew its own tokens over %d steps: the gate cannot see a row's parameters dropped", i, steps)
		}
	}
	return g.Stats()
}
