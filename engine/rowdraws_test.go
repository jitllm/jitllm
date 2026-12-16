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
// and a dynamic temperature, the penalties, the penalties under greedy --
// beside a greedy row (Run.Argmax), a row wanting its logits and a draw of
// a k past the card's, draw on the card: each row's token is the one the
// host's sampler draws, at the same seed, from the logits the same step
// reads back without the draws, and the one the row draws stepping alone
// (StepJoint). Every arm is fed the read-back arm's tokens. The drawn
// rows' logits never leave the card: the step reads back the one row
// wanting them and the host's draw's, under three rows of the vocabulary,
// where the read-back step reads every row's. The violation: the last drawn
// row draws by the first drawn row's sampler (rowDrawFault), and its tokens
// part from its own.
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
	}
}

const (
	argmaxRow = 4
	hostRow   = 5
	// drawnRows is the rows the card draws: every one but the greedy row,
	// the row wanting its logits and the draw of a k past the card's.
	drawnRows = 4
)

func rowDraws(t *testing.T, m *model.Model, spec string) {
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)},
		testTierOpts(t)...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	const steps = 10
	vocab := uint64(m.Cfg.NVocab)
	texts := []string{"The capital of France is", "Water boils at a temperature of", "Once upon a time, in a",
		"The clerk counted barrels of salt on the upper floor, and", "def fibonacci(n):", "My favourite colour is",
		"The three primary colours are"}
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
	alone := func(a *arm) []int32 {
		toks := make([]int32, len(a.sts))
		for i := range a.sts {
			out, err := StepJoint([]Run{run(a, i, true)}, nil)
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
	back, drawn, apart, bad := open(), open(), open(), open(withRowDrawFault())
	sampled := func(a *arm) (n int64) {
		for _, st := range a.sts {
			n += st.SampledOnDevice
		}
		return n
	}
	rows0, s0 := g.Stats().SessionRows, sampled(drawn)
	parted := false
	for s := range steps {
		want, readBack := together(back, false)
		got, read := together(drawn, true)
		lone := alone(apart)
		wrong, _ := together(bad, true)
		if read >= 3*4*vocab || readBack < uint64(len(texts))*4*vocab {
			t.Fatalf("step %d: the drawn step read %d bytes back and the read-back step %d, a row of logits is %d",
				s, read, readBack, 4*vocab)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("step %d row %d: drawn together %d, the host's draw over the step's logits %d", s, i, got[i], want[i])
			}
			if lone[i] != want[i] {
				t.Errorf("step %d row %d: drawn alone %d, together %d", s, i, lone[i], want[i])
			}
		}
		parted = parted || !slices.Equal(wrong, want)
		for _, a := range []*arm{back, drawn, apart, bad} {
			feed(a, want)
		}
	}
	if got := g.Stats().SessionRows - rows0; got < 3*steps*len(texts) {
		t.Fatalf("%d rows ran as rows of joint steps, want %d: a step went one session after another", got, 3*steps*len(texts))
	}
	if n := sampled(drawn) - s0; n != drawnRows*steps {
		t.Fatalf("the card drew %d rows' tokens over %d steps, want %d: the draws came home", n, steps, drawnRows*steps)
	}
	if !parted {
		t.Fatalf("a row drawn by another row's sampler drew its own tokens over %d steps: the gate cannot see a row's parameters dropped", steps)
	}
}
