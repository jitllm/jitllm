package engine

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/tok/jinja"
)

// cachedDecider is a Decider over a fresh instance of m whose session holds
// its prompts' pages once in a store of its own (Instance.ShareKV), as the
// server's and `jitllm decide`'s deciders do, with every block on g where g
// is a card.
func cachedDecider(t *testing.T, m *model.Model, g *gpu.GPU, opts ...Option) (*Instance, *Decider) {
	t.Helper()
	in, err := NewInstance(m, 4096, opts...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { in.Close() })
	if g != nil {
		if err := in.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if in.GPULayers() != m.Cfg.NLayer {
			t.Fatalf("the card took %d of %d blocks: %s", in.GPULayers(), m.Cfg.NLayer, g.Err())
		}
	}
	d, err := NewDecider(in)
	if err != nil {
		t.Fatal(err)
	}
	if d.Caches() == m.Cfg.NonCausal {
		t.Fatalf("a decider over a non-causal=%v prompt says it caches=%v", m.Cfg.NonCausal, d.Caches())
	}
	mustKey(t, in, "decide/test")
	if err := in.ShareKV(NewSharedStore()); err != nil {
		t.Fatal(err)
	}
	return in, d
}

// cardRestoreBand is how far a restored question's probabilities may sit
// from a fresh run's with every block on a card. There a restored prompt
// runs its rows in other chunks than a fresh one does (the prefix restored,
// the tail after it, a hybrid's chunk ended at the mark), and a card whose
// kernels follow a chunk's rows rounds them apart: 3.9e-4 at worst on the
// V100 through CUDA (d1-3B, lev), and Vulkan's bit for bit. The CPU's is
// zero.
const cardRestoreBand = 2e-3

// decisionGap is the largest difference between two runs' answers to qs:
// a noul's probability, a score, a confidence or an option's probability,
// and +Inf where a choice differs.
func decisionGap(qs []DecisionQuestion, a, b []DecisionAnswer) float64 {
	gap := 0.0
	for i := range qs {
		x, y := a[i], b[i]
		if x.Choice != y.Choice {
			return math.Inf(1)
		}
		gap = max(gap, math.Abs(x.Noul-y.Noul), math.Abs(x.Score-y.Score), math.Abs(x.Confidence-y.Confidence))
		for j := range x.Probs {
			gap = max(gap, math.Abs(x.Probs[j]-y.Probs[j]))
		}
	}
	return gap
}

// sameDecisions fails where two runs' answers to qs sit more than band
// apart: bit for bit at zero.
func sameDecisions(t *testing.T, what string, qs []DecisionQuestion, want, got []DecisionAnswer, band float64) {
	t.Helper()
	if gap := decisionGap(qs, want, got); gap > band {
		for i, q := range qs {
			t.Logf("%s %s: %+v fresh, %+v", what, q.ID, want[i], got[i])
		}
		t.Errorf("%s: the answers sit %.3g from a fresh run's, past %.3g", what, gap, band)
	}
}

// TestDecisionRestoresItsPrefix is the prefix cache on the label readouts,
// on the CPU and with every block on each card: a request's questions share
// the template's preamble and the state, so each after the first restores
// what an earlier one sealed, and the same request again restores more; the
// answers are a fresh instance's with no store, bit for bit on the CPU and
// within cardRestoreBand on a card. A non-causal prompt's rows read the rows
// after them, so a bidirectional decider restores nothing. The violation
// names a restore's pages by the first question's prompt, a key the prompt
// does not match: it restores, and its answers part from the fresh ones past
// the band.
func TestDecisionRestoresItsPrefix(t *testing.T) {
	for _, c := range decisionCases() {
		t.Run(c.name, func(t *testing.T) {
			m := openDecision(t, c)
			defer m.Close()
			state, qs := decisionRequest(t, "support")
			t.Run("cpu", func(t *testing.T) { decisionRestores(t, m, nil, state, qs) })
			for _, spec := range stepDevices() {
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
					if err != nil || g == nil {
						noDevice(t, spec, err)
					}
					defer g.Close()
					decisionRestores(t, m, g, state, qs)
				})
			}
		})
	}
}

func decisionRestores(t *testing.T, m *model.Model, g *gpu.GPU, state jinja.Value, qs []DecisionQuestion) {
	band := 0.0
	if g != nil {
		band = cardRestoreBand
	}
	fresh, err := NewInstance(m, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer fresh.Close()
	if g != nil {
		if err := fresh.SetDevice(g); err != nil {
			t.Fatal(err)
		}
	}
	fd, err := NewDecider(fresh)
	if err != nil {
		t.Fatal(err)
	}
	want, err := fd.Decide(state, qs)
	if err != nil {
		t.Fatal(err)
	}
	if fd.RestoredTokens() != 0 {
		t.Fatalf("an instance with no store restored %d tokens", fd.RestoredTokens())
	}
	_, d := cachedDecider(t, m, g)
	var restored [2]int
	gap := 0.0
	for i := range restored {
		got, err := d.Decide(state, qs)
		if err != nil {
			t.Fatal(err)
		}
		restored[i] = d.RestoredTokens()
		sameDecisions(t, []string{"first request", "second request"}[i], qs, want, got, band)
		gap = max(gap, decisionGap(qs, want, got))
	}
	if !d.Caches() {
		if restored != [2]int{} {
			t.Fatalf("a bidirectional decider restored %v tokens of its prompts", restored)
		}
		t.Logf("bidirectional: no restore, %d tokens run each time", d.InputTokens())
		return
	}
	if restored[0] == 0 {
		t.Fatalf("%d questions sharing a preamble restored nothing of it in %d tokens", len(qs), d.InputTokens())
	}
	if restored[1] <= restored[0] {
		t.Fatalf("the same request again restored %d tokens, the first %d: the first question's prompt was not found", restored[1], restored[0])
	}
	t.Logf("%d prompt tokens; restored %d in the first request, %d in the same again; answers %.3g from the fresh run's",
		d.InputTokens(), restored[0], restored[1], gap)

	first := decisionPrompts(t, d)[0]
	stale := func(key []int32) []int32 { return first[:min(len(first), len(key))] }
	_, bad := cachedDecider(t, m, g, withStaleKeyFault(stale))
	got, err := bad.Decide(state, qs)
	if err != nil {
		t.Logf("violation, a restore under the first prompt's key: refused: %v", err)
		return
	}
	if bad.RestoredTokens() == 0 {
		t.Fatal("VIOLATION arm: the stale key restored nothing, so it tested nothing")
	}
	if wrong := decisionGap(qs, want, got); wrong <= max(band, 1e-4) {
		t.Fatalf("VIOLATION arm: %d tokens restored under the first prompt's key answer %.3g from the fresh run", bad.RestoredTokens(), wrong)
	}
	t.Logf("violation, a restore under the first prompt's key: %d tokens restored, the answers %.3g apart", bad.RestoredTokens(), decisionGap(qs, want, got))
}

// TestDecisionRestoresPastThePictures is the prefix cache on a label readout
// asked about pictures: the pictures' rows are named by what the picture input reads
// (model.RowsKey), so a question asked again restores past them and encodes
// none, and every answer is a fresh instance's with no store. A restore
// reaches the last chunk a prompt shares with an earlier one, which may end
// inside a picture; that picture is encoded again for its rows past it.
func TestDecisionRestoresPastThePictures(t *testing.T) {
	const gguf = "d1/d1-3B-Q8_0.gguf"
	src, ok := existingModel(testmodels.Path(gguf))
	if !ok {
		testmodels.Missing(t, "MODEL MISSING: %s (scripts/decisiongold.sh names its source)", testmodels.Path(gguf))
	}
	proj := pictureInputOf(src)
	if proj == "" {
		t.Fatalf("%s has no projector beside it: the pictures would reach no picture input", src)
	}
	m, err := model.Open(jlmOfPair(t, src, proj))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	state, qs := decisionRequest(t, "pictures")
	pics := decisionPictures(t, m, "pictures")
	fresh, err := NewInstance(m, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer fresh.Close()
	fd, err := NewDecider(fresh)
	if err != nil {
		t.Fatal(err)
	}
	want, err := fd.Decide(state, qs, pics...)
	if err != nil {
		t.Fatal(err)
	}
	in, d := cachedDecider(t, m, nil)
	got, err := d.Decide(state, qs, pics...)
	if err != nil {
		t.Fatal(err)
	}
	sameDecisions(t, "first request", qs, want, got, 0)
	if d.RestoredTokens() == 0 {
		t.Fatalf("%d questions sharing a preamble and %d pictures restored nothing", len(qs), len(pics))
	}
	first := d.RestoredTokens()
	before := inputOf(in, jlm.FrontInputPixels).encodes
	got, err = d.Decide(state, qs[:1], pics...)
	if err != nil {
		t.Fatal(err)
	}
	sameDecisions(t, "asked again", qs[:1], want[:1], got, 0)
	rows := 0
	for i := range pics {
		rows += pics[i].N(m.Cfg.NEmbd)
	}
	if n := inputOf(in, jlm.FrontInputPixels).encodes - before; n != 0 || d.RestoredTokens() < rows {
		t.Fatalf("question %s asked again restored %d of %d rows and encoded %d of its %d pictures (%d rows)",
			qs[0].ID, d.RestoredTokens(), d.InputTokens(), n, len(pics), rows)
	}
	again := d.RestoredTokens()
	got, err = d.Decide(state, qs, pics...)
	if err != nil {
		t.Fatal(err)
	}
	sameDecisions(t, "second request", qs, want, got, 0)
	t.Logf("%d pictures of %d rows; the first request restored %d of %d rows, question %s asked again %d with no picture encoded, the request again %d",
		len(pics), rows, first, d.InputTokens(), qs[0].ID, again, d.RestoredTokens())
}
