package engine

import (
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/internal/testmodels"
)

type runCase struct {
	Prompt string `json:"prompt"`
	N      int    `json:"n"`
	Out    string `json:"out"`
}

func models() map[string]string {
	return map[string]string{
		"stories260K": testmodels.Path("stories260K.gguf"),
		"stories15M":  testmodels.Path("stories15M-q4_0.gguf"),
		"tinyllama":   testmodels.Path("tinyllama-1.1b-q3_K_M.gguf"),
		// A real mixture of experts, so the tests that iterate this map cover the
		// MoE graph on the generated kernels rather than only on the F32 fixture.
		"qwen3moe": testmodels.Path("Qwen3-MOE-4x0.6B-Q4_K_M.gguf"),
		// qwen2vl is qwen2's block with M-RoPE; with no image rows the (t, h, w)
		// position triple collapses to the token index, so its text path must be
		// exactly qwen2's.
		"qwen2vl": testmodels.Path("Qwen2-VL-2B-Instruct-Q4_K_M.gguf"),
	}
}

// tieMargin is how close the top two logits must be for a disagreement with
// the GGUF oracle to be acceptable.
//
// jitllm and the GGUF oracle do not compute the same function (activation
// quantization and reduction order differ), so they diverge wherever two tokens
// are nearly tied. The gate is therefore: agree until a near-tie, and if you
// disagree, the margin must be tiny. A disagreement with a wide margin fails.
const tieMargin = 0.5

func TestGreedyMatchesLlamaCpp(t *testing.T) { greedyMatchesLlamaCpp(t) }

// runPrompts and runLengths are scripts/rungold.py's: the prompts each model
// is continued from, and how many tokens.
func runPrompts() []string {
	return []string{"Once upon a time", "The capital of France is", "One day, a little"}
}

func runLengths() map[string]int {
	return map[string]int{"stories260K": 32, "stories15M": 24, "tinyllama": 12, "qwen3moe": 20, "qwen2vl": 20}
}

// runCases is the GGUF oracle's greedy continuations of one model: its
// recorded golden where the tree holds one, else llama-completion run here,
// the build JITLLM_LCPP names, with scripts/rungold.py's own command, so a box
// holding no tree runs the comparison the golden records.
func runCases(t *testing.T, name, path string) []runCase {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "run", name+".json"))
	if err == nil {
		var cases []runCase
		if err := json.Unmarshal(raw, &cases); err != nil {
			t.Fatal(err)
		}
		return cases
	}
	lib := os.Getenv("JITLLM_LCPP")
	if lib == "" {
		testmodels.Missing(t, "GOLDEN MISSING: %v, and JITLLM_LCPP is unset to run the GGUF oracle here -- this gate proved nothing", err)
	}
	if !fileExists(path) {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
	}
	n := runLengths()[name]
	var cases []runCase
	for _, p := range runPrompts() {
		cases = append(cases, runCase{Prompt: p, N: n, Out: oracleContinues(t, lib, path, p, n)})
	}
	return cases
}

// oracleContinues is llama-completion's greedy continuation of prompt, on the
// CPU, as scripts/rungold.py reads it: the echoed prompt (with or without the
// tokenizer's leading space) stripped from its output.
func oracleContinues(t *testing.T, lib, path, prompt string, n int) string {
	t.Helper()
	bin := filepath.Join(lib, "llama-completion")
	cmd := exec.Command(bin, "-m", path, "-p", prompt, "--temp", "0", "--top-k", "1", "-s", "1",
		"-fa", "off", "-dev", "none", "-n", strconv.Itoa(n), "--no-warmup", "-no-cnv", "-t", "6")
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+lib)
	var log strings.Builder
	cmd.Stderr = &log
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("llama-completion on %s: %v\n%s", path, err, tail(log.String()))
	}
	text, _, _ := strings.Cut(string(out), "\n> EOF by user")
	for _, lead := range []string{" " + prompt, prompt} {
		if rest, ok := strings.CutPrefix(text, lead); ok {
			return rest
		}
	}
	t.Fatalf("llama-completion did not echo %q: %q", prompt, text[:min(len(text), 120)])
	return ""
}

// greedyMatchesLlamaCpp is the gate with extra load options for a caller that
// cannot reach its Open (ssemKVF16 pins the reference's binary16 KV cache on the
// SSE tier), so no other model in the process inherits them.
func greedyMatchesLlamaCpp(t *testing.T, loadOpts ...Option) {
	for name, path := range models() {
		t.Run(name, func(t *testing.T) {
			cases := runCases(t, name, path)
			mp, ok := existingModel(path)
			if !ok {
				testmodels.Missing(t, "model not present: %s (nor its container) (set JITLLM_MODELS to the model directory)", path)
			}
			instOpts := loadOpts
			m, err := model.Open(jlmOf(t, mp))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()

			// A tie at token 0 compares nothing: fall through to the next
			// prompt, and fail only if no prompt of the model compared a single
			// token (the pack-width tuner can flip an opening tie either way).
			compared := 0
			for _, c := range cases {
				ids := m.Vocab.Encode(c.Prompt, true)
				st := testInstance(t, m, len(ids)+c.N+1, instOpts...)
				defer st.Close() // an instance owns a pinned pool; see container_test.go
				var logits []float32
				for _, id := range ids {
					if logits, err = st.Forward(id); err != nil {
						t.Fatal(err)
					}
				}
				var out []int32
				matched := 0
				for i := 0; i < c.N; i++ {
					next := Greedy(logits)
					if next == m.Vocab.EOS {
						break
					}
					out = append(out, next)
					got := m.Vocab.Decode(out)
					// Agreement is a prefix relationship, which sidesteps the
					// fact that re-tokenizing text is not always its inverse.
					if !strings.HasPrefix(c.Out, got) && !strings.HasPrefix(got, c.Out) {
						top := TopK(logits, 2)
						margin := top[0].Logit - top[1].Logit
						if margin > tieMargin {
							t.Errorf("%s %q: diverged at token %d with margin %.4f (%q %.4f vs %q %.4f)\n got  %q\n want %q",
								name, c.Prompt, i, margin,
								m.Vocab.Text(top[0].ID), top[0].Logit,
								m.Vocab.Text(top[1].ID), top[1].Logit, got, c.Out)
						} else {
							t.Logf("%s %q: %d/%d tokens exact, then a %.4f-margin tie (%q vs %q) — acceptable",
								name, c.Prompt, matched, c.N,
								margin, m.Vocab.Text(top[0].ID), m.Vocab.Text(top[1].ID))
						}
						break
					}
					matched = i + 1
					if logits, err = st.Forward(next); err != nil {
						t.Fatal(err)
					}
				}
				compared += matched
			}
			if compared == 0 {
				t.Errorf("%s: no prompt compared a single token with the GGUF oracle -- this gate proved nothing", name)
			}
		})
	}
}

// TestKVCacheConsistency: feeding a prompt token by token must give the same
// logits as continuing an existing session, and a Reset must be a true reset.
// A stale KV entry produces fluent, subtly wrong text and nothing else notices.
func TestKVCacheConsistency(t *testing.T) {
	m, err := model.Open(jlmOf(t, models()["stories260K"]))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids := m.Vocab.Encode("Once upon a time", true)

	run := func() []float32 {
		st := testInstance(t, m, len(ids)+1)
		defer st.Close()
		var lg []float32
		for _, id := range ids {
			if lg, err = st.Forward(id); err != nil {
				t.Fatal(err)
			}
		}
		return append([]float32(nil), lg...)
	}
	a, b := run(), run()
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("two identical runs differ at logit %d: %v vs %v", i, a[i], b[i])
		}
	}

	// Closed: an instance left open keeps its JIT's view of the P-cores' crew for
	// the life of the process, and a later gate's decode is then never that
	// crew's only user, so no run of it fuses (TestKVPagesRelocateWithTheLayer
	// opened none, on every model, whenever this ran first).
	st := testInstance(t, m, len(ids)+1)
	defer st.Close()
	for _, id := range ids {
		if _, err = st.Forward(id); err != nil {
			t.Fatal(err)
		}
	}
	st.Reset()
	var c []float32
	for _, id := range ids {
		if c, err = st.Forward(id); err != nil {
			t.Fatal(err)
		}
	}
	for i := range a {
		if math.Abs(float64(a[i]-c[i])) > 1e-12 {
			t.Fatalf("after Reset, logit %d is %v, want %v", i, c[i], a[i])
		}
	}
}

func TestStateRejects(t *testing.T) {
	m, err := model.Open(jlmOf(t, models()["stories260K"]))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	st := testInstance(t, m, 2)
	defer st.Close()
	if _, err := st.Forward(int32(m.Cfg.NVocab)); err == nil {
		t.Error("Forward accepted an out-of-range token")
	}
	if _, err := st.Forward(-1); err == nil {
		t.Error("Forward accepted a negative token")
	}
	for i := 0; i < 2; i++ {
		if _, err := st.Forward(1); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := st.Forward(1); err == nil {
		t.Error("Forward accepted a token past the end of the KV cache")
	}
}
