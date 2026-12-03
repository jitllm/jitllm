package engine

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestErgoRealCutMatchesTransformers holds the released checkpoint's first
// four blocks (dense, two sliding, one full without a rotary), MXFP4 experts
// as published, to transformers over 640 tokens of real text, past the
// 512-token window (scripts/ergorealgold.py). Teacher-forced, every block on
// the CPU, against transformers' run with the MXFP4 dots on int8
// activations. At an f32 history each row is held to that run computed in
// float64, within twice the distance of the same run in float32 from it:
// at a hidden size of 8192 float32 rounding alone moves int8 rounding steps,
// so no float32 implementation reaches the synthetic gate's 1e-9 (the
// release's measured: transformers 5.35e-7 worst, the engine 5.03e-7). At
// the shipping binary16 history each row is within ergoF16History of the
// float32 run. With the window removed the f32 arm must fall outside its
// bound.
func TestErgoRealCutMatchesTransformers(t *testing.T) {
	dir := testmodels.Path("ergo-real/Ergo-cut4")
	if !fileExists(filepath.Join(dir, "config.json")) {
		testmodels.Missing(t, "MODEL MISSING: %s -- scripts/ergorealgold.py cuts it from the release (RULE 11)", dir)
	}
	var gold struct {
		IDs   []int32 `json:"ids"`
		Vocab int     `json:"vocab"`
	}
	b, err := os.ReadFile(filepath.Join(dir+".golden", "ids.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &gold); err != nil {
		t.Fatal(err)
	}
	ref := func(f string) [][]float32 {
		t.Helper()
		b, err := os.ReadFile(filepath.Join(dir+".golden", f))
		if err != nil {
			t.Fatal(err)
		}
		if len(b) != 4*len(gold.IDs)*gold.Vocab {
			t.Fatalf("%s holds %d bytes, not %d rows of %d", f, len(b), len(gold.IDs), gold.Vocab)
		}
		out := make([][]float32, len(gold.IDs))
		for p := range out {
			out[p] = make([]float32, gold.Vocab)
			for i := range out[p] {
				out[p][i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*(p*gold.Vocab+i):]))
			}
		}
		return out
	}
	plain, rounded := ref("plain.f32"), ref("q8.f32")
	m, err := model.Open(jlmOf(t, dir))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.Cfg.NVocab != gold.Vocab {
		t.Fatalf("the container's vocabulary is %d, the golden's %d", m.Cfg.NVocab, gold.Vocab)
	}
	if !fileExists(filepath.Join(dir+".golden", "q8f64.f32")) {
		testmodels.Missing(t, "MODEL MISSING: %s.golden/q8f64.f32 -- scripts/ergorealgold.py writes the int8 run in float64", dir)
	}
	wide := ref("q8f64.f32")
	type score struct {
		worst, median, worstPlain, worstWide, maxAbs float64
		agree, agreePlain                            int
	}
	run := func(opts ...Option) score {
		t.Helper()
		st := testInstance(t, m, len(gold.IDs)+1, opts...)
		defer st.Close()
		var s score
		var all []float64
		for p, id := range gold.IDs {
			lg, err := st.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			e, d := nmseOf(lg, rounded[p])
			all = append(all, e)
			s.worst, s.maxAbs = max(s.worst, e), max(s.maxAbs, d)
			ep, _ := nmseOf(lg, plain[p])
			s.worstPlain = max(s.worstPlain, ep)
			ew, _ := nmseOf(lg, wide[p])
			s.worstWide = max(s.worstWide, ew)
			if argmax(lg) == argmax(rounded[p]) {
				s.agree++
			}
			if argmax(lg) == argmax(plain[p]) {
				s.agreePlain++
			}
		}
		slices.Sort(all)
		s.median = all[len(all)/2]
		return s
	}
	n := len(gold.IDs)
	var w []float64
	for p := range rounded {
		e, _ := nmseOf(rounded[p], wide[p])
		w = append(w, e)
	}
	slices.Sort(w)
	if !(w[n-1] > 0) {
		t.Fatal("the int8 run in float32 equals it in float64 at every position: the golden's float64 stage did not run")
	}
	f32Bound := 2 * w[n-1]
	t.Logf("the int8 run in float32 against float64: worst NMSE %.3e, median %.3e; the f32 arm's bound %.3e", w[n-1], w[n/2], f32Bound)
	if fileExists(filepath.Join(dir+".golden", "bf16.f32")) {
		bf16 := ref("bf16.f32")
		var band []float64
		agree := 0
		for p := range plain {
			e, _ := nmseOf(bf16[p], plain[p])
			band = append(band, e)
			if argmax(bf16[p]) == argmax(plain[p]) {
				agree++
			}
		}
		slices.Sort(band)
		t.Logf("transformers at bfloat16 against float32: worst NMSE %.3e, median %.3e, top-1 %d/%d",
			band[n-1], band[n/2], agree, n)
	}

	logf := func(name string, s score) {
		t.Logf("%s: against the int8 run worst NMSE %.3e, median %.3e, max |dlogit| %.3g, top-1 %d/%d; "+
			"against transformers' own worst NMSE %.3e, top-1 %d/%d; against the int8 run in float64 worst NMSE %.3e",
			name, s.worst, s.median, s.maxAbs, s.agree, n, s.worstPlain, s.agreePlain, n, s.worstWide)
	}
	f32 := run(WithKVF16(false))
	logf("every block on the CPU, f32 history", f32)
	if !(f32.worstWide <= f32Bound) {
		t.Errorf("f32 history: worst NMSE %.3e against the int8 run in float64, bound %.3e", f32.worstWide, f32Bound)
	}
	f16 := run(WithKVF16(true))
	logf("every block on the CPU, binary16 history", f16)
	if !(f16.worst <= ergoF16History) {
		t.Errorf("binary16 history: worst NMSE %.3e against the int8 run, bound %.0e", f16.worst, ergoF16History)
	}
	undo := jlmMut(m, func(c *jlm.Config) { c.SWAWindow = 1 << 20 })
	nowin := run(WithKVF16(false))
	undo()
	logf("VIOLATION no sliding window", nowin)
	if !(nowin.worstWide > f32Bound) {
		t.Errorf("no sliding window: worst NMSE %.3e, inside the bound %.3e: 640 positions do not see the window", nowin.worstWide, f32Bound)
	}
}
