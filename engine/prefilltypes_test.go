//go:build amd64 || arm64

package engine

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// shippedType is one packed type the shipped prefill gate holds: a model
// whose matrices carry it, and the band its shipped forms keep from the
// float forms.
type shippedType struct {
	typ  quant.Type
	file string
	band float64
	// optIn is the variable that runs a model too large for most boxes; an
	// empty one runs it always.
	optIn string
}

// shippedTypes is the shipped gate's model for every packed type.
//
// The shipped forms quantize each row's activations to int8, so a float
// difference too small to see -- the prompt's tile summing where the decode
// sums a row -- flips roundings that compound over the blocks. Prefill and
// the Forward loop are two draws of that noise, not one answer: on
// Qwen3-0.6B-Q2_K a 1e-6 nudge of the embeddings moves the float forms'
// logits by NMSE 1.4e-11 and the shipped decode's by up to 5e-2. Each side
// is held to the float forms instead, within a band three times the widest
// NMSE either side read over six prompts, each decoded four times (once as
// it is, three times with the embeddings nudged by 1e-6) and prompted once,
// on a Xeon at the activation window that shipped:
//
//	type     model                          widest    band
//	Q4_0     Qwen3-0.6B-Q4_0-pure            4.0e-3   1.2e-2
//	Q5_0     Qwen3-0.6B-Q5_0-pure            1.9e-3   6e-3
//	Q5_1     Qwen3-0.6B-Q5_1-pure            3.0e-3   9.1e-3
//	Q8_0     Qwen3-0.6B-Q8_0                 3.7e-3   1.1e-2
//	Q2_K     Qwen3-0.6B-Q2_K                 3.8e-2   1.13e-1
//	Q3_K     Qwen3-0.6B-Q3_K-pure            3.4e-2   1.03e-1
//	Q4_K     Qwen3-0.6B-Q4_K-pure            8.9e-3   2.7e-2
//	Q5_K     Qwen3-0.6B-Q5_K-pure            1.1e-2   3.5e-2
//	Q6_K     Qwen3-0.6B-Q6_K-pure            3.2e-2   9.5e-2
//	IQ4_XS   Qwen3-0.6B-IQ4_XS               2.7e-2   8.1e-2
//	TQ2_0    bitnet-b1.58-2B-4T-bf16         1.2e-2   3.6e-2
//	TQ2_F32  bitnet-b1.58-2B-4T-i2_s         3.3e-3   1e-2
//	MXFP4    gpt-oss-20b-MXFP4               5.2e-3   1.6e-2
//
// Q2_K's arm is the published mix, its attention and gate matrices Q2_K:
// every matrix in Q2_K reads 2.2e-1 from the float forms, past the 1.8e-1
// one position off reads on one of the six prompts, where no band can tell
// the two apart. The bands move with the window: they are measured again
// when it changes.
func shippedTypes() []shippedType {
	return []shippedType{
		{typ: quant.Q4_0, file: "Qwen3-0.6B-Q4_0-pure.gguf", band: 1.2e-2},
		{typ: quant.Q5_0, file: "Qwen3-0.6B-Q5_0-pure.gguf", band: 6e-3},
		{typ: quant.Q5_1, file: "Qwen3-0.6B-Q5_1-pure.gguf", band: 9.1e-3},
		{typ: quant.Q8_0, file: "Qwen3-0.6B-Q8_0.gguf", band: 1.1e-2},
		{typ: quant.Q2_K, file: "Qwen3-0.6B-Q2_K.gguf", band: 1.13e-1},
		{typ: quant.Q3_K, file: "Qwen3-0.6B-Q3_K-pure.gguf", band: 1.03e-1},
		{typ: quant.Q4_K, file: "Qwen3-0.6B-Q4_K-pure.gguf", band: 2.7e-2},
		{typ: quant.Q5_K, file: "Qwen3-0.6B-Q5_K-pure.gguf", band: 3.5e-2},
		{typ: quant.Q6_K, file: "Qwen3-0.6B-Q6_K-pure.gguf", band: 9.5e-2},
		{typ: quant.IQ4_XS, file: "Qwen3-0.6B-IQ4_XS.gguf", band: 8.1e-2},
		{typ: quant.TQ2_0, file: "bitnet-b1.58-2B-4T-bf16", band: 3.6e-2},
		{typ: quant.TQ2_F32, file: "bitnet-b1.58-2B-4T-i2_s.gguf", band: 1e-2},
		{typ: quant.MXFP4, file: "gpt-oss-20b-MXFP4.gguf", band: 1.6e-2, optIn: "JITLLM_SHIPPED_MXFP4"},
	}
}

// TestShippedTypesCoverEveryPackedType: a packed type the shipped gate
// holds no model for is a type whose prompt forms nothing compares.
func TestShippedTypesCoverEveryPackedType(t *testing.T) {
	have := map[quant.Type]int{}
	for _, s := range shippedTypes() {
		have[s.typ]++
		if !(s.band > 0) {
			t.Errorf("%v (%s) states no band", s.typ, s.file)
		}
	}
	for _, typ := range quant.PackedTypes() {
		if have[typ] != 1 {
			t.Errorf("%v has %d shipped-gate models, want one", typ, have[typ])
		}
	}
}

// shippedVsFloat holds model s's shipped decode and its shipped prompt each
// to the float forms' last-token logits within s.band, requires the prompt
// one position off (against the float forms' logits a token earlier) to
// read past three bands, and then decodes from both shipped sessions token
// for token.
func shippedVsFloat(t *testing.T, s shippedType, opts ...Option) {
	if s.optIn != "" && os.Getenv(s.optIn) == "" {
		t.Skipf("%s holds %v and runs with %s=1: this arm proved nothing", s.file, s.typ, s.optIn)
	}
	path := testmodels.Path(s.file)
	if _, ok := existingModel(path); !ok {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
	}
	m, err := model.Open(jlmOf(t, path))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	jt, ok := jlm.TypeOf(s.typ)
	if !ok {
		t.Fatalf("the container has no %v type", s.typ)
	}
	held := 0
	for _, e := range m.Container.Entries() {
		if e.Type == jt {
			held++
		}
	}
	if held == 0 {
		t.Fatalf("%s holds no %v tensor: this arm proved nothing", s.file, s.typ)
	}

	ids := m.Vocab.Encode(prefillText, true)
	float := testInstance(t, m, len(ids)+40, append([]Option{WithKVF16(false), withCPUFloat()}, opts...)...)
	var prev, last []float32
	for _, id := range ids {
		l, err := float.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		prev, last = last, slices.Clone(l)
	}
	float.Close()

	ref := testInstance(t, m, len(ids)+40, opts...)
	defer ref.Close()
	var want []float32
	for _, id := range ids {
		if want, err = ref.Forward(id); err != nil {
			t.Fatal(err)
		}
	}
	batch := testInstance(t, m, len(ids)+40, opts...)
	defer batch.Close()
	got, err := batch.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	if batch.Pos() != ref.Pos() {
		t.Fatalf("position %d after Prefill, want %d", batch.Pos(), ref.Pos())
	}
	fwd, _ := nmseOf(want, last)
	pre, _ := nmseOf(got, last)
	off, _ := nmseOf(got, prev)
	t.Logf("%d %v tensors, %d tokens: against the float forms the decode reads NMSE %.3e, the prompt %.3e, the prompt one position off %.3e (band %.1e)",
		held, s.typ, len(ids), fwd, pre, off, s.band)
	if !(fwd <= s.band) {
		t.Errorf("the shipped decode is NMSE %.3e from the float forms, past %v's band %.1e", fwd, s.typ, s.band)
	}
	if !(pre <= s.band) {
		t.Errorf("the shipped prompt is NMSE %.3e from the float forms, past %v's band %.1e", pre, s.typ, s.band)
	}
	if !(off > 3*s.band) || math.IsNaN(off) {
		t.Errorf("one position off reads NMSE %.3e, within three of %v's bands %.1e: the gate cannot see a wrong position", off, s.typ, s.band)
	}
	decodeAgrees(t, ref, batch, want, got)
}
