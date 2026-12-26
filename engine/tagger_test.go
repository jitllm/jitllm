package engine

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// A token classifier built here, every parameter random: a BERT and a
// ModernBERT (its sliding layers, its head), converted from safetensors as
// a publisher ships one and read out by the composed tag readout on the CPU.
// The readout is held to the classifier computed over the rows the blocks
// leave, and its probabilities, label, score and span mean to its own
// logits.

type tagFixture struct {
	cfg     map[string]any
	tok     map[string]any
	tokCfg  map[string]any
	tensors map[string][]float32
	shapes  map[string][]int
	labels  []string
}

func (f *tagFixture) put(rng *rand.Rand, name string, scale, base float32, shape ...int) {
	n := 1
	for _, d := range shape {
		n *= d
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = base + scale*float32(rng.NormFloat64())
	}
	f.tensors[name], f.shapes[name] = v, shape
}

func (f *tagFixture) write(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	for name, v := range map[string]any{"config.json": f.cfg, "tokenizer.json": f.tok, "tokenizer_config.json": f.tokCfg} {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	names := make([]string, 0, len(f.tensors))
	for n := range f.tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	hdr := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	var data []byte
	for _, n := range names {
		at := len(data)
		for _, x := range f.tensors[n] {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(x))
		}
		hdr[n] = map[string]any{"dtype": "F32", "shape": f.shapes[n], "data_offsets": []int{at, len(data)}}
	}
	hb, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	out := append(binary.LittleEndian.AppendUint64(nil, uint64(len(hb))), hb...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), append(out, data...), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func tagLabels() []string { return []string{"O", "B-PER", "I-PER", "B-LOC", "I-LOC"} }

func tagID2Label() map[string]string {
	m := map[string]string{}
	for i, l := range tagLabels() {
		m[fmt.Sprint(i)] = l
	}
	return m
}

func tagTemplate(cls, sep int) map[string]any {
	sp := func(s string) map[string]any {
		return map[string]any{"SpecialToken": map[string]any{"id": s, "type_id": 0}}
	}
	return map[string]any{
		"type":   "TemplateProcessing",
		"single": []any{sp("[CLS]"), map[string]any{"Sequence": map[string]any{"id": "A", "type_id": 0}}, sp("[SEP]")},
		"pair":   []any{sp("[CLS]"), map[string]any{"Sequence": map[string]any{"id": "A", "type_id": 0}}, sp("[SEP]")},
		"special_tokens": map[string]any{
			"[CLS]": map[string]any{"id": "[CLS]", "ids": []int{cls}, "tokens": []string{"[CLS]"}},
			"[SEP]": map[string]any{"id": "[SEP]", "ids": []int{sep}, "tokens": []string{"[SEP]"}},
		},
	}
}

func tagAdded(names []string, at int) []any {
	var out []any
	for i, n := range names {
		out = append(out, map[string]any{"id": at + i, "content": n, "special": true, "lstrip": false,
			"rstrip": false, "normalized": false, "single_word": false})
	}
	return out
}

const (
	tagH, tagHeads = 32, 2
	tagVocab       = 24
)

func bertTagFixture() *tagFixture {
	rng := rand.New(rand.NewPCG(7, 11))
	f := &tagFixture{tensors: map[string][]float32{}, shapes: map[string][]int{}, labels: tagLabels()}
	const ff, layers, pos = 64, 2, 32
	f.cfg = map[string]any{"architectures": []string{"BertForTokenClassification"}, "model_type": "bert",
		"hidden_size": tagH, "num_hidden_layers": layers, "num_attention_heads": tagHeads, "intermediate_size": ff,
		"max_position_embeddings": pos, "type_vocab_size": 2, "vocab_size": tagVocab, "hidden_act": "gelu",
		"layer_norm_eps": 1e-12, "position_embedding_type": "absolute", "id2label": tagID2Label()}
	specials := []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}
	vocab := map[string]int{}
	for i, s := range append(slices.Clone(specials), "john", "smith", "lives", "in", "paris", "at", "##s", "the",
		",", ".", "berlin", "anna", "works", "for", "acme", "##ly", "a", "b", "c") {
		vocab[s] = i
	}
	f.tok = map[string]any{"added_tokens": tagAdded(specials, 0),
		"normalizer": map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true,
			"strip_accents": nil, "lowercase": true},
		"pre_tokenizer":  map[string]any{"type": "BertPreTokenizer"},
		"post_processor": tagTemplate(2, 3),
		"model": map[string]any{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
			"max_input_chars_per_word": 100, "vocab": vocab}}
	f.tokCfg = map[string]any{"cls_token": "[CLS]", "sep_token": "[SEP]", "unk_token": "[UNK]", "pad_token": "[PAD]",
		"mask_token": "[MASK]", "tokenizer_class": "BertTokenizer"}
	f.put(rng, "bert.embeddings.word_embeddings.weight", 0.5, 0, tagVocab, tagH)
	f.put(rng, "bert.embeddings.position_embeddings.weight", 0.5, 0, pos, tagH)
	f.put(rng, "bert.embeddings.token_type_embeddings.weight", 0.5, 0, 2, tagH)
	f.put(rng, "bert.embeddings.LayerNorm.weight", 0.5, 1, tagH)
	f.put(rng, "bert.embeddings.LayerNorm.bias", 0.5, 0, tagH)
	for l := range layers {
		p := fmt.Sprintf("bert.encoder.layer.%d.", l)
		for _, n := range []string{"attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"} {
			f.put(rng, p+n+".weight", 0.2, 0, tagH, tagH)
			f.put(rng, p+n+".bias", 0.5, 0, tagH)
		}
		f.put(rng, p+"intermediate.dense.weight", 0.2, 0, ff, tagH)
		f.put(rng, p+"intermediate.dense.bias", 0.5, 0, ff)
		f.put(rng, p+"output.dense.weight", 0.2, 0, tagH, ff)
		f.put(rng, p+"output.dense.bias", 0.5, 0, tagH)
		for _, n := range []string{"attention.output.LayerNorm", "output.LayerNorm"} {
			f.put(rng, p+n+".weight", 0.5, 1, tagH)
			f.put(rng, p+n+".bias", 0.5, 0, tagH)
		}
	}
	f.put(rng, "classifier.weight", 1, 0, len(tagLabels()), tagH)
	f.put(rng, "classifier.bias", 0.5, 0, len(tagLabels()))
	return f
}

func modernBertTagFixture() *tagFixture {
	rng := rand.New(rand.NewPCG(13, 17))
	f := &tagFixture{tensors: map[string][]float32{}, shapes: map[string][]int{}, labels: tagLabels()}
	const inter, layers = 48, 4
	f.cfg = map[string]any{"architectures": []string{"ModernBertForTokenClassification"}, "model_type": "modernbert",
		"hidden_size": tagH, "num_hidden_layers": layers, "num_attention_heads": tagHeads, "intermediate_size": inter,
		"max_position_embeddings": 64, "vocab_size": tagVocab, "hidden_activation": "gelu", "norm_eps": 1e-5,
		"norm_bias": true, "attention_bias": true, "classifier_bias": true, "mlp_bias": false, "local_attention": 4,
		"layer_types":       []string{"full_attention", "sliding_attention", "sliding_attention", "full_attention"},
		"global_rope_theta": 160000.0, "local_rope_theta": 10000.0, "classifier_activation": "gelu",
		"id2label": tagID2Label()}
	vocab := map[string]int{}
	words := []string{"Ġ", "a", "b", "c", "d", "e", "ab", "Ġa", "Ġb", "cd", "de", "Ġc", "Ġd", "Ġe", "Ġab", "!", "?", ".", "x"}
	for i, s := range words {
		vocab[s] = i
	}
	specials := []string{"[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"}
	for i, s := range specials {
		vocab[s] = len(words) + i
	}
	f.tok = map[string]any{"added_tokens": tagAdded(specials, len(words)),
		"normalizer":     map[string]any{"type": "NFC"},
		"pre_tokenizer":  map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
		"post_processor": tagTemplate(len(words)+1, len(words)+2),
		"decoder":        map[string]any{"type": "ByteLevel"},
		"model": map[string]any{"type": "BPE", "dropout": nil, "unk_token": nil, "continuing_subword_prefix": "",
			"end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
			"vocab": vocab, "merges": [][]string{{"a", "b"}, {"Ġ", "a"}, {"c", "d"}}}}
	f.tokCfg = map[string]any{"cls_token": "[CLS]", "sep_token": "[SEP]", "unk_token": "[UNK]", "pad_token": "[PAD]",
		"mask_token": "[MASK]", "tokenizer_class": "PreTrainedTokenizerFast"}
	f.put(rng, "model.embeddings.tok_embeddings.weight", 0.5, 0, tagVocab, tagH)
	f.put(rng, "model.embeddings.norm.weight", 0.5, 1, tagH)
	f.put(rng, "model.embeddings.norm.bias", 0.5, 0, tagH)
	for l := range layers {
		p := fmt.Sprintf("model.layers.%d.", l)
		if l > 0 {
			f.put(rng, p+"attn_norm.weight", 0.5, 1, tagH)
			f.put(rng, p+"attn_norm.bias", 0.5, 0, tagH)
		}
		f.put(rng, p+"attn.Wqkv.weight", 0.2, 0, 3*tagH, tagH)
		f.put(rng, p+"attn.Wqkv.bias", 0.5, 0, 3*tagH)
		f.put(rng, p+"attn.Wo.weight", 0.2, 0, tagH, tagH)
		f.put(rng, p+"attn.Wo.bias", 0.5, 0, tagH)
		f.put(rng, p+"mlp_norm.weight", 0.5, 1, tagH)
		f.put(rng, p+"mlp_norm.bias", 0.5, 0, tagH)
		f.put(rng, p+"mlp.Wi.weight", 0.2, 0, 2*inter, tagH)
		f.put(rng, p+"mlp.Wo.weight", 0.2, 0, tagH, inter)
	}
	f.put(rng, "model.final_norm.weight", 0.5, 1, tagH)
	f.put(rng, "model.final_norm.bias", 0.5, 0, tagH)
	f.put(rng, "head.dense.weight", 0.3, 0, tagH, tagH)
	f.put(rng, "head.dense.bias", 0.5, 0, tagH)
	f.put(rng, "head.norm.weight", 0.5, 1, tagH)
	f.put(rng, "head.norm.bias", 0.5, 0, tagH)
	f.put(rng, "classifier.weight", 1, 0, len(tagLabels()), tagH)
	f.put(rng, "classifier.bias", 0.5, 0, len(tagLabels()))
	return f
}

func tagLayerNorm(x, w, b []float32, eps float64) []float32 {
	var mean, v float64
	for _, a := range x {
		mean += float64(a)
	}
	mean /= float64(len(x))
	for _, a := range x {
		v += (float64(a) - mean) * (float64(a) - mean)
	}
	inv := 1 / math.Sqrt(v/float64(len(x))+eps)
	out := make([]float32, len(x))
	for i, a := range x {
		out[i] = float32((float64(a)-mean)*inv)*w[i] + b[i]
	}
	return out
}

func tagMatVec(w, b, x []float32) []float32 {
	out := make([]float32, len(b))
	for o := range out {
		s := float64(b[o])
		for i, a := range x {
			s += float64(w[o*len(x)+i]) * float64(a)
		}
		out[o] = float32(s)
	}
	return out
}

// tagLogits is the classifier over one final row, as the class computes it.
func (f *tagFixture) tagLogits(row []float32) []float32 {
	ts := f.tensors
	if _, ok := ts["head.dense.weight"]; !ok {
		return tagMatVec(ts["classifier.weight"], ts["classifier.bias"], row)
	}
	x := tagLayerNorm(row, ts["model.final_norm.weight"], ts["model.final_norm.bias"], 1e-5)
	h := tagMatVec(ts["head.dense.weight"], ts["head.dense.bias"], x)
	for i, a := range h {
		h[i] = float32(0.5 * float64(a) * (1 + math.Erf(float64(a)/math.Sqrt2)))
	}
	y := tagLayerNorm(h, ts["head.norm.weight"], ts["head.norm.bias"], 1e-5)
	return tagMatVec(ts["classifier.weight"], ts["classifier.bias"], y)
}

// TestTagReadoutComposesOnTheCPU converts each classifier, runs its blocks
// and reads every row out through the composed tag readout: the logits are
// the classifier's over the rows the blocks leave, the probabilities their
// softmax, the label the most probable and the score its probability, and
// a span's mean the mean of its rows' scores. The fixture's labels must
// vary along the sequence, or the argmax gate proves nothing.
func TestTagReadoutComposesOnTheCPU(t *testing.T) {
	for _, tc := range []struct {
		name string
		f    *tagFixture
	}{{"bert", bertTagFixture()}, {"modernbert", modernBertTagFixture()}} {
		t.Run(tc.name, func(t *testing.T) {
			dir := tc.f.write(t)
			dst := filepath.Join(t.TempDir(), "m"+jlm.Ext)
			if _, err := convert.FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test", Writer: BuildIDForTest()}); err != nil {
				t.Fatal(err)
			}
			m, err := model.Open(dst)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if !slices.Equal(m.Cfg.Labels, tc.f.labels) {
				t.Fatalf("labels %v, want %v", m.Cfg.Labels, tc.f.labels)
			}
			tg, err := NewTagger(m)
			if err != nil {
				t.Fatal(err)
			}
			defer tg.Close()
			ids := []int32{6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 5, 6, 7}
			if tc.name == "modernbert" {
				ids = []int32{20, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 21}
			}
			n, w := len(ids), m.Cfg.NEmbd
			L := len(tc.f.labels)
			tw := TagWidth(L)
			rows := make([]float32, n*w)
			if err := tg.st.TagRows(ids, rows); err != nil {
				t.Fatal(err)
			}
			spans := [][2]int{{0, 3}, {3, 4}, {4, 9}, {9, n}}
			req := make([]uint32, TagRequestWords(n))
			for _, sp := range spans {
				for r := sp[0]; r < sp[1]; r++ {
					req[composer.RequestRows+n+r], req[composer.RequestRows+2*n+r] = uint32(sp[0]), uint32(sp[1])
				}
			}
			out := make([]float32, n*tw)
			if err := tg.st.TagReadout(rows, n, req, out); err != nil {
				t.Fatal(err)
			}
			if ps, pd := tg.st.Account(device.CPU).Steps.Of(ComposedPool); ps == 0 || len(nonZero(pd[:])) != 0 {
				t.Fatalf("the composed readout served %d, declines %v", ps, nonZero(pd[:]))
			}
			seen := map[int]bool{}
			var worst, peak float64
			for r := range n {
				row := out[r*tw : (r+1)*tw]
				for _, x := range row {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatalf("row %d is not finite: %v", r, row)
					}
				}
				want := tc.f.tagLogits(rows[r*w : (r+1)*w])
				logits, probs := row[TagColProbs+L:], row[TagColProbs:TagColProbs+L]
				best := 0
				for j := range L {
					worst = max(worst, math.Abs(float64(logits[j]-want[j])))
					peak = max(peak, math.Abs(float64(want[j])))
					if want[j] > want[best] {
						best = j
					}
				}
				var z float64
				for j := range L {
					z += math.Exp(float64(logits[j] - logits[best]))
				}
				for j := range L {
					p := math.Exp(float64(logits[j]-logits[best])) / z
					if math.Abs(p-float64(probs[j])) > 1e-5 {
						t.Fatalf("row %d: p[%d] %v, softmax of the logits %v", r, j, probs[j], p)
					}
				}
				if int(row[TagColLabel]) != best || row[TagColScore] != probs[best] {
					t.Fatalf("row %d: label %v score %v, want %d %v", r, row[TagColLabel], row[TagColScore], best, probs[best])
				}
				seen[best] = true
			}
			if worst > 1e-3*max(peak, 1) {
				t.Fatalf("the readout's logits are %g from the classifier's (peak %g)", worst, peak)
			}
			if len(seen) < 2 {
				t.Fatalf("every row reads label %v: the fixture does not vary the argmax", seen)
			}
			for _, sp := range spans {
				var mean float64
				for r := sp[0]; r < sp[1]; r++ {
					mean += float64(out[r*tw+TagColScore])
				}
				mean /= float64(sp[1] - sp[0])
				for r := sp[0]; r < sp[1]; r++ {
					if got := float64(out[r*tw+TagColMean]); math.Abs(got-mean) > 1e-5 {
						t.Fatalf("row %d: span [%d, %d) mean %v, want %v", r, sp[0], sp[1], got, mean)
					}
				}
			}
			tags := make([]TokenTag, n)
			if err := tg.TagIDs(ids, tags); err != nil {
				t.Fatal(err)
			}
			for r, tt := range tags {
				if tt.Label != int32(out[r*tw+TagColLabel]) || tt.Score != out[r*tw+TagColScore] {
					t.Fatalf("TagIDs row %d %+v, the readout %v %v", r, tt, out[r*tw+TagColLabel], out[r*tw+TagColScore])
				}
			}
			t.Logf("%s: %d rows, labels %v, logits within %g of the classifier's", tc.name, n, seen, worst)
		})
	}
}

// TestGroupTagsIsSimpleAggregation holds the grouping to the simple
// strategy: B- opens, I- or a bare label of the entity continues, another
// entity or a B- closes.
func TestGroupTagsIsSimpleAggregation(t *testing.T) {
	labels := tagLabels()
	tags := []TokenTag{{Label: 0}, {Label: 1}, {Label: 2}, {Label: 2}, {Label: 1}, {Label: 3}, {Label: 2}, {Label: 0}, {Label: 0}}
	got := groupTags(tags, labels, AggSimple)
	want := [][2]int{{0, 1}, {1, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 9}}
	if !slices.Equal(got, want) {
		t.Fatalf("groups %v, want %v", got, want)
	}
	if got := groupTags(tags, labels, AggNone); len(got) != len(tags) {
		t.Fatalf("AggNone made %d spans of %d tokens", len(got), len(tags))
	}
	if o := owner(6, 8, 14, 7); o != 1 {
		t.Fatalf("token 7 of windows [0,8) and [6,14) is read from window %d", o)
	}
	if o := owner(3, 8, 11, 5); o != 0 {
		t.Fatalf("token 5 of windows [0,8) and [3,11), equally far from an edge, is read from window %d", o)
	}
	if s := redact("john lives in paris", []Span{{0, 4, "PER", 1}, {14, 19, "LOC", 1}}, "[{label}]", 0); s != "[PER] lives in [LOC]" {
		t.Fatalf("redacted %q", s)
	}
	if s := redact("my name is José ", []Span{{10, 17, "PER", 1}}, "[{label}]", 0); s != "my name is [PER] " {
		t.Fatalf("a span's white space redacted: %q", s)
	}
	if s := redact("john lives in parís", []Span{{0, 4, "PER", 1}, {14, 20, "LOC", 1}}, "", '*'); s != "**** lives in *****" {
		t.Fatalf("masked %q", s)
	}
}

// groupTags is the tokens' spans [first, past the last) as Tag groups them.
func groupTags(tags []TokenTag, labels []string, agg Aggregation) [][2]int {
	var out [][2]int
	for i := range tags {
		if i == 0 || opens(labels, tags[i-1].Label, tags[i].Label, agg) {
			out = append(out, [2]int{i, i + 1})
			continue
		}
		out[len(out)-1][1] = i + 1
	}
	return out
}
