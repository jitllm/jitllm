package convert

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/tok"
	"github.com/jitllm/jitllm/tok/pretok"
)

// Each normalizer shape a tokenizer.json may state, fed through the
// converter's vocabulary reader (hfVocabOf) and then through the tokenizer
// that runs what it wrote.
//
// Every case asserts one of two things and never "it did not crash": the ids
// a short text encodes to -- the only evidence the stage RAN, since a
// normalizer that is read and dropped looks exactly like one that is absent
// -- or a refusal naming the shape. The three refusals (a byte-level
// tokenizer's normalizer, a sentencepiece-style one's, a WordPiece's) had no
// gate at all before this file, so each is run against a violation here.

// normVocab is the byte-level alphabet of the bytes these cases tokenize,
// plus one merge, so that a text that normalizes differently encodes to a
// different number of ids:
//
//	"e" U+0301 (0x65 0xCC 0x81)  three tokens
//	"é"         (0xC3 0xA9)      one, through the merge
//
// so NFC's presence is visible in the id list rather than in a field.
func normBytes() []byte { return []byte{0x20, 0x41, 0x61, 0x65, 0x81, 0xA9, 0xC3, 0xCC} }

func normBPEVocab() (vocab map[string]int32, merges []string, composed string) {
	vocab = map[string]int32{}
	bs := normBytes()
	for i, c := range bs {
		vocab[string(pretok.ByteToRune(c))] = int32(i)
	}
	composed = string(pretok.ByteToRune(0xC3)) + string(pretok.ByteToRune(0xA9))
	vocab[composed] = int32(len(bs))
	return vocab, []string{string(pretok.ByteToRune(0xC3)) + " " + string(pretok.ByteToRune(0xA9))}, composed
}

// normTokenizerJSON is one case's artefact.
func normTokenizerJSON(t *testing.T, model, pre, normalizer string) string {
	t.Helper()
	tj := fmt.Sprintf(`{"normalizer": %s, "pre_tokenizer": %s, "model": %s}`, normalizer, pre, model)
	if !json.Valid([]byte(tj)) {
		t.Fatalf("the case's tokenizer.json is not valid JSON:\n%s", tj)
	}
	return tj
}

// normDir is a HuggingFace directory holding one tokenizer.json with the given
// normalizer value, and a tokenizer_config.json naming the unknown token.
func normDir(t *testing.T, model, pre, normalizer string) hfDir {
	t.Helper()
	return hfDir{fstest.MapFS{
		"tokenizer.json":        &fstest.MapFile{Data: []byte(normTokenizerJSON(t, model, pre, normalizer))},
		"tokenizer_config.json": &fstest.MapFile{Data: []byte(`{"unk_token": "[UNK]"}`)},
	}, "normalizer-case"}
}

func normBPEModel(t *testing.T) (model string, nvocab uint32) {
	t.Helper()
	vocab, merges, _ := normBPEVocab()
	vb, err := json.Marshal(vocab)
	if err != nil {
		t.Fatal(err)
	}
	mb, err := json.Marshal(merges)
	if err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf(`{"type": "BPE", "vocab": %s, "merges": %s}`, vb, mb), uint32(len(vocab))
}

// normSPMModel is the sentencepiece shape: byte fallback, and the escape to
// U+2581 stated by the normalizer rather than by a pre-tokenizer.
func normSPMModel(t *testing.T) (model string, nvocab uint32) {
	t.Helper()
	vocab := map[string]int32{"<unk>": 0, "▁": 1, "▁a": 2, "a": 3, "<0x41>": 4}
	vb, err := json.Marshal(vocab)
	if err != nil {
		t.Fatal(err)
	}
	// One merge, which is where the SPM path reads its scores from.
	return fmt.Sprintf(`{"type": "BPE", "byte_fallback": true, "vocab": %s, "merges": [["▁", "a"]]}`, vb), uint32(len(vocab))
}

func normWPMModel(t *testing.T) (model string, nvocab uint32) {
	t.Helper()
	vocab := map[string]int32{"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "caf": 3, "##e": 4, "##é": 5, "Caf": 6}
	vb, err := json.Marshal(vocab)
	if err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf(`{"type": "WordPiece", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "vocab": %s}`, vb), uint32(len(vocab))
}

// TestNormalizerShapesReachTheTokenizer: every normalizer shape through
// hfVocabOf, then through tok, asserting the ids or the refusal.
func TestNormalizerShapesReachTheTokenizer(t *testing.T) {
	bpeModel, bpeN := normBPEModel(t)
	spmModel, spmN := normSPMModel(t)
	wpmModel, wpmN := normWPMModel(t)
	const byteLevel = `{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}`
	const bertPre = `{"type": "BertPreTokenizer"}`

	// The ids of "e" U+0301 under a byte-level BPE: three bytes with no
	// normalizer, the composed merge with NFC, and "e" alone once the accent
	// is stripped.
	ids := func(bs ...byte) []int32 {
		vocab, _, _ := normBPEVocab()
		out := make([]int32, len(bs))
		for i, b := range bs {
			out[i] = vocab[string(pretok.ByteToRune(b))]
		}
		return out
	}
	composedID := func() []int32 {
		vocab, _, c := normBPEVocab()
		return []int32{vocab[c]}
	}

	for _, c := range []struct {
		name       string
		model, pre string
		normalizer string
		text       string
		// want is the id list, or refuse is a substring of the refusal.
		want   []int32
		refuse string
		// offsets is a substring of the refusal EncodeOffsets must give when
		// a stage rewrites the text rather than mapping runes.
		offsets string
		// check runs over the vocabulary the converter wrote.
		check func(t *testing.T, v *jlm.Vocab)
	}{
		{
			name: "bytelevel/none", model: bpeModel, pre: byteLevel, normalizer: "null",
			text: "é", want: ids(0x65, 0xCC, 0x81),
			check: func(t *testing.T, v *jlm.Vocab) { normNoStage(t, v, jlm.PreNFC) },
		},
		{
			name: "bytelevel/NFC", model: bpeModel, pre: byteLevel, normalizer: `{"type": "NFC"}`,
			text: "é", want: composedID(),
			check: func(t *testing.T, v *jlm.Vocab) { normHasStage(t, v, jlm.PreNFC) },
		},
		{
			name: "bytelevel/NFC-in-a-sequence", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Sequence", "normalizers": [{"type": "NFC"}]}`,
			text:       "é", want: composedID(),
			check: func(t *testing.T, v *jlm.Vocab) { normHasStage(t, v, jlm.PreNFC) },
		},
		// The first refusal, run against a violation: a normalizer that is
		// not NFC on the byte-level path (hfByteLevelNormalizer).
		{
			name: "bytelevel/NFKC", model: bpeModel, pre: byteLevel, normalizer: `{"type": "NFKC"}`,
			text: "é", refuse: "NFKC",
		},
		{
			name: "bytelevel/Lowercase", model: bpeModel, pre: byteLevel, normalizer: `{"type": "Lowercase"}`,
			text: "A", want: ids(0x61),
		},
		// StripAccents filters combining marks and does not decompose: that is
		// what the tokenizers library's standalone stage does, so a composed
		// "é" survives it and only NFD before it strips the accent.
		{
			name: "bytelevel/NFD-then-StripAccents", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Sequence", "normalizers": [{"type": "NFD"}, {"type": "StripAccents"}]}`,
			text:       "é", want: ids(0x65),
		},
		{
			name: "bytelevel/StripAccents-alone-composes-nothing", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "StripAccents"}`,
			text:       "é", want: composedID(),
		},
		{
			name: "bytelevel/Strip", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Strip", "strip_left": true, "strip_right": true}`,
			text:       " a ", want: ids(0x61),
		},
		// A stage that rewrites the text rather than mapping runes: the ids
		// are the rewritten text's, and the tokens have no range in the text
		// they came from, which EncodeOffsets says rather than guesses.
		{
			name: "bytelevel/Prepend", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Prepend", "prepend": "a"}`,
			text:       "é", want: append(ids(0x61), composedID()...), offsets: "rewrites the text",
		},
		{
			name: "bytelevel/Replace-a-literal", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Replace", "pattern": {"String": "A"}, "content": "a"}`,
			text:       "A", want: ids(0x61), offsets: "rewrites the text",
		},
		{
			name: "bytelevel/Prepend-then-Lowercase", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Sequence", "normalizers": [` +
				`{"type": "Prepend", "prepend": "a"}, {"type": "Lowercase"}]}`,
			text: "É", want: append(ids(0x61), composedID()...), offsets: "rewrites the text",
		},
		{
			name: "bytelevel/Replace-by-a-regex", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Replace", "pattern": {"Regex": "[Ab]"}, "content": "a"}`,
			text:       "A", refuse: "regex",
		},
		{
			name: "bytelevel/an-unknown-type", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Froboz"}`,
			text:       "e", refuse: `normalizer "Froboz" is not one the tokenizers library defines`,
		},
		{
			name: "bytelevel/Precompiled", model: bpeModel, pre: byteLevel,
			normalizer: `{"type": "Precompiled", "precompiled_charsmap": "AAAA"}`,
			text:       "e", refuse: "Precompiled",
		},
		// The sentencepiece shape: the escape and the prefix are the file's.
		{
			name: "spm/Prepend-and-Replace", model: spmModel, pre: "null",
			normalizer: `{"type": "Sequence", "normalizers": [` +
				`{"type": "Prepend", "prepend": "▁"}, ` +
				`{"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]}`,
			text: "a", want: []int32{2},
			check: func(t *testing.T, v *jlm.Vocab) {
				if v.Kind != jlm.VocabSPM || !v.AddSpacePrefix {
					t.Errorf("kind %v, prefix %v; want spm with the prefix", v.Kind, v.AddSpacePrefix)
				}
			},
		},
		{
			name: "spm/Replace-alone", model: spmModel, pre: "null",
			normalizer: `{"type": "Replace", "pattern": {"String": " "}, "content": "▁"}`,
			text:       "a", want: []int32{3},
			check: func(t *testing.T, v *jlm.Vocab) {
				if v.Kind != jlm.VocabSPM || v.AddSpacePrefix {
					t.Errorf("kind %v, prefix %v; want spm without the prefix", v.Kind, v.AddSpacePrefix)
				}
			},
		},
		// The second refusal, against a violation: a normalizer the
		// sentencepiece shape does not state (hfSPMShape).
		{
			name: "spm/NFKC", model: spmModel, pre: "null",
			normalizer: `{"type": "Sequence", "normalizers": [` +
				`{"type": "NFKC"}, {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]}`,
			text: "a", refuse: "NFKC",
		},
		{
			name: "spm/Replace-of-something-else", model: spmModel, pre: "null",
			normalizer: `{"type": "Replace", "pattern": {"String": "a"}, "content": "b"}`,
			text:       "a", refuse: "escapes spaces",
		},
		// WordPiece: BertNormalizer is read as the one fused stage, with its
		// two options.
		{
			name: "wordpiece/BertNormalizer", model: wpmModel, pre: bertPre,
			normalizer: `{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, ` +
				`"strip_accents": null, "lowercase": true}`,
			text: "Café", want: []int32{3, 4},
			check: func(t *testing.T, v *jlm.Vocab) {
				op := normStage(t, v, jlm.PreWordPiece)
				if !op.CaseFold || op.LetterMarks {
					t.Errorf("stage %+v; want case folding and stripped marks", op)
				}
			},
		},
		{
			name: "wordpiece/BertNormalizer-no-lowercase", model: wpmModel, pre: bertPre,
			normalizer: `{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, ` +
				`"strip_accents": false, "lowercase": false}`,
			text: "Café", want: []int32{6, 5},
			check: func(t *testing.T, v *jlm.Vocab) {
				op := normStage(t, v, jlm.PreWordPiece)
				if op.CaseFold || !op.LetterMarks {
					t.Errorf("stage %+v; want no case folding and kept marks", op)
				}
			},
		},
		// The third refusal, against a violation: a WordPiece normalizer that
		// is not a BertNormalizer (hfBertShape).
		{
			name: "wordpiece/NFC", model: wpmModel, pre: bertPre, normalizer: `{"type": "NFC"}`,
			text: "Café", refuse: "WordPiece normalizer",
		},
		{
			name: "wordpiece/BertNormalizer-without-clean_text", model: wpmModel, pre: bertPre,
			normalizer: `{"type": "BertNormalizer", "clean_text": false, "handle_chinese_chars": true}`,
			text:       "Café", refuse: "clean_text",
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			nvocab := bpeN
			switch {
			case strings.HasPrefix(c.name, "spm/"):
				nvocab = spmN
			case strings.HasPrefix(c.name, "wordpiece/"):
				nvocab = wpmN
			}
			v, err := hfVocabOf(normDir(t, c.model, c.pre, c.normalizer), nvocab)
			if c.refuse != "" {
				if err == nil {
					t.Fatalf("a %s normalizer converted; want a refusal naming %q", c.name, c.refuse)
				}
				if !strings.Contains(err.Error(), c.refuse) {
					t.Fatalf("refusal %q does not name %q", err, c.refuse)
				}
				t.Logf("refused: %v", err)
				return
			}
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			if c.check != nil {
				c.check(t, v)
			}
			// What the container says is only half of it: the tokenizer must
			// run it. A vocabulary that states a normalizer tok cannot run is
			// the same defect one conversion later.
			tv, err := tok.New(v)
			if err != nil {
				t.Fatalf("tok.New: %v", err)
			}
			got := tv.Encode(c.text, true)
			if !slices.Equal(got, c.want) {
				t.Errorf("Encode(%+q) = %v, want %v (tokens %s)", c.text, got, c.want, normTokens(v, got))
			}
			if v.Kind == jlm.VocabBPE {
				_, _, err := tv.EncodeOffsets(c.text, true, nil, nil)
				switch {
				case c.offsets == "" && err != nil:
					t.Errorf("EncodeOffsets(%+q): %v", c.text, err)
				case c.offsets != "" && err == nil:
					t.Errorf("EncodeOffsets(%+q) reported ranges through a stage that rewrites the text", c.text)
				case c.offsets != "" && !strings.Contains(err.Error(), c.offsets):
					t.Errorf("EncodeOffsets refused with %q, which does not say %q", err, c.offsets)
				}
			}
		})
	}
}

func normTokens(v *jlm.Vocab, ids []int32) string {
	var b strings.Builder
	for i, id := range ids {
		if i > 0 {
			b.WriteString(" ")
		}
		if id >= 0 && int(id) < len(v.Tokens) {
			fmt.Fprintf(&b, "%q", v.Tokens[id])
		} else {
			fmt.Fprintf(&b, "<%d>", id)
		}
	}
	return b.String()
}

func normStage(t *testing.T, v *jlm.Vocab, kind jlm.PreOpKind) jlm.PreOp {
	t.Helper()
	for _, op := range v.Pre {
		if op.Kind == kind {
			return op
		}
	}
	t.Fatalf("no %v stage in %+v", kind, v.Pre)
	return jlm.PreOp{}
}

func normHasStage(t *testing.T, v *jlm.Vocab, kind jlm.PreOpKind) {
	t.Helper()
	normStage(t, v, kind)
}

func normNoStage(t *testing.T, v *jlm.Vocab, kind jlm.PreOpKind) {
	t.Helper()
	for _, op := range v.Pre {
		if op.Kind == kind {
			t.Fatalf("a %v stage with no normalizer in the file: %+v", kind, v.Pre)
		}
	}
}

// TestAnAssertedTokenizerStatesItsNormalizer: the caller outranks the
// container (RULE 7m), and a tokenizer.json states both halves of what runs
// before the merges. Asserting one must therefore bring its normalizer, and
// asserting one that states none must take the container's away -- both
// visible in the ids, both ways round, so the gate cannot pass by doing
// nothing.
func TestAnAssertedTokenizerStatesItsNormalizer(t *testing.T) {
	bpeModel, bpeN := normBPEModel(t)
	const byteLevel = `{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}`
	vocab, _, composed := normBPEVocab()
	decomposed := []int32{vocab[string(pretok.ByteToRune(0x65))],
		vocab[string(pretok.ByteToRune(0xCC))], vocab[string(pretok.ByteToRune(0x81))]}
	whole := []int32{vocab[composed]}

	load := func(t *testing.T, stated, asserted string) []int32 {
		t.Helper()
		v, err := hfVocabOf(normDir(t, bpeModel, byteLevel, stated), bpeN)
		if err != nil {
			t.Fatal(err)
		}
		var opts []tok.Option
		if asserted != "" {
			opts = append(opts, tok.WithTokenizer(strings.NewReader(
				normTokenizerJSON(t, bpeModel, byteLevel, asserted))))
		}
		tv, err := tok.New(v, opts...)
		if err != nil {
			t.Fatal(err)
		}
		return tv.Encode("é", true)
	}

	for _, c := range []struct {
		name             string
		stated, asserted string
		want             []int32
	}{
		{"the container alone states NFC", `{"type": "NFC"}`, "", whole},
		{"the container alone states none", "null", "", decomposed},
		{"the asserted file states NFC", "null", `{"type": "NFC"}`, whole},
		{"the asserted file states none", `{"type": "NFC"}`, "null", decomposed},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := load(t, c.stated, c.asserted); !slices.Equal(got, c.want) {
				t.Errorf("Encode(%+q) = %v, want %v", "é", got, c.want)
			}
		})
	}
}
