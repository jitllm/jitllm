package jlm

import (
	"reflect"
	"strings"
	"testing"
)

// Every field round-trips, and the gate fills them all rather than sampling:
// a field added to the encoder and not the decoder shifts every field after
// it and produces a plausible wrong model. reflect.DeepEqual on a
// fully-populated struct is the check that sees it.
func TestSectionsRoundTrip(t *testing.T) {
	cfg := &Config{
		NLayer: 28, NEmbd: 2048, NHead: 16, NKVHead: 8, HeadDim: 128,
		NRot: 128, NFFN: 6144, NVocab: 151936, NCtx: 40960, RMSEps: 1e-6, RopeBase: 1e6,
		AttnFactor: 1.5, EmbdScale: 45.25, NExpert: 128, NExpertUsed: 8, NFFNExp: 768,
		SWAWindow: 1024, SWAPeriod: 6, RopeBaseSWA: 10000,
		Flags: FlagGELU | FlagTiedEmbd | FlagQKNorm | FlagRopeNeox,
		// The hybrid fields, filled so the round trip covers them: a short
		// array here would shift every field after it and produce a plausible
		// wrong model rather than an error.
		NFFNShExp:  512,
		SSM:        SSMConfig{ConvKernel: 4, Groups: 16, Inner: 4096, StateSize: 128, NHeadV: 32},
		LayerKinds: []LayerKind{LayerLinearAttn, LayerLinearAttn, LayerLinearAttn, LayerFullAttn},
		// What a writer states for a model with a delta rule.
		DeltaDecay: DeltaDecaySoftplus(), DeltaGate: DeltaGateSiLU(),
	}
	cfg.NLayer = uint32(len(cfg.LayerKinds))
	got, err := decodeConfig(encodeConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, cfg) {
		t.Errorf("config round-trip:\n got %+v\nwant %+v", got, cfg)
	}

	voc := &Vocab{
		Kind:   VocabBPE,
		Tokens: []string{"<unk>", "Ġthe", "🙂", "with space"},
		Scores: []float32{0, -1, -2, -3},
		Kinds:  []TokenKind{TokenUnknown, TokenNormal, TokenNormal, TokenUserDefined},
		// A merge whose side contains a space, which the joined "left right"
		// form cannot represent.
		Merges: []Merge{{"Ġt", "he"}, {"with", " space"}},
		Added:  []AddedToken{{ID: 3, Content: "<|im_start|>", Special: true, LStrip: true, SingleWord: true}},
		BOS:    1, EOS: 2, Unk: 0, Pad: -1, Sep: -1, Mask: -1, Stop: []int32{3, 1},
		AddBOS: true, AddEOS: false, AddSpacePrefix: true, ByteFallback: true, IgnoreMerges: true,
		Pre: []PreOp{
			{Kind: PreSplit, Contractions: true, CaseFold: true, LetterMarks: true, DigitGroup: 3},
			{Kind: PreByteLevel, UseRegex: true, AddPrefixSpace: false},
			{Kind: PreDigits, Individual: true},
			{Kind: PrePunctuation, Behavior: "Isolated"},
		},
		PreName:   "llama-bpe",
		Templates: []ChatTemplate{{"", "{{ bos }}"}, {"tool_use", "{{ tools }}"}},
	}
	gvo, err := decodeVocab(encodeVocab(voc))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(gvo, voc) {
		t.Errorf("vocab round-trip:\n got %+v\nwant %+v", gvo, voc)
	}

	// The stop ids ride a tail behind the per-op flags, which are then
	// written even when no op sets one so a reader can find where it starts;
	// here with no op at all.
	sv := *voc
	sv.Pre = nil
	if got, err := decodeVocab(encodeVocab(&sv)); err != nil {
		t.Fatal(err)
	} else if !reflect.DeepEqual(got, &sv) {
		t.Errorf("vocab round-trip with stop ids and no ops:\n got %+v\nwant %+v", got, &sv)
	}
	// A pattern stage's regex and invert flag ride the last tail, which then
	// writes every tail before it (an empty tool form among them); with no
	// stop ids and no tool form here, so the tail is reached on its own.
	pv := *voc
	pv.Stop = nil
	pv.Pre = []PreOp{
		{Kind: PrePattern, Pattern: `\p{N}{1,3}`, Behavior: "Isolated"},
		{Kind: PreDigits, Individual: true},
		{Kind: PrePattern, Pattern: "[0-9]", Behavior: "MergedWithNext", Invert: true},
		{Kind: PreByteLevel},
	}
	if got, err := decodeVocab(encodeVocab(&pv)); err != nil {
		t.Fatal(err)
	} else if !reflect.DeepEqual(got, &pv) {
		t.Errorf("vocab round-trip with pattern stages:\n got %+v\nwant %+v", got, &pv)
	}
	// A pattern stage that lost its pattern is refused, not run as a split on
	// nothing.
	nopat := pv
	nopat.Pre = []PreOp{{Kind: PrePattern, Behavior: "Isolated"}}
	if _, err := decodeVocab(encodeVocab(&nopat)); err == nil {
		t.Error("a pattern stage with no pattern was accepted")
	}
	// An id the token table does not hold is refused, not carried to a
	// generation loop that compares against it forever.
	bad := *voc
	bad.Stop = []int32{int32(len(voc.Tokens))}
	if _, err := decodeVocab(encodeVocab(&bad)); err == nil {
		t.Error("a stop id past the token table was accepted")
	}
	// The normalizer's stages ride the last tail of all, which then writes
	// every tail before it. A vocabulary that states none writes no byte of
	// it, which is what keeps every container written before the field
	// existed byte-for-byte what it was.
	nv := *voc
	nv.Norm = []NormOp{
		{Kind: NormNFD},
		{Kind: NormStripAccents},
		{Kind: NormLowercase},
		{Kind: NormStrip, Left: true, Right: true},
		{Kind: NormReplace, Pattern: " ", Content: "▁"},
		{Kind: NormPrepend, Content: "▁"},
	}
	if got, err := decodeVocab(encodeVocab(&nv)); err != nil {
		t.Fatal(err)
	} else if !reflect.DeepEqual(got, &nv) {
		t.Errorf("vocab round-trip with normalizer stages:\n got %+v\nwant %+v", got, &nv)
	}
	if n := len(encodeVocab(&nv)) - len(encodeVocab(voc)); n <= 0 {
		t.Errorf("the normalizer's stages added %d bytes to the record", n)
	}
	// A stage that lost what it rewrites, and a kind this build does not
	// read, are refused rather than run as a rewrite of nothing.
	for _, c := range []struct {
		name string
		op   NormOp
	}{
		{"a Replace with no pattern", NormOp{Kind: NormReplace, Content: "x"}},
		{"a Prepend with nothing to prepend", NormOp{Kind: NormPrepend}},
		{"an unread kind", NormOp{Kind: 200}},
	} {
		broken := *voc
		broken.Norm = []NormOp{c.op}
		if _, err := decodeVocab(encodeVocab(&broken)); err == nil {
			t.Errorf("%s was accepted", c.name)
		}
	}
}

// A section is untrusted input and must error, never panic, for any bytes
// (RULE 9).
func TestSectionsRefuseGarbage(t *testing.T) {
	full := encodeVocab(&Vocab{
		Kind: VocabSPM, Tokens: []string{"a", "b"}, Scores: []float32{0, 1},
		Kinds: []TokenKind{TokenNormal, TokenNormal}, PreName: "x",
	})
	// Every truncation of a valid section.
	for i := 0; i < len(full); i++ {
		func() {
			defer func() {
				if p := recover(); p != nil {
					t.Fatalf("decodeVocab panicked on a %d-byte prefix: %v", i, p)
				}
			}()
			decodeVocab(full[:i])
		}()
	}
	// A count field that claims more than the file holds.
	b := append([]byte(nil), full...)
	b[1], b[2], b[3], b[4] = 0xFF, 0xFF, 0xFF, 0x7F // token count
	if _, err := decodeVocab(b); err == nil {
		t.Error("a vocab claiming 2 billion tokens was accepted")
	} else if !strings.Contains(err.Error(), "elements") && !strings.Contains(err.Error(), "truncated") {
		t.Errorf("refused with %q, which does not say what was wrong", err)
	}
	if _, err := decodeConfig([]byte{1, 2, 3}); err == nil {
		t.Error("a 3-byte config was accepted")
	}
	// The record names no architecture: its first two bytes are the slot a
	// pre-v31 record carried a code in, kept so nothing after it moves, and
	// they are zero. The architecture is the converter's alone and a name.
	if b := encodeConfig(&Config{NLayer: 1}); b[0] != 0 || b[1] != 0 {
		t.Errorf("the config record names architecture %d", uint16(b[0])|uint16(b[1])<<8)
	}
}
