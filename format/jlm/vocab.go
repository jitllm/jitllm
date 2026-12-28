package jlm

// The container's tokenizer section. It carries the parsed pre-tokenizer ops,
// not a name for one: the source stores a family label that every engine maps
// through a hand-maintained table. Resolving it once at conversion (from the
// name, or better the model's own tokenizer.json) means an unknown name is a
// conversion-time question, IgnoreMerges and ByteFallback are stored rather
// than inferred, and PreName (the label the source claimed) sits beside Pre
// (what runs) with nothing resolving one from the other at load.

// VocabKind is the tokenization algorithm.
type VocabKind uint8

const (
	VocabNone VocabKind = 0
	VocabSPM  VocabKind = 1 // score-driven longest-match, byte tokens for the rest
	VocabBPE  VocabKind = 2 // byte-level, merge-rank driven
	VocabWPM  VocabKind = 3 // WordPiece
	// VocabBPESPM is SentencePiece-style BPE (Gemma 4's "gemma4" tokenizer):
	// spaces become U+2581, then merges by rank run over the UTF-8 characters
	// of the whole run, with no pre-tokenizer split and no byte-level
	// alphabet, and a character the vocabulary lacks becomes its bytes'
	// <0xNN> tokens. A reader that predates it refuses the kind.
	VocabBPESPM VocabKind = 4
)

func (k VocabKind) String() string {
	switch k {
	case VocabSPM:
		return "spm"
	case VocabBPE:
		return "bpe"
	case VocabWPM:
		return "wpm"
	case VocabBPESPM:
		return "bpe-spm"
	}
	return "vocab(" + itoa(uint64(k)) + ")"
}

// TokenKind classifies one vocabulary entry.
type TokenKind uint8

const (
	TokenNormal      TokenKind = 1
	TokenUnknown     TokenKind = 2
	TokenControl     TokenKind = 3 // <s>, <|im_start|>: matched literally, never merged
	TokenUserDefined TokenKind = 4
	TokenUnused      TokenKind = 5
	TokenByte        TokenKind = 6 // <0xNN>
)

// 5 and 6 are the source's order, which convert/vocab.go copies verbatim
// from a GGUF's token_type and tok reads 6 as a byte token.

// PreOpKind is one stage of the pre-tokenizer pipeline.
type PreOpKind uint8

const (
	PreSplit       PreOpKind = 1 // the contraction/letter/digit/other regex family
	PreByteLevel   PreOpKind = 2 // GPT-2 byte encoding, optionally with its own regex
	PreDigits      PreOpKind = 3
	PrePunctuation PreOpKind = 4
	// PreWordPiece is the normaliser and pre-tokenizer a WordPiece
	// vocabulary runs before its longest-match, as one stage: control
	// characters dropped, text split on whitespace, and every punctuation
	// mark, ASCII symbol and CJK ideograph made a word of its own.
	//
	// Two of PreOp's fields carry its options:
	//
	//	CaseFold     lowercase (BertNormalizer.lowercase)
	//	LetterMarks  keep combining marks; false strips accents, which is
	//	             BertNormalizer.strip_accents (NFD, then drop \p{Mn})
	//
	// LetterMarks reads as it does for PreSplit ("marks are part of the
	// letters"). Reusing the two fields keeps this a new code, not a new
	// record layout.
	PreWordPiece PreOpKind = 5
	// PreDigitTriples isolates each run of three ASCII digits (HuggingFace's
	// Split on "[0-9][0-9][0-9]", Isolated), falcon's last stage. See
	// pretok.OpDigitTriples. No parameters, so a new code, not a new record
	// layout; an older reader falls back to its own table row for the name.
	PreDigitTriples PreOpKind = 6
	// PrePunctDefault isolates runs of "[\p{P}\$\+<=>\^~\|]",
	// the first stage of the pipeline a vocabulary with no pre name gets
	// (pretok.DefaultBPE). No parameters; a new code, as above.
	PrePunctDefault PreOpKind = 7
	// Codes 8 to 11 named a split by the pipeline it came from; since v32
	// every such split is its pattern (PrePattern). A container carrying one
	// is refused, naming its conversion again: the numbers are never reused.
	PreRetiredLo PreOpKind = 8
	PreRetiredHi PreOpKind = 11
	// PrePattern is a Split as the model's tokenizer.json writes it: its
	// regex (Pattern), behavior (Behavior) and Invert, run by the tokenizer's
	// pattern engine. The pattern and the invert flag travel in the vocab
	// record's last optional tail, after a tool form that is then always
	// written, empty when the model has none. A reader that predates the kind
	// refuses the container by its version (v32).
	PrePattern PreOpKind = 12
	// PreNFC is the tokenizer.json's NFC normalizer: the text is composed to
	// Unicode Normalization Form C before the stages after it run. No
	// parameters; a reader that predates the code refuses the vocabulary.
	PreNFC PreOpKind = 13
)

// PreOp is one stage, with every parameter the stage takes. A reader runs these
// in order; there is nothing else to know.
type PreOp struct {
	Kind PreOpKind

	// PreSplit.
	//
	// CaseFold is a real divergence and is stored: artefacts write the
	// contraction alternation (?i:'s|'t|...), and re-implementations expand it
	// to '[sS]', which misses U+017F LONG S under case folding. Which one a
	// container runs is decided at conversion.
	Contractions bool
	CaseFold     bool
	LetterMarks  bool  // [\p{L}\p{M}]+ rather than \p{L}+
	DigitGroup   uint8 // the \p{N} quantifier: 3 for {1,3}, 1 for a bare \p{N}

	// o200k's shape, a different algorithm rather than a parameter of the one
	// above; see pretok.SplitParams. Stored for the same reason as CaseFold.
	CaseRuns       bool // letter runs split by CASE, two alternatives
	SuffixContract bool // the contraction is a suffix of a letter run, not a lone alternative
	PunctSlash     bool // the punctuation run's tail is [\r\n/]* rather than [\r\n]*
	HanRuns        bool // Han is its own run and is subtracted from the letter classes
	// PunctNoNewline: the punctuation run has no [\r\n]* tail (seed-coder).
	// It travels in the vocab record's optional tail (encodeVocab), so it
	// cost no container version; a reader that predates it splits such a
	// vocabulary as llama3's, as every reader did before it existed.
	PunctNoNewline bool

	// PreByteLevel.
	UseRegex       bool
	AddPrefixSpace bool

	// PreDigits.
	Individual bool

	// PrePunctuation; PrePattern's split behavior.
	Behavior string

	// PrePattern.
	Pattern string
	Invert  bool
}

// NormOpKind is one normalizer stage, the half of the tokenizer that rewrites
// the text before the stages above it split it.
//
// A kind exists here only for a stage the tokenizer RUNS: a shape it cannot
// run is refused at conversion, where there is a file in front of a person,
// rather than stored for a loader to refuse later (pretok.NormKind is the
// artefact's full list). PreNFC is the one normalizer a container could state
// before this record existed, and a vocabulary whose normalizer is exactly NFC
// still states it that way, so such a container is byte-for-byte what it was.
type NormOpKind uint8

const (
	NormNFC NormOpKind = 1
	NormNFD NormOpKind = 2
	// NormLowercase is the simple lowercase mapping of the pinned tables; see
	// the divergence it carries in .notes/divergences.md.
	NormLowercase NormOpKind = 3
	NormStrip     NormOpKind = 4
	// NormStripAccents filters combining marks and does not decompose, as the
	// tokenizers library's standalone stage does.
	NormStripAccents NormOpKind = 5
	// NormReplace rewrites every occurrence of a literal Pattern with
	// Content; a regex pattern is refused at conversion.
	NormReplace NormOpKind = 6
	NormPrepend NormOpKind = 7
)

func (k NormOpKind) String() string {
	switch k {
	case NormNFC:
		return "NFC"
	case NormNFD:
		return "NFD"
	case NormLowercase:
		return "Lowercase"
	case NormStrip:
		return "Strip"
	case NormStripAccents:
		return "StripAccents"
	case NormReplace:
		return "Replace"
	case NormPrepend:
		return "Prepend"
	}
	return "norm(" + itoa(uint64(k)) + ")"
}

// NormOp is one normalizer stage with every parameter it takes. A reader runs
// these in order, before the pre-tokenizer stages.
type NormOp struct {
	Kind NormOpKind

	// NormStrip.
	Left, Right bool

	// NormReplace's literal, and NormReplace's and NormPrepend's text.
	Pattern string
	Content string
}

// Merge is one BPE merge rule, as an explicit pair: the source's joined
// "left right" string is ambiguous once either side contains a space.
type Merge struct{ Left, Right string }

// ChatTemplate is one named template. A model may ship several -- a default and
// a tool-calling variant, say -- where the source format has room for exactly
// one and unnamed.
type ChatTemplate struct{ Name, Body string }

// Vocab is the container's tokenizer.
type Vocab struct {
	Kind   VocabKind
	Tokens []string
	Scores []float32    // SPM; empty for BPE
	Kinds  []TokenKind  // parallel to Tokens
	Merges []Merge      // BPE
	Added  []AddedToken // tokens added after training, with their own handling

	// Special ids, -1 when the model has none. Pad, Sep and Mask are carried
	// because an embedding or classification caller needs them.
	BOS, EOS, Unk, Pad, Sep, Mask int32
	// Stop is every id besides EOS that the source states ends a generation:
	// a GGUF's tokenizer.ggml.eot/eom and FIM pad/repo/sep ids, a safetensors
	// model's generation_config eos_token_id list. The tokenizer adds the ids
	// it recognises by name (tok.Vocab.IsEOG). Absent from a container
	// written before it, which then stops on EOS and the names alone.
	Stop []int32

	AddBOS, AddEOS bool
	AddSpacePrefix bool
	ByteFallback   bool // an unmatched byte becomes its <0xNN> token
	// IgnoreMerges emits a pre-token that is already a vocabulary entry whole,
	// instead of splitting it to runes and merging back up. Stored, not
	// inferred from a family name, since the two do not always agree.
	IgnoreMerges bool

	Pre []PreOp // the pipeline, in order
	// Norm is the normalizer, in order: the stages that rewrite the text
	// before Pre splits it, as the model's own tokenizer.json states them.
	// Empty is "the normalizer this vocabulary needs is said by Pre's leading
	// PreNFC, by AddSpacePrefix, or by nothing at all" -- see NormOpKind. It
	// travels in the vocab record's last optional tail, so a vocabulary that
	// states none writes the bytes it wrote before the field existed.
	Norm []NormOp
	// PreName is the label the source claimed, kept for provenance and
	// diagnostics. Nothing resolves a pipeline from it.
	PreName string

	Templates []ChatTemplate
	// Tools is how the model writes a tool call, stated from the template a
	// request with tools renders (convert.ToolFormOf). Absent from a
	// container written before it, which is refused tool calls.
	Tools ToolForm
}

// AddedToken is a token introduced after training, which the pre-tokenizer must
// match literally and whose surrounding whitespace handling is its own.
type AddedToken struct {
	ID         int32
	Content    string
	Special    bool
	LStrip     bool
	RStrip     bool
	Normalized bool
	SingleWord bool
}

// Template returns the named chat template. "" is the model's default: an
// unnamed one, else the one named "default" (transformers' choice from a named
// list), else the first.
func (v *Vocab) Template(name string) (string, bool) {
	for i := range v.Templates {
		if v.Templates[i].Name == name {
			return v.Templates[i].Body, true
		}
	}
	if name != "" {
		return "", false
	}
	for i := range v.Templates {
		if v.Templates[i].Name == "default" {
			return v.Templates[i].Body, true
		}
	}
	if len(v.Templates) > 0 {
		return v.Templates[0].Body, true
	}
	return "", false
}
