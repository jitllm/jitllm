package pretok

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// The normalizer: the half of a tokenizer.json that rewrites the text before
// the stages beside it split it. It is read as data, exactly as the
// pre-tokenizer is -- a type and its parameters, in the file's order -- so
// that a shape nobody has met yet reaches the converter as a record it can
// state or refuse by name, rather than as a case to add to a reader (RULE 7m:
// the artefact is the authority, and the list of what it may say belongs to
// the artefact, not to Go).
//
// Which of these a tokenizer can RUN is the tokenizer's question (tok's
// CheckNorms), asked at conversion so the refusal lands where a person is in
// front of the file.

// NormKind is one normalizer stage, by the tokenizers library's names.
type NormKind uint8

const (
	// NormNFC, NormNFD, NormNFKC and NormNFKD are the four Unicode
	// normalization forms, each the library's stage of that name.
	NormNFC NormKind = iota + 1
	NormNFD
	NormNFKC
	NormNFKD
	// NormLowercase is the library's Lowercase: every character lowercased.
	NormLowercase
	// NormStrip trims whitespace, on the sides its parameters name.
	NormStrip
	// NormStripAccents FILTERS combining marks and does not decompose, which
	// is what the library's standalone stage does: a composed "é" survives
	// it, and only an NFD before it leaves a mark to strip. (BertNormalizer
	// decomposes on its own; see NormBert.)
	NormStripAccents
	// NormReplace rewrites every occurrence of Pattern with Content. The
	// pattern is a literal unless Regex is set.
	NormReplace
	// NormPrepend puts Content in front of the text.
	NormPrepend
	// NormBert is BertNormalizer: control characters dropped, CJK ideographs
	// spaced, and its own NFD-and-filter accent stripping and lowercasing.
	// It is one stage because the library makes it one.
	NormBert
	// NormNmt is the library's Nmt: sentencepiece's control-character
	// cleaning.
	NormNmt
	// NormByteLevel is a ByteLevel NORMALIZER (the library has one beside the
	// pre-tokenizer of that name).
	NormByteLevel
	// NormPrecompiled is sentencepiece's precompiled charsmap, a binary table
	// in the file. Stated so it can be refused by name; nothing here reads
	// the table.
	NormPrecompiled
)

func (k NormKind) String() string {
	switch k {
	case NormNFC:
		return "NFC"
	case NormNFD:
		return "NFD"
	case NormNFKC:
		return "NFKC"
	case NormNFKD:
		return "NFKD"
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
	case NormBert:
		return "BertNormalizer"
	case NormNmt:
		return "Nmt"
	case NormByteLevel:
		return "ByteLevel"
	case NormPrecompiled:
		return "Precompiled"
	}
	return "?"
}

// Norm is one normalizer stage with every parameter it takes.
type Norm struct {
	Kind NormKind

	// NormBert. StripAccents is resolved here rather than stored as the
	// file's null: an absent strip_accents follows lowercase, as in the
	// tokenizers library, and a record that keeps the null makes every reader
	// resolve it again.
	CleanText, ChineseChars, Lowercase, StripAccents bool

	// NormStrip.
	Left, Right bool

	// NormReplace and NormPrepend.
	Pattern string // Replace's; Regex says whether it is a regex or a literal
	Content string
	Regex   bool
}

// ParseNormalizer reads the ordered normalizer stages out of a HuggingFace
// tokenizer.json. A file whose normalizer is null or absent has no stages,
// which is not an error: most byte-level BPE artefacts state none.
//
// r may hold only a prefix of the file, as for ParsePreTokenizer: the
// normalizer sits near the top and the vocabulary below it is not read.
func ParseNormalizer(r io.Reader) ([]Norm, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("tok: reading tokenizer.json: %w", err)
	}
	obj, null, err := NormalizerObject(b)
	if err != nil {
		return nil, err
	}
	if null {
		return nil, nil
	}
	return ParseNormalizerValue(obj)
}

// ParseNormalizerValue reads the stages out of a normalizer value already cut
// from a tokenizer.json (a caller that has unmarshalled the file holds one).
// A null or empty value has no stages.
func ParseNormalizerValue(value []byte) ([]Norm, error) {
	s := strings.TrimSpace(string(value))
	if s == "" || s == "null" {
		return nil, nil
	}
	var node any
	if err := json.Unmarshal([]byte(s), &node); err != nil {
		return nil, fmt.Errorf("tok: normalizer does not parse: %w", err)
	}
	ns, err := flattenNormalizer(node)
	if err != nil {
		return nil, err
	}
	if err := ValidateNorms(ns); err != nil {
		return nil, err
	}
	return ns, nil
}

// NormalizerObject returns the complete normalizer value out of a
// tokenizer.json (or a prefix of one) by balancing braces, never by scanning
// for a field. null reports an explicit null, which is a normalizer of no
// stages rather than a malformed file.
func NormalizerObject(b []byte) (obj []byte, null bool, err error) {
	o, isNull, err := jsonMemberObject(string(b), "normalizer")
	if err != nil {
		return nil, false, err
	}
	return []byte(o), isNull, nil
}

// jsonMemberObject is the object value of a top-level member, cut out by
// balancing braces from the member's name. It is how both halves of the
// pipeline are found: scanning for the next "{" would walk into model.vocab on
// a file whose value is null.
func jsonMemberObject(s, key string) (obj string, null bool, err error) {
	q := `"` + key + `"`
	i := strings.Index(s, q)
	if i < 0 {
		return "", false, fmt.Errorf("tok: no %s in the first %d bytes", q, len(s))
	}
	v := strings.TrimLeft(s[i+len(q):], " \t\r\n")
	v = strings.TrimPrefix(v, ":")
	v = strings.TrimLeft(v, " \t\r\n")
	if strings.HasPrefix(v, "null") {
		return "", true, nil
	}
	if !strings.HasPrefix(v, "{") {
		return "", false, fmt.Errorf("tok: %s is not an object", q)
	}
	start := len(s) - len(v)
	depth, inStr, esc := 0, false, false
	for k := start; k < len(s); k++ {
		c := s[k]
		if inStr {
			switch {
			case esc:
				esc = false
			case c == '\\':
				esc = true
			case c == '"':
				inStr = false
			}
			continue
		}
		switch c {
		case '"':
			inStr = true
		case '{':
			depth++
		case '}':
			if depth--; depth == 0 {
				return s[start : k+1], false, nil
			}
		}
	}
	return "", false, fmt.Errorf("tok: %s object truncated at %d bytes", q, len(s))
}

// flattenNormalizer walks a Sequence into an ordered stage list. A type this
// package does not know is an error naming it: a normalizer rewrites the text,
// so skipping one silently tokenizes a different string.
func flattenNormalizer(node any) ([]Norm, error) {
	n, ok := node.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("tok: a normalizer stage that is not an object")
	}
	t, _ := n["type"].(string)
	boolAt := func(k string, dflt bool) bool {
		if v, ok := n[k].(bool); ok {
			return v
		}
		return dflt
	}
	strAt := func(k string) string {
		v, _ := n[k].(string)
		return v
	}
	switch t {
	case "Sequence":
		var out []Norm
		lst, _ := n["normalizers"].([]any)
		for _, v := range lst {
			ns, err := flattenNormalizer(v)
			if err != nil {
				return nil, err
			}
			out = append(out, ns...)
		}
		return out, nil
	case "NFC", "NFD", "NFKC", "NFKD":
		return []Norm{{Kind: map[string]NormKind{
			"NFC": NormNFC, "NFD": NormNFD, "NFKC": NormNFKC, "NFKD": NormNFKD,
		}[t]}}, nil
	case "Lowercase":
		return []Norm{{Kind: NormLowercase}}, nil
	case "Strip":
		return []Norm{{Kind: NormStrip, Left: boolAt("strip_left", true), Right: boolAt("strip_right", true)}}, nil
	case "StripAccents":
		return []Norm{{Kind: NormStripAccents}}, nil
	case "Nmt":
		return []Norm{{Kind: NormNmt}}, nil
	case "ByteLevel":
		return []Norm{{Kind: NormByteLevel}}, nil
	case "Precompiled":
		return []Norm{{Kind: NormPrecompiled}}, nil
	case "Prepend":
		return []Norm{{Kind: NormPrepend, Content: strAt("prepend")}}, nil
	case "Replace":
		op := Norm{Kind: NormReplace, Content: strAt("content")}
		p, ok := n["pattern"].(map[string]any)
		if !ok {
			return nil, fmt.Errorf("tok: a Replace normalizer with no pattern")
		}
		switch {
		case p["Regex"] != nil:
			op.Pattern, op.Regex = p["Regex"].(string), true
		case p["String"] != nil:
			op.Pattern, _ = p["String"].(string)
		default:
			return nil, fmt.Errorf("tok: a Replace normalizer whose pattern is neither a String nor a Regex")
		}
		return []Norm{op}, nil
	case "BertNormalizer":
		op := Norm{
			Kind:         NormBert,
			CleanText:    boolAt("clean_text", true),
			ChineseChars: boolAt("handle_chinese_chars", true),
			Lowercase:    boolAt("lowercase", true),
		}
		// strip_accents absent or null follows lowercase, as in the library.
		op.StripAccents = op.Lowercase
		if v, ok := n["strip_accents"].(bool); ok {
			op.StripAccents = v
		}
		return []Norm{op}, nil
	}
	if t == "" {
		return nil, fmt.Errorf("tok: a normalizer stage with no type")
	}
	return nil, fmt.Errorf("tok: normalizer %q is not one the tokenizers library defines", t)
}

// ValidateNorms reports whether every stage is well formed, which is the half
// of the question that belongs to the artefact. Whether a tokenizer can run it
// is tok's (CheckNorms).
func ValidateNorms(ns []Norm) error {
	for _, n := range ns {
		switch n.Kind {
		case NormReplace:
			if n.Pattern == "" {
				return fmt.Errorf("pretok: a Replace stage with no pattern")
			}
		case NormPrepend:
			if n.Content == "" {
				return fmt.Errorf("pretok: a Prepend stage with nothing to prepend")
			}
		case NormStrip:
			if !n.Left && !n.Right {
				return fmt.Errorf("pretok: a Strip stage that strips neither side")
			}
		case NormNFC, NormNFD, NormNFKC, NormNFKD, NormLowercase, NormStripAccents,
			NormBert, NormNmt, NormByteLevel, NormPrecompiled:
		default:
			return fmt.Errorf("pretok: normalizer kind %d is not one this model defines", n.Kind)
		}
	}
	return nil
}
