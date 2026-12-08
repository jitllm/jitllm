package convert

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
)

// hfWordPieceShape is the part of a WordPiece tokenizer.json the container's
// one WordPiece stage (jlm.PreBert) states: BertNormalizer, BertPreTokenizer
// and the model's continuation prefix and word limit.
type hfWordPieceShape struct {
	Normalizer *struct {
		Type               string `json:"type"`
		CleanText          *bool  `json:"clean_text"`
		HandleChineseChars *bool  `json:"handle_chinese_chars"`
		StripAccents       *bool  `json:"strip_accents"`
		Lowercase          *bool  `json:"lowercase"`
	} `json:"normalizer"`
	PreTokenizer *struct {
		Type string `json:"type"`
	} `json:"pre_tokenizer"`
	Model struct {
		Prefix   *string `json:"continuing_subword_prefix"`
		MaxChars *int    `json:"max_input_chars_per_word"`
	} `json:"model"`
}

// hfWordPiece is a WordPiece tokenizer.json as the container states one: the
// word-initial piece marked ("▁the" for "the", "ing" for "##ing"), BERT's
// normaliser's two options in its one stage, and the post-processor's
// opening and closing specials. A shape the stage does not state is refused.
func hfWordPiece(dir hfDir, p string, b []byte, tj *hfTokenizer, nvocab uint32) (*jlm.Vocab, error) {
	var sh hfWordPieceShape
	if err := json.Unmarshal(b, &sh); err != nil {
		return nil, fmt.Errorf("convert: %s: %w", p, err)
	}
	n := sh.Normalizer
	if n == nil || n.Type != "BertNormalizer" {
		return nil, fmt.Errorf("convert: %s: a WordPiece tokenizer whose normalizer is not BertNormalizer: %w", p, ErrNotImplemented)
	}
	if (n.CleanText != nil && !*n.CleanText) || (n.HandleChineseChars != nil && !*n.HandleChineseChars) {
		return nil, fmt.Errorf("convert: %s: a BertNormalizer that keeps control characters or leaves CJK "+
			"ideographs joined: %w", p, ErrNotImplemented)
	}
	if sh.PreTokenizer == nil || sh.PreTokenizer.Type != "BertPreTokenizer" {
		return nil, fmt.Errorf("convert: %s: a WordPiece tokenizer whose pre-tokenizer is not BertPreTokenizer: %w", p, ErrNotImplemented)
	}
	if pre := sh.Model.Prefix; pre != nil && *pre != "##" {
		return nil, fmt.Errorf("convert: %s: a continuation prefix of %q, where the container marks \"##\": %w", p, *pre, ErrNotImplemented)
	}
	if m := sh.Model.MaxChars; m != nil && *m != 100 {
		return nil, fmt.Errorf("convert: %s: max_input_chars_per_word %d, where the tokenizer reads 100: %w", p, *m, ErrNotImplemented)
	}
	lower := n.Lowercase == nil || *n.Lowercase
	strip := lower
	if n.StripAccents != nil {
		strip = *n.StripAccents
	}

	toks, err := hfTokenTable(p, tj, nvocab)
	if err != nil {
		return nil, err
	}
	v := &jlm.Vocab{Kind: jlm.VocabWPM, BOS: -1, EOS: -1, Unk: -1, Pad: -1, Sep: -1, Mask: -1}
	v.Kinds = make([]jlm.TokenKind, len(toks))
	for i := range v.Kinds {
		v.Kinds[i] = jlm.TokenNormal
	}
	for i := len(tj.Model.Vocab); i < len(toks); i++ {
		v.Kinds[i] = jlm.TokenUnused
	}
	added := map[int32]bool{}
	for _, a := range tj.AddedTokens {
		if a.ID < 0 || int(a.ID) >= len(v.Kinds) {
			return nil, fmt.Errorf("convert: %s: added token %q has id %d, outside a %d-entry table",
				p, a.Content, a.ID, len(v.Kinds))
		}
		added[a.ID] = true
		toks[a.ID] = a.Content
		v.Kinds[a.ID] = jlm.TokenUserDefined
		if a.Special {
			v.Kinds[a.ID] = jlm.TokenControl
		}
		v.Added = append(v.Added, jlm.AddedToken{
			ID: a.ID, Content: a.Content, Special: a.Special,
			LStrip: a.LStrip, RStrip: a.RStrip,
			Normalized: a.Normalized, SingleWord: a.SingleWord,
		})
	}
	index := make(map[string]int32, len(toks))
	for i, s := range toks {
		if _, dup := index[s]; !dup {
			index[s] = int32(i)
		}
	}
	for i, s := range toks {
		switch {
		case added[int32(i)] || i >= len(tj.Model.Vocab):
		case strings.HasPrefix(s, "##") && len(s) > 2:
			toks[i] = s[2:]
		default:
			toks[i] = spaceMarkPiece + s
		}
	}
	v.Tokens = toks
	v.Pre = []jlm.PreOp{{Kind: jlm.PreBert, CaseFold: lower, LetterMarks: !strip}}
	v.PreName = "tokenizer.json"

	tc, err := readHFTokenizerConfig(dir)
	if err != nil {
		return nil, err
	}
	for _, s := range []struct {
		raw json.RawMessage
		dst *int32
	}{
		{tc.Cls, &v.BOS}, {tc.Sep, &v.EOS}, {tc.Unk, &v.Unk},
		{tc.Pad, &v.Pad}, {tc.Sep, &v.Sep}, {tc.Mask, &v.Mask},
	} {
		if content, ok := hfTokenContent(s.raw); ok {
			if id, ok := index[content]; ok {
				*s.dst = id
			}
		}
	}
	if v.Unk < 0 && tj.Model.UnkToken != nil {
		if id, ok := index[*tj.Model.UnkToken]; ok {
			v.Unk = id
		}
	}
	if v.Unk < 0 {
		return nil, fmt.Errorf("convert: %s: a WordPiece tokenizer names no unknown token, which a word "+
			"no piece covers becomes", p)
	}
	var first, last int32
	v.AddBOS, v.AddEOS, first, last = hfTemplateIDs(tj.PostProcessor)
	if v.AddBOS {
		v.BOS = first
	}
	if v.AddEOS {
		v.EOS = last
	}
	if v.Sep < 0 {
		v.Sep = v.EOS
	}
	if v.Templates, err = hfTemplates(dir, tc.ChatTemplate); err != nil {
		return nil, err
	}
	return v, nil
}

// spaceMarkPiece marks a WordPiece vocabulary's word-initial pieces in the
// container, as tok's WordPiece matches them.
const spaceMarkPiece = "▁"
