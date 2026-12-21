package tok

import (
	"fmt"
	"strings"

	"github.com/jitllm/jitllm/tok/pretok"
)

// The normalizer, run from the stages the container states (jlm.Vocab.Norm) as
// the pre-tokenizer is run from its own. Each stage rewrites the text of one
// run before the splitting stages see it, in the file's order.
//
// What this package can RUN is narrower than what a tokenizer.json can SAY,
// and the gap is named rather than approximated: CheckNorms is what the
// converter asks before it writes a vocabulary, so a shape with no stage here
// is refused at conversion, where there is a file in front of a person,
// instead of at the first Encode.

// normStages is the normalizer built for one model: the container's stages,
// and whether every one of them keeps each output rune's source span (which
// EncodeOffsets needs).
type normStages struct {
	ops   []pretok.Norm
	runes bool // every stage is rune-wise, so one pass over normText does it
	spans bool // every stage keeps source spans
}

// normRuneWise reports whether a stage maps runes to runes with each output
// rune's source known: those run through normText.run, which carries the spans
// EncodeOffsets reads.
func normRuneWise(k pretok.NormKind) bool {
	switch k {
	case pretok.NormNFC, pretok.NormNFD, pretok.NormLowercase, pretok.NormStripAccents, pretok.NormStrip:
		return true
	}
	return false
}

// buildNormalizer composes the stages, refusing what this package cannot run
// (CheckNorms) before any of it reaches a text.
func buildNormalizer(ns []pretok.Norm) (*normStages, error) {
	if len(ns) == 0 {
		return nil, nil
	}
	if err := CheckNorms(ns); err != nil {
		return nil, fmt.Errorf("tok: %w", err)
	}
	n := &normStages{ops: ns, runes: true, spans: true}
	for _, op := range ns {
		if !normRuneWise(op.Kind) {
			// Prepend and Replace put bytes in the text that came from no
			// rune of the original, so no span maps back to it.
			n.runes, n.spans = false, false
		}
	}
	return n, nil
}

// CheckNorms refuses a normalizer this package could not run, by name: the
// shapes a tokenizer.json states that have no stage here, and why.
//
// It is what the converter asks of a parsed normalizer before stating it, so
// the refusal lands at conversion. Each message names what the shape would
// take, because "not implemented" without that is a dead end for whoever
// reads it.
func CheckNorms(ns []pretok.Norm) error {
	for _, n := range ns {
		switch n.Kind {
		case pretok.NormNFC, pretok.NormNFD, pretok.NormLowercase, pretok.NormStripAccents:
		case pretok.NormStrip:
			if !n.Left && !n.Right {
				return fmt.Errorf("a Strip normalizer that strips neither side")
			}
		case pretok.NormPrepend:
			if n.Content == "" {
				return fmt.Errorf("a Prepend normalizer with nothing to prepend")
			}
		case pretok.NormReplace:
			if n.Pattern == "" {
				return fmt.Errorf("a Replace normalizer with nothing to replace")
			}
			if n.Regex {
				return fmt.Errorf("a Replace normalizer whose pattern is a regex (%q) is not implemented: "+
					"the pattern engine here splits text and does not substitute in it, so this needs a "+
					"substitution over a compiled pattern; a literal pattern runs", n.Pattern)
			}
		case pretok.NormNFKC, pretok.NormNFKD:
			return fmt.Errorf("the %s normalizer is not implemented: the pinned Unicode tables "+
				"(tok/unicodedata.go, UCD 15.1.0) carry canonical decompositions only, and a "+
				"compatibility form needs the compatibility mappings generated beside them "+
				"(scripts/genunicode)", n.Kind)
		case pretok.NormBert:
			return fmt.Errorf("a BertNormalizer is not implemented outside a WordPiece vocabulary, " +
				"where it is the WordPiece stage itself: it cleans, spaces CJK and strips accents in " +
				"one pass with the splitter, and running it before a byte-level pipeline is a stage " +
				"of its own")
		case pretok.NormPrecompiled:
			return fmt.Errorf("a Precompiled normalizer is not implemented: its charsmap is a binary " +
				"table in the file (sentencepiece's), and reading it is a format of its own")
		case pretok.NormNmt:
			return fmt.Errorf("an Nmt normalizer is not implemented: it drops and maps the control " +
				"characters sentencepiece lists, which is a table this build does not carry")
		case pretok.NormByteLevel:
			return fmt.Errorf("a ByteLevel normalizer is not implemented: byte encoding here is a " +
				"pre-tokenizer stage, and as a normalizer it would encode the text twice")
		default:
			return fmt.Errorf("normalizer %v is not implemented", n.Kind)
		}
	}
	return nil
}

// normApply runs the stages over one run of text. The result is text itself
// where the stages change nothing, which is the common case.
func (v *Vocab) normApply(text string, sc *bpeScratch) string {
	nz := v.norm
	if nz == nil {
		return text
	}
	if nz.runes {
		// NFC alone over text that cannot compose is the whole pipeline doing
		// nothing, which is most prompts.
		if len(nz.ops) == 1 && nz.ops[0].Kind == pretok.NormNFC && nfcStable(text) {
			return text
		}
		sc.norm.run(text, 0, nz.ops)
		if string(sc.norm.out) == text {
			return text
		}
		return string(sc.norm.out)
	}
	for i := 0; i < len(nz.ops); {
		if normRuneWise(nz.ops[i].Kind) {
			j := i
			for j < len(nz.ops) && normRuneWise(nz.ops[j].Kind) {
				j++
			}
			sc.norm.run(text, 0, nz.ops[i:j])
			if string(sc.norm.out) != text {
				text = string(sc.norm.out)
			}
			i = j
			continue
		}
		switch op := nz.ops[i]; op.Kind {
		case pretok.NormPrepend:
			text = op.Content + text
		case pretok.NormReplace:
			text = strings.ReplaceAll(text, op.Pattern, op.Content)
		}
		i++
	}
	return text
}

// normSpanStages is the stage list EncodeOffsets runs: the container's
// stages, which it reaches only once they all keep spans.
func (v *Vocab) normSpanStages() []pretok.Norm {
	if v.norm == nil {
		return nil
	}
	return v.norm.ops
}

// kinds names the stages, for a refusal.
func (n *normStages) kinds() string {
	var b strings.Builder
	for i, op := range n.ops {
		if i > 0 {
			b.WriteString(" -> ")
		}
		b.WriteString(op.Kind.String())
	}
	return b.String()
}
