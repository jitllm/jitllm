package tok

import (
	"fmt"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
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
	ops   []jlm.NormOp
	runes bool // every stage is rune-wise, so one pass over normText does it
	spans bool // every stage keeps source spans
}

// normRuneWise reports whether a stage maps runes to runes with each output
// rune's source known: those run through normText.run, which carries the spans
// EncodeOffsets reads.
func normRuneWise(k jlm.NormOpKind) bool {
	switch k {
	case jlm.NormNFC, jlm.NormNFD, jlm.NormLowercase, jlm.NormStripAccents, jlm.NormStrip:
		return true
	}
	return false
}

// buildNormalizer composes the stages, refusing a kind it cannot run.
func buildNormalizer(ops []jlm.NormOp) (*normStages, error) {
	if len(ops) == 0 {
		return nil, nil
	}
	n := &normStages{ops: ops, runes: true, spans: true}
	for i, op := range ops {
		switch op.Kind {
		case jlm.NormNFC, jlm.NormNFD, jlm.NormLowercase, jlm.NormStripAccents:
		case jlm.NormStrip:
			if !op.Left && !op.Right {
				return nil, fmt.Errorf("tok: normalizer stage %d strips neither side", i)
			}
		case jlm.NormReplace:
			if op.Pattern == "" {
				return nil, fmt.Errorf("tok: normalizer stage %d replaces the empty string", i)
			}
		case jlm.NormPrepend:
			if op.Content == "" {
				return nil, fmt.Errorf("tok: normalizer stage %d prepends nothing", i)
			}
		default:
			return nil, fmt.Errorf("tok: normalizer stage %d is kind %d, which this build does not run", i, op.Kind)
		}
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
		case pretok.NormNFC, pretok.NormNFD, pretok.NormLowercase, pretok.NormStripAccents,
			pretok.NormStrip, pretok.NormPrepend:
		case pretok.NormReplace:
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
		if len(nz.ops) == 1 && nz.ops[0].Kind == jlm.NormNFC && nfcStable(text) {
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
		case jlm.NormPrepend:
			text = op.Content + text
		case jlm.NormReplace:
			text = strings.ReplaceAll(text, op.Pattern, op.Content)
		}
		i++
	}
	return text
}

// normSpanStages is the stage list EncodeOffsets runs: the container's
// stages, which it reaches only once they all keep spans.
func (v *Vocab) normSpanStages() []jlm.NormOp {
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
