package tok

import (
	"unicode/utf8"

	"github.com/jitllm/jitllm/tok/pretok"
)

// NFC, one of the normalizer stages a tokenizer.json states (jlm.NormNFC, and
// jlm.PreNFC in a container written before the normalizer was a record): the
// text decomposed canonically, its marks put in combining-class order, and
// composed again, from the pinned tables (UAX #15). Each output rune keeps the
// byte span of the source rune it came from; a composite keeps its starter's,
// and a mark composed into it leaves no rune of its own, which is how the
// tokenizers library aligns a normalized string to its original.

const (
	hangulS = 0xAC00
	hangulL = 0x1100
	hangulV = 0x1161
	hangulT = 0x11A7
	hangulN = 588
	hangulC = 11172
)

// nfcRune is one rune of a text being normalized and its source byte span.
type nfcRune struct {
	r    rune
	ccc  uint8
	s, e int32
}

// normText is a normalized text and, for each of its bytes, the source span
// of the rune that byte belongs to.
type normText struct {
	out        []byte
	start, end []int32
	rs         []nfcRune
	// alt is the second rune buffer the stages ping-pong through: a stage
	// that expands or drops runes writes into it rather than allocating.
	alt []nfcRune
}

// nfcStable reports whether s is certainly its own NFC: every rune below
// U+0300, where nothing decomposes or composes, and valid UTF-8.
func nfcStable(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0xCC {
			return false
		}
	}
	return utf8.ValidString(s)
}

func ucCCCOf(r rune) uint8 {
	u := uint32(r)
	if u < 0x300 {
		return 0
	}
	i := ucLast(ucCCC, 9, u)
	if i >= 0 && u <= ucWord(ucCCC, i*9+3) {
		return uint8(ucWord(ucCCC, i*9+6))
	}
	return 0
}

// ucDecompose appends r's full canonical decomposition, or r.
func ucDecompose(r rune, s, e int32, rs []nfcRune) []nfcRune {
	u := uint32(r)
	if u >= hangulS && u < hangulS+hangulC {
		i := u - hangulS
		rs = append(rs, nfcRune{r: rune(hangulL + i/hangulN), s: s, e: e},
			nfcRune{r: rune(hangulV + i%hangulN/28), s: s, e: e})
		if t := i % 28; t != 0 {
			rs = append(rs, nfcRune{r: rune(hangulT + t), s: s, e: e})
		}
		return rs
	}
	const stride = 15
	if u >= 0xC0 {
		if i := ucLast(ucDecomp, stride, u); i >= 0 && ucWord(ucDecomp, i*stride) == u {
			for k := 1; k < 5; k++ {
				d := ucWord(ucDecomp, i*stride+3*k)
				if d == 0 {
					break
				}
				rs = append(rs, nfcRune{r: rune(d), ccc: ucCCCOf(rune(d)), s: s, e: e})
			}
			return rs
		}
	}
	return append(rs, nfcRune{r: r, ccc: ucCCCOf(r), s: s, e: e})
}

// ucCompose is the primary composite of a and b.
func ucCompose(a, b rune) (rune, bool) {
	if a >= hangulL && a < hangulL+19 && b >= hangulV && b < hangulV+21 {
		return rune(hangulS + ((a-hangulL)*21+(b-hangulV))*28), true
	}
	if a >= hangulS && a < hangulS+hangulC && (a-hangulS)%28 == 0 && b > hangulT && b < hangulT+28 {
		return a + (b - hangulT), true
	}
	lo, hi := 0, len(ucComp)/9
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		f, g := rune(ucWord(ucComp, m*9)), rune(ucWord(ucComp, m*9+3))
		switch {
		case f == a && g == b:
			return rune(ucWord(ucComp, m*9+6)), true
		case f < a || (f == a && g < b):
			lo = m + 1
		default:
			hi = m
		}
	}
	return 0, false
}

// nfcStages is the one stage a container states as a leading jlm.PreNFC, so
// that spelling and a stated NFC run the same code.
func nfcStages() []pretok.Norm { return []pretok.Norm{{Kind: pretok.NormNFC}} }

// run writes text, whose first byte is at base in the original, into n with
// the normalizer's rune-wise stages applied in order, each invalid byte as
// U+FFFD. Every stage here keeps each output rune's source span, which is
// what EncodeOffsets reads; a stage that inserts or substitutes text is
// refused before it gets here (normStages.spans).
func (n *normText) run(text string, base int32, ops []pretok.Norm) {
	rs := n.rs[:0]
	for i := 0; i < len(text); {
		r, w := utf8.DecodeRuneInString(text[i:])
		rs = append(rs, nfcRune{r: r, ccc: ucCCCOf(r), s: base + int32(i), e: base + int32(i+w)})
		i += w
	}
	for _, op := range ops {
		switch op.Kind {
		case pretok.NormNFC, pretok.NormNFD:
			out := n.alt[:0]
			for _, c := range rs {
				k := len(out)
				out = ucDecompose(c.r, c.s, c.e, out)
				for ; k < len(out); k++ {
					for j := k; j > 0 && out[j].ccc != 0 && out[j-1].ccc > out[j].ccc; j-- {
						out[j], out[j-1] = out[j-1], out[j]
					}
				}
			}
			rs, n.alt = out, rs[:0]
			if op.Kind == pretok.NormNFC {
				rs = nfcCompose(rs)
			}
		case pretok.NormLowercase:
			// The pinned simple mapping, one codepoint to one, which is what
			// the WordPiece stage's case folding already runs. The tokenizers
			// library lowercases fully, so the two differ on U+0130 (which
			// expands) and on a final sigma (which is contextual); see
			// .notes/divergences.md.
			for i := range rs {
				rs[i].r = ucToLower(rs[i].r)
				rs[i].ccc = ucCCCOf(rs[i].r)
			}
		case pretok.NormStripAccents:
			w := 0
			for _, c := range rs {
				if ucFlags(c.r)&ucFlagAccentMark != 0 {
					continue
				}
				rs[w] = c
				w++
			}
			rs = rs[:w]
		case pretok.NormStrip:
			i, j := 0, len(rs)
			if op.Left {
				for i < j && ucIsSpace(rs[i].r) {
					i++
				}
			}
			if op.Right {
				for j > i && ucIsSpace(rs[j-1].r) {
					j--
				}
			}
			rs = append(rs[:0], rs[i:j]...)
		}
	}
	n.rs = rs[:0]
	n.out, n.start, n.end = n.out[:0], n.start[:0], n.end[:0]
	for _, c := range rs {
		k := len(n.out)
		n.out = utf8.AppendRune(n.out, c.r)
		for ; k < len(n.out); k++ {
			n.start = append(n.start, c.s)
			n.end = append(n.end, c.e)
		}
	}
}

// nfcCompose is NFC's composition pass over canonically ordered runes.
func nfcCompose(rs []nfcRune) []nfcRune {
	starter, w := -1, 0
	var last uint8
	for _, c := range rs {
		if starter >= 0 && (w-1 == starter || last < c.ccc) {
			if comp, ok := ucCompose(rs[starter].r, c.r); ok {
				rs[starter].r = comp
				continue
			}
		}
		if c.ccc == 0 {
			starter = w
		}
		rs[w] = c
		w++
		last = c.ccc
	}
	return rs[:w]
}
