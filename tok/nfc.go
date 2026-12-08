package tok

import "unicode/utf8"

// NFC, the normalizer a byte-level tokenizer.json may state (jlm.PreNFC): the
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

// normalize writes text, whose first byte is at base in the original, into
// n: composed to NFC when nfc is set, and with each invalid byte as U+FFFD
// either way.
func (n *normText) normalize(text string, base int32, nfc bool) {
	rs := n.rs[:0]
	for i := 0; i < len(text); {
		r, w := utf8.DecodeRuneInString(text[i:])
		s, e := base+int32(i), base+int32(i+w)
		k := len(rs)
		if nfc {
			rs = ucDecompose(r, s, e, rs)
		} else {
			rs = append(rs, nfcRune{r: r, s: s, e: e})
		}
		for ; k < len(rs); k++ {
			for j := k; j > 0 && rs[j].ccc != 0 && rs[j-1].ccc > rs[j].ccc; j-- {
				rs[j], rs[j-1] = rs[j-1], rs[j]
			}
		}
		i += w
	}
	if nfc {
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
		rs = rs[:w]
	}
	n.rs = rs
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

// nfcText is text composed to NFC, text itself where that changes nothing.
func (v *Vocab) nfcText(text string, sc *bpeScratch) string {
	if nfcStable(text) {
		return text
	}
	sc.norm.normalize(text, 0, true)
	if string(sc.norm.out) == text {
		return text
	}
	return string(sc.norm.out)
}
