package tok

import (
	"fmt"
	"unicode/utf8"
	"unsafe"
)

// Offset is a token's byte range [Start, End) in the text it was encoded
// from. A special the template adds has an empty range at its position.
type Offset struct{ Start, End int32 }

// EncodeOffsets is Encode with each token's range of the original text,
// through every normalizer and split: WordPiece's case folding, accent
// stripping, cleaning and CJK splitting, and NFC and byte-level pieces for
// BPE. A token that holds part of a rune has the whole rune's range. Specials
// in the text are not parsed, as in Encode.
//
// addSpecial adds what the tokenizer's post-processor adds around one
// sequence: the BOS, and the EOS where it adds one, which Encode leaves off a
// BPE prompt. ids and offs are reused.
func (v *Vocab) EncodeOffsets(text string, addSpecial bool, ids []int32, offs []Offset) ([]int32, []Offset, error) {
	ids, offs = ids[:0], offs[:0]
	if v.bpe == nil && v.wpm == nil {
		return ids, offs, fmt.Errorf("tok: offsets are implemented for byte-level BPE and WordPiece vocabularies")
	}
	if v.norm != nil && !v.norm.spans {
		// A stage that inserts or substitutes text puts bytes in the run that
		// came from no rune of the original, so there is no range to report.
		return ids, offs, fmt.Errorf("tok: this vocabulary's normalizer rewrites the text "+
			"(%v), so its tokens have no range in the text they were encoded from", v.norm.kinds())
	}
	if addSpecial && v.AddBOS && v.BOS >= 0 {
		ids, offs = append(ids, v.BOS), append(offs, Offset{})
	}
	var err error
	if v.wpm != nil {
		ids, offs = v.wordPiecesAt(text, ids, offs)
	} else if ids, offs, err = v.bpeAt(text, ids, offs); err != nil {
		return ids, offs, err
	}
	if addSpecial && v.AddEOS && v.EOS >= 0 {
		end := int32(len(text))
		ids, offs = append(ids, v.EOS), append(offs, Offset{end, end})
	}
	return ids, offs, nil
}

// bpeAt is the byte-level BPE half of EncodeOffsets.
func (v *Vocab) bpeAt(text string, ids []int32, offs []Offset) ([]int32, []Offset, error) {
	sc := v.getScratch()
	defer v.putScratch(sc)
	pos := int32(0)
	for _, run := range v.partitionSpecial(text, false) {
		if run.id >= 0 {
			end := pos + int32(len(v.text[run.id]))
			ids, offs = append(ids, run.id), append(offs, Offset{pos, end})
			pos = end
			continue
		}
		n, norm := run.text, (*normText)(nil)
		if ns := v.normSpanStages(); !nfcStable(n) && (len(ns) > 0 || !utf8.ValidString(n)) {
			sc.norm.run(n, pos, ns)
			n, norm = string(sc.norm.out), &sc.norm
		}
		base := pos
		var bad bool
		v.preSplitEach(n, sc, func(p string) {
			at, ok := within(n, p)
			if !ok {
				bad = true
				return
			}
			ids, offs = v.mergeWordAt(n, at, len(p), ids, offs, sc, norm, base)
		})
		if bad {
			return ids, offs, fmt.Errorf("tok: a pre-tokenizer stage rewrote the text, so its pieces have no offsets")
		}
		pos += int32(len(run.text))
	}
	return ids, offs, nil
}

// within is where p lies in s, when p is a slice of s.
func within(s, p string) (int, bool) {
	if p == "" {
		return 0, true
	}
	d := int(uintptr(unsafe.Pointer(unsafe.StringData(p))) - uintptr(unsafe.Pointer(unsafe.StringData(s))))
	return d, d >= 0 && d+len(p) <= len(s)
}

// mergeWordAt merges the word at n[at:at+size] and appends each token with
// its range: n's own bytes from base, or norm's spans when n was normalized.
func (v *Vocab) mergeWordAt(n string, at, size int, ids []int32, offs []Offset, sc *bpeScratch, norm *normText, base int32) ([]int32, []Offset) {
	if size == 0 {
		return ids, offs
	}
	span := func(a, b int) Offset {
		for a > 0 && n[a]&0xC0 == 0x80 {
			a--
		}
		for b < len(n) && n[b]&0xC0 == 0x80 {
			b++
		}
		if norm != nil {
			return Offset{norm.start[a], norm.end[b-1]}
		}
		return Offset{base + int32(a), base + int32(b)}
	}
	if id, whole := v.mergeSyms(n[at:at+size], sc); whole {
		return append(ids, id), append(offs, span(at, at+size))
	}
	for i := int32(0); i != -1; i = sc.syms[i].next {
		id := sc.syms[i].id
		if id < 0 {
			continue
		}
		end := size
		if nx := sc.syms[i].next; nx >= 0 {
			end = int(nx)
		}
		ids, offs = append(ids, id), append(offs, span(at+int(i), at+end))
	}
	return ids, offs
}

// wordPiecesAt is the WordPiece half of EncodeOffsets: words as words cuts
// them, each normalized byte carrying its source rune's range.
func (v *Vocab) wordPiecesAt(text string, ids []int32, offs []Offset) ([]int32, []Offset) {
	var word []byte
	var start, end, ends []int32
	flush := func() {
		if len(word) == 0 {
			return
		}
		from := len(ids)
		ids = v.wordSplit(string(word), ids, &ends)
		a := int32(0)
		for k := range ids[from:] {
			b := ends[k]
			if b > a {
				offs = append(offs, Offset{start[a], end[b-1]})
			} else {
				offs = append(offs, Offset{start[a], start[a]})
			}
			a = b
		}
		word, start, end = word[:0], start[:0], end[:0]
	}
	for i := 0; i < len(text); {
		r, w := utf8.DecodeRuneInString(text[i:])
		s, e := int32(i), int32(i+w)
		i += w
		r, act := v.wpm.norm(r)
		switch act {
		case wpmDrop:
			continue
		case wpmSpace:
			flush()
			continue
		case wpmAlone:
			flush()
		}
		k := len(word)
		word = utf8.AppendRune(word, r)
		for ; k < len(word); k++ {
			start, end = append(start, s), append(end, e)
		}
		if act == wpmAlone {
			flush()
		}
	}
	flush()
	return ids, offs
}
