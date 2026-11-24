package tok

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/tok/pretok"
)

// Byte-level BPE, which is what every model newer than llama2 carries
// (tokenizer.ggml.model == "gpt2"): llama3, qwen2, qwen3, phi, gpt-oss.
//
// It is a different algorithm from spm.go, not a variant: SPM merges by score
// and never reads the merges; BPE merges by the rank of a pair in the merges
// array and never reads scores. Mixing them produces fluent, wrong output.
//
// Three stages, in this order, and the order is load-bearing:
//
//  1. Split off special tokens (<|im_start|> and friends) by longest match.
//     They are never subject to the regex or to merging.
//  2. Split the remaining text with the architecture's pre-tokenizer pattern.
//  3. Byte-encode each piece, then merge inside it. Merges never cross a piece
//     boundary, which is the whole reason step 2 exists.

// bpeState is the BPE half of a Vocab.
type bpeState struct {
	// pairs is the merge table keyed by the two halves' token ids, the value
	// being the merge's rank (lower wins) and the id of what it makes. It is HF
	// tokenizers' table and keeps merging free of strings.
	pairs map[uint64]bpeMerge
	// byteID is the token of each byte's byte-level rune: a word's symbols
	// before any merge.
	byteID [256]int32
	pre    string
	// ignoreMerges emits a pre-token that is already a vocabulary entry whole
	// instead of merging it up. It is not an optimisation: the merge sequence
	// can arrive at a different split, so a llama3 vocabulary without it gives
	// different ids for ordinary words.
	ignoreMerges bool
}

func byteDecode(s string, out *strings.Builder) {
	for _, r := range s {
		if b, ok := pretok.RuneToByte(r); ok {
			out.WriteByte(b)
			continue
		}
		// Not from the byte alphabet: a literal, such as an added token that
		// was stored as plain text. Pass it through.
		out.WriteRune(r)
	}
}

// newBPE builds the BPE half. The caller has already filled text/ids/kind.
//
// override is the pipeline the caller asserted with WithTokenizer, or nil. It
// wins over everything else: the model's own tokenizer.json knows something
// tokenizer.ggml.pre cannot say.
func newBPE(vc *jlm.Vocab, v *Vocab, override []pretok.Op) error {
	if len(vc.Merges) == 0 {
		return fmt.Errorf("tok: a byte-level BPE tokenizer with no merges")
	}
	b := &bpeState{pairs: make(map[uint64]bpeMerge, len(vc.Merges))}
	b.pre = vc.PreName
	// The stages come from the container, resolved at conversion. The
	// generated pretok table is consulted only for a container written before
	// stages were stored; a name in neither falls through to the legacy family
	// splitters. A caller-supplied tokenizer.json outranks all of them.
	ops, ok, err := opsFromContainer(vc.Pre)
	if err != nil {
		return err
	}
	if !ok {
		ops, ok = pretok.PreOps(b.pre)
	}
	if !ok {
		ops, ok = legacyOps(b.pre)
	}
	if len(override) > 0 {
		ops, ok = override, true
	}
	if ok {
		pipe, err := buildPipeline(ops)
		if err != nil {
			return fmt.Errorf("tok: pre-tokenizer %q: %w", b.pre, err)
		}
		v.pipe = pipe
	}
	// The pair is explicit in the container (the GGUF's "left right" string is
	// ambiguous when a half contains a space). A merge whose halves or result
	// are not tokens is refused, as HF tokenizers refuses it; an id table cannot
	// represent such a merge anyway.
	for i, m := range vc.Merges {
		l, lok := v.ids[m.Left]
		r, rok := v.ids[m.Right]
		id, ok := v.ids[m.Left+m.Right]
		if !lok || !rok || !ok {
			return fmt.Errorf("tok: merge %d (%q + %q) names a string that is not a token", i, m.Left, m.Right)
		}
		b.pairs[pairKey(l, r)] = bpeMerge{rank: int32(i), id: id}
	}
	for c := 0; c < 256; c++ {
		b.byteID[c] = -1
		if id, ok := v.ids[string(pretok.ByteToRune(byte(c)))]; ok {
			b.byteID[c] = id
		}
	}
	// Stored, not inferred from the name family: it is a property of the
	// vocabulary, and the two do not always agree.
	b.ignoreMerges = vc.IgnoreMerges
	v.indexSpecial()
	v.bpe = b
	return nil
}

// encodeBPE is Vocab.Encode for a byte-level BPE vocabulary.
func (v *Vocab) encodeBPE(text string, addSpecial, control bool) []int32 {
	// Sized for 3 bytes a token: English prose and code run 3.3-3.5 here, so
	// their ids are written once rather than copied through every doubling on
	// the way up; denser text (CJK, symbols, 2-2.7) grows once.
	out := make([]int32, 0, len(text)/3+2)
	sc := v.getScratch()
	defer v.putScratch(sc)
	word := func(w string) { out = v.mergeWord(w, out, sc) }
	if addSpecial && v.AddBOS && v.BOS >= 0 {
		out = append(out, v.BOS)
	}
	for _, run := range v.partitionSpecial(text, control) {
		if run.id >= 0 {
			out = append(out, run.id)
			continue
		}
		v.preSplitEach(run.text, sc, word)
	}
	return out
}

type specialRun struct {
	text string
	// id is the token when this run is a special token, and -1 for ordinary
	// text. Always set it: the zero value is token 0.
	id int32
}

// indexSpecial collects the tokens partitionSpecial matches literally: every
// control and user-defined token, as the tokenizers library matches its added
// tokens in the text before the model's split.
func (v *Vocab) indexSpecial() {
	v.special = v.special[:0]
	for id, k := range v.kind {
		if k == typeControl || k == typeUserDefined {
			v.special = append(v.special, int32(id))
		}
	}
	// Longest first, so a special token that is a prefix of another cannot win.
	for i := 1; i < len(v.special); i++ {
		for j := i; j > 0 && len(v.text[v.special[j]]) > len(v.text[v.special[j-1]]); j-- {
			v.special[j], v.special[j-1] = v.special[j-1], v.special[j]
		}
	}
	for _, id := range v.special {
		if s := v.text[id]; s != "" {
			v.specialAt[s[0]] = append(v.specialAt[s[0]], id)
		}
	}
}

// partitionSpecial cuts the text at every special token, longest match first.
// control says whether control tokens count (the tokenizers library's
// split_special_tokens, inverted); user-defined ones always do.
func (v *Vocab) partitionSpecial(text string, control bool) []specialRun {
	if len(v.special) == 0 {
		return []specialRun{{text: text, id: -1}}
	}
	var out []specialRun
	last := 0
	for i := 0; i < len(text); {
		hit := int32(-1)
		hlen := 0
		for _, id := range v.specialAt[text[i]] {
			if !control && v.kind[id] == typeControl {
				continue
			}
			if s := v.text[id]; strings.HasPrefix(text[i:], s) {
				hit, hlen = id, len(s)
				break // special is sorted longest first
			}
		}
		if hit < 0 {
			i++
			continue
		}
		if i > last {
			out = append(out, specialRun{text: text[last:i], id: -1})
		}
		out = append(out, specialRun{id: hit})
		i += hlen
		last = i
	}
	if last < len(text) {
		out = append(out, specialRun{text: text[last:], id: -1})
	}
	return out
}

// bpeSym is one symbol of a word being merged: its token (dead once merged
// into its left neighbour), in a doubly linked list so a merge is O(1) and the
// neighbours are cheap to re-queue.
type bpeSym struct {
	id         int32
	prev, next int32
}

// deadSym marks a symbol merged into its left neighbour. -1 is taken: it is a
// byte whose rune the vocabulary lacks, which is live and merges with nothing.
const deadSym = -2

// bpeMerge is one entry of the merge table: its rank and what it makes.
type bpeMerge struct{ rank, id int32 }

func pairKey(l, r int32) uint64 { return uint64(uint32(l))<<32 | uint64(uint32(r)) }

// bpeScratch is mergeWord's working memory, reused across the words of one
// Encode, so a symbol list and a queue are not allocated per word.
type bpeScratch struct {
	syms []bpeSym
	q    bpeQ
	buf  []byte
	pre  []runes // one per pre-tokenizer stage; see runes
}

const maxPooledRunes = 1 << 20

// getScratch is scratch kept between Encodes.
func (v *Vocab) getScratch() *bpeScratch {
	if sc, ok := v.scratch.Get().(*bpeScratch); ok {
		return sc
	}
	return new(bpeScratch)
}

// putScratch keeps sc for the next Encode. One that has grown past
// maxPooledRunes is dropped, so a single giant input does not pin its buffers.
func (v *Vocab) putScratch(sc *bpeScratch) {
	for _, st := range sc.pre {
		if cap(st.rs) > maxPooledRunes {
			return
		}
	}
	v.scratch.Put(sc)
}

// stages is n pre-tokenizer stage buffers, kept across calls.
func (sc *bpeScratch) stages(n int) []runes {
	for len(sc.pre) < n {
		sc.pre = append(sc.pre, runes{})
	}
	return sc.pre[:n]
}

// mergeWord runs BPE over one pre-tokenized word, in raw bytes. The word is
// never byte-encoded: the byte-level alphabet is one rune per byte, so the
// initial symbols are byteID and every merge is an id lookup. Only the
// ignoreMerges whole-word lookup builds the encoded text, in scratch.
func (v *Vocab) mergeWord(word string, out []int32, sc *bpeScratch) []int32 {
	if word == "" {
		return out
	}
	if v.bpe.ignoreMerges {
		sc.buf = sc.buf[:0]
		for i := 0; i < len(word); i++ {
			sc.buf = utf8.AppendRune(sc.buf, pretok.ByteToRune(word[i]))
		}
		if id, ok := v.ids[string(sc.buf)]; ok {
			return append(out, id)
		}
	}
	syms := sc.syms[:0]
	for i := 0; i < len(word); i++ {
		syms = append(syms, bpeSym{id: v.bpe.byteID[word[i]], prev: int32(i - 1), next: int32(i + 1)})
	}
	syms[len(syms)-1].next = -1
	sc.syms = syms

	q := &sc.q
	*q = (*q)[:0]
	push := func(l, r int32) {
		if l < 0 || r < 0 {
			return
		}
		lid, rid := syms[l].id, syms[r].id
		if m, ok := v.bpe.pairs[pairKey(lid, rid)]; ok {
			q.push(bpeBigram{left: l, right: r, rank: m.rank, lid: lid, rid: rid, id: m.id})
		}
	}
	for i := int32(1); i < int32(len(syms)); i++ {
		push(i-1, i)
	}
	for len(*q) > 0 {
		bg := q.pop()
		l, r := &syms[bg.left], &syms[bg.right]
		// The queue holds stale entries by design: a merge invalidates its
		// neighbours' pairs but they are cheaper to skip here than to remove.
		// A symbol's text and its id determine each other, so an entry is
		// current iff both halves still carry the ids it was queued with --
		// which a dead symbol never does.
		if l.id != bg.lid || r.id != bg.rid {
			continue
		}
		l.id = bg.id
		r.id = deadSym
		l.next = r.next
		if r.next >= 0 {
			syms[r.next].prev = bg.left
		}
		push(l.prev, bg.left)
		push(bg.left, l.next)
	}
	// A symbol that is still -1 is a byte whose rune the vocabulary lacks;
	// byte-level vocabularies carry all 256, and one that did not emits
	// nothing for it.
	for i := int32(0); i != -1; i = syms[i].next {
		if id := syms[i].id; id >= 0 {
			out = append(out, id)
		}
	}
	return out
}

type bpeBigram struct {
	left, right int32
	rank        int32
	lid, rid    int32 // the halves' tokens when queued
	id          int32 // what the merge makes
}

// bpeQ is a binary min-heap of bigrams, written out rather than driven through
// container/heap, whose interface calls and boxing are measurable cost.
type bpeQ []bpeBigram

// less is byte-level BPE's merge order, the tokenizers library's: lower rank
// wins, and on a tie the leftmost pair does. Ties are common, and breaking them differently changes the
// tokenization of ordinary text.
func (a bpeBigram) less(b bpeBigram) bool {
	return a.rank < b.rank || (a.rank == b.rank && a.left < b.left)
}

func (q *bpeQ) push(x bpeBigram) {
	h := append(*q, x)
	for i := len(h) - 1; i > 0; {
		p := (i - 1) / 2
		if !h[i].less(h[p]) {
			break
		}
		h[i], h[p] = h[p], h[i]
		i = p
	}
	*q = h
}

func (q *bpeQ) pop() bpeBigram {
	h := *q
	top := h[0]
	n := len(h) - 1
	h[0] = h[n]
	h = h[:n]
	for i := 0; ; {
		c := 2*i + 1
		if c >= n {
			break
		}
		if c+1 < n && h[c+1].less(h[c]) {
			c++
		}
		if !h[c].less(h[i]) {
			break
		}
		h[i], h[c] = h[c], h[i]
		i = c
	}
	*q = h
	return top
}

// decodeBPE is Vocab.Decode for a byte-level BPE vocabulary.
func (v *Vocab) decodeBPE(ids []int32) string {
	var b strings.Builder
	for _, id := range ids {
		if id < 0 || int(id) >= len(v.text) {
			continue
		}
		if k := v.kind[id]; k == typeControl || k == typeUnused {
			continue
		}
		byteDecode(v.text[id], &b)
	}
	return b.String()
}

// llama3Family is the pre-tokenizer names an older container that stored no
// stages ran the Llama 3 split for, with add_bos and ignore_merges. It is the
// legacy path, reached only by such a container.
//
// "default" is here only to keep an older container's answer what it was; it
// is wrong for it ("default" has a pipeline of its own, which the converter
// now stores as pretok.DefaultBPE). Reconvert to fix.
func llama3Family(pre string) bool {
	switch pre {
	case "default", "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "midm-2.0", "lfm2", "jina-v5-nano":
		return true
	}
	return false
}

// digitGroupFor is the \p{N} quantifier the model's own tokenizer.json asks
// for. Most of the qwen2-shaped names want one digit at a time (Qwen2's own
// pattern is `\p{N}`); only dbrx and smaug-bpe want three.
func digitGroupFor(pre string) int {
	switch pre {
	case "dbrx", "smaug-bpe":
		return 3 // their tokenizer.json split digits in runs of one to three
	}
	return 1
}

// qwen2Family and dbrxFamily share llama3's SHAPE but not its digit rule; see
// digitGroupFor. They also do not take its ignore_merges or add_bos default.
func qwen2Family(pre string) bool {
	switch pre {
	case "qwen2", "qwen35", "hunyuan", "solar-open", "minicpm5", "deepseek-r1-qwen", "kormo", "f2llmv2", "dbrx", "smaug-bpe", "stablelm2":
		return true
	}
	return false
}

// gpt2Family gets the original GPT-2 pattern: no case-insensitive
// contractions, no digit grouping in threes, no newline runs. It is a
// different split from llama3's, not a simplification of it.
func gpt2Family(pre string) bool {
	switch pre {
	case "gpt-2", "mpt", "olmo", "jais", "trillion", "granite-docling", "phi-2", "gigachat", "mellum", "modern-bert", "a.x-4.0", "jina-es", "jina-de", "jina-v2-es", "jina-v2-de":
		return true
	}
	return false
}

// starcoderFamily is gpt2's pattern with digits split one at a time first.
func starcoderFamily(pre string) bool {
	switch pre {
	case "starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", "mellum2":
		return true
	}
	return false
}

// preSplit applies the architecture's pre-tokenizer pattern and gathers the
// pieces; Encode streams them instead (preSplitEach).
func (v *Vocab) preSplit(text string) []string {
	var sc bpeScratch
	return collect(func(emit func(string)) { v.preSplitEach(text, &sc, emit) })
}

// preSplitEach applies the architecture's pre-tokenizer pattern, handing each
// word to emit the moment the last stage finds it. No stage's output is
// collected, which avoids most of Encode's allocation; order is preserved because
// every stage is an order-preserving split of the piece it is given.
func (v *Vocab) preSplitEach(text string, sc *bpeScratch, emit func(string)) {
	// An unknown pre-tokenizer is an error, not a default: the patterns are not
	// interchangeable. tok.New refuses such a vocabulary before reaching here.
	if v.pipe != nil {
		v.pipe.each(text, sc.stages(len(v.pipe.ops)), emit)
	}
}

// legacyOps is the pipeline an older container that stored no stages, with a
// name the generated table lacks, ran under its family's splitter.
func legacyOps(pre string) ([]pretok.Op, bool) {
	switch {
	case llama3Family(pre):
		return []pretok.Op{{Kind: pretok.OpSplit, Split: llama3Params(3)}}, true
	case qwen2Family(pre):
		return []pretok.Op{{Kind: pretok.OpSplit, Split: llama3Params(digitGroupFor(pre))}}, true
	case gpt2Family(pre):
		return []pretok.Op{{Kind: pretok.OpByteLevel, UseRegex: true}}, true
	case starcoderFamily(pre):
		return []pretok.Op{{Kind: pretok.OpDigits, Individual: true}, {Kind: pretok.OpByteLevel, UseRegex: true}}, true
	}
	return nil, false
}

// llama3Params is the Split the Llama 3 family stated, digits in groups of
// digitGroup.
func llama3Params(digitGroup int) pretok.SplitParams {
	return pretok.SplitParams{Contractions: true, CaseFold: true, DigitGroup: digitGroup}
}

// runes is one pre-tokenizer stage's decoded view of its input: the code
// points, and the byte offset each starts at, so a piece is handed on as a
// slice of the input. Each stage owns one and reuses it.
//
// Invalid UTF-8 is rebuilt from the runes instead, turning each bad byte into
// U+FFFD (utf8.DecodeRune's one-byte RuneError); a slice would keep the raw
// byte.
type runes struct {
	rs    []rune
	off   []int32
	valid bool
	// m is a split pattern's backtrack scratch (pattern.go).
	m matcher
}

func (r *runes) load(s string) {
	// Sized once from the input, since a byte is at most one rune.
	if cap(r.rs) < len(s) {
		r.rs, r.off = make([]rune, 0, len(s)), make([]int32, 0, len(s)+1)
	}
	r.rs, r.off = r.rs[:0], r.off[:0]
	for i, c := range s {
		r.rs = append(r.rs, c)
		r.off = append(r.off, int32(i))
	}
	r.off = append(r.off, int32(len(s)))
	r.valid = utf8.ValidString(s)
}

// piece is runes [a, b) of s, which load was given.
func (r *runes) piece(s string, a, b int) string {
	if r.valid {
		return s[r.off[a]:r.off[b]]
	}
	return string(r.rs[a:b])
}

// collect runs a streaming splitter and gathers what it emits: the slice
// signature the tests compare against.
func collect(each func(emit func(string))) []string {
	var out []string
	each(func(p string) { out = append(out, p) })
	return out
}

// opsFromContainer turns the container's stored pre-tokenizer stages into the
// pipeline's own op list. ok is false when the container carries none, which is
// how a caller tells "no stages" from "stages nobody recorded". A stage of a
// kind this build does not read is an error, never a fall back to the name.
func opsFromContainer(ps []jlm.PreOp) ([]pretok.Op, bool, error) {
	if len(ps) == 0 {
		return nil, false, nil
	}
	ops := make([]pretok.Op, 0, len(ps))
	for i, p := range ps {
		o := pretok.Op{
			UseRegex: p.UseRegex, AddPrefixSpace: p.AddPrefixSpace,
			Individual: p.Individual, Behavior: p.Behavior,
			Pattern: p.Pattern, Invert: p.Invert,
			Split: pretok.SplitParams{
				Contractions: p.Contractions, CaseFold: p.CaseFold,
				CaseRuns: p.CaseRuns, SuffixContract: p.SuffixContract,
				PunctSlash: p.PunctSlash, HanRuns: p.HanRuns, PunctNoNewline: p.PunctNoNewline,
				LetterMarks: p.LetterMarks, DigitGroup: int(p.DigitGroup),
			},
		}
		switch p.Kind {
		case jlm.PreSplit:
			o.Kind = pretok.OpSplit
		case jlm.PreByteLevel:
			o.Kind = pretok.OpByteLevel
		case jlm.PreDigits:
			o.Kind = pretok.OpDigits
		case jlm.PrePunctuation:
			o.Kind = pretok.OpPunctuation
		case jlm.PreDigitTriples:
			o.Kind = pretok.OpDigitTriples
		case jlm.PrePunctDefault:
			o.Kind = pretok.OpPunctDefault
		case jlm.PrePattern:
			o.Kind = pretok.OpPattern
		default:
			if p.Kind >= jlm.PreRetiredLo && p.Kind <= jlm.PreRetiredHi {
				return nil, false, fmt.Errorf("tok: pre-tokenizer stage %d is kind %d, a split named for its pipeline, "+
					"which this build reads only as its pattern (containers since v32 store it so).\n"+
					"  Convert the model again from its source:  jitllm convert", i, p.Kind)
			}
			return nil, false, fmt.Errorf("tok: pre-tokenizer stage %d is kind %d, which this build does not read", i, p.Kind)
		}
		ops = append(ops, o)
	}
	return ops, true, nil
}
