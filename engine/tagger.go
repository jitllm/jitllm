package engine

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/tok"
)

// Tagger reads a token classifier out (jlm.Config.TokenLabels): a label and
// its probability a token, and the labelled spans of a text grouped from
// them. It is not safe for concurrent use; make one per goroutine.
type Tagger struct {
	m  *model.Model
	st *Instance
	// max is the tokens a tagger on a session's lease reads at most
	// (TaggerFor), 0 for one with an instance of its own.
	max int
	own bool
	// pre and post are the specials the model reads around a window's text.
	pre, post []int32
	// rows, out and req are one window's working memory: its last rows,
	// its readout and the readout's request words.
	rows []float32
	out  []float32
	req  []uint32
	// pool holds the rows of the entities whose means are still to be read
	// out, at most an instance's rows; win is a window's tokens.
	pool []float32
	win  []int32
	// ids, offs, tags and groups are a text's tokens, their bytes, their
	// labels and its entities, kept between calls.
	ids    []int32
	offs   []tok.Offset
	tags   []TokenTag
	groups []tagGroup
}

// tagGroup is an entity of a text: its tokens [first, past), where its rows
// start in the tagger's pool, and its mean probability once read out.
type tagGroup struct {
	first, past, at int
	mean            float32
}

// TokenTag is a token's label, by its id among the tagger's labels, and the
// label's probability.
type TokenTag struct {
	Label int32
	Score float32
}

// Span is a labelled run of a text, by its bytes, with the mean of its
// tokens' probabilities.
type Span struct {
	Start, End int
	Label      string
	Score      float32
}

// Aggregation is how Tag makes spans of the tokens' labels.
type Aggregation uint8

const (
	// AggSimple groups consecutive tokens of one entity: a B- label opens a
	// group, an I- or bare label of the group's entity continues it.
	AggSimple Aggregation = iota
	// AggNone makes each token a span of its own.
	AggNone
)

type tagOpts struct {
	form     string
	labels   []string
	minScore float32
	ignore   []string
	// ignoreSet is whether ignore is the caller's; unset, "O" is ignored.
	ignoreSet bool
	stride    int
	window    int
	mask      rune
	agg       Aggregation
	ctx       context.Context
}

// TagOption is an option of Tag and Redact.
type TagOption func(*tagOpts)

// WithRedactForm is what Redact writes in place of a span, {label} its
// label: "[{label}]" where unset.
func WithRedactForm(form string) TagOption { return func(o *tagOpts) { o.form, o.mask = form, 0 } }

// WithRedactMask has Redact write each character of a span as r, keeping
// the text's length in characters.
func WithRedactMask(r rune) TagOption { return func(o *tagOpts) { o.mask = r } }

// WithWindow caps the text tokens one window reads, below the tagger's own
// limit; a longer text is read in windows of n (WithStride).
func WithWindow(n int) TagOption { return func(o *tagOpts) { o.window = n } }

// WithLabels keeps only the spans of these entities (a label's B-/I- prefix
// dropped).
func WithLabels(labels ...string) TagOption { return func(o *tagOpts) { o.labels = labels } }

// WithMinScore drops a span whose score is below f.
func WithMinScore(f float32) TagOption { return func(o *tagOpts) { o.minScore = f } }

// WithIgnoreLabels drops the spans of these entities: "O" where unset.
func WithIgnoreLabels(labels ...string) TagOption {
	return func(o *tagOpts) { o.ignore, o.ignoreSet = labels, true }
}

// WithStride is how many tokens two windows of a text longer than the
// tagger reads at once share: a quarter of a window where unset.
func WithStride(n int) TagOption { return func(o *tagOpts) { o.stride = n } }

// WithAggregation is how the spans are made (AggSimple where unset).
func WithAggregation(a Aggregation) TagOption { return func(o *tagOpts) { o.agg = a } }

// WithTagContext stops Tag between two windows once ctx is done.
func WithTagContext(ctx context.Context) TagOption { return func(o *tagOpts) { o.ctx = ctx } }

func tagOptsOf(opts []TagOption) tagOpts {
	o := tagOpts{form: "[{label}]", agg: AggSimple, stride: -1}
	for _, f := range opts {
		f(&o)
	}
	return o
}

// NewTagger is a tagger of m on an instance of its own, made with opts. A
// model whose container states no token labels is refused.
func NewTagger(m *model.Model, opts ...Option) (*Tagger, error) {
	if len(m.Cfg.Labels) == 0 {
		return nil, fmt.Errorf("model: not a token classifier (its container states no labels)")
	}
	st, err := NewInstance(m, TagMaxTokens(m), opts...)
	if err != nil {
		return nil, err
	}
	t := newTagger(m)
	t.own = true
	t.Use(st)
	return t, nil
}

// TaggerFor is a tagger of m that runs on the instance a session's lease
// hands it (Use) rather than an instance of its own: it composes nothing.
func TaggerFor(m *model.Model) (*Tagger, error) {
	if len(m.Cfg.Labels) == 0 {
		return nil, fmt.Errorf("model: not a token classifier (its container states no labels)")
	}
	t := newTagger(m)
	t.max = TagMaxTokens(m)
	return t, nil
}

func newTagger(m *model.Model) *Tagger {
	t := &Tagger{m: m}
	if v := m.Vocab; v != nil {
		if v.AddBOS && v.BOS >= 0 {
			t.pre = []int32{v.BOS}
		}
		if v.AddEOS && v.EOS >= 0 {
			t.post = []int32{v.EOS}
		}
	}
	return t
}

// TagMaxTokens is the most tokens a tagger of m reads in one window: the
// model's context, at most model.EmbedMaxSeq.
func TagMaxTokens(m *model.Model) int { return min(m.Cfg.NCtx, model.EmbedMaxSeq) }

// Use points the tagger at instance in, a lease of its session's or its own.
func (t *Tagger) Use(in *Instance) {
	t.st = in
	n, w, tw := in.maxSeq, in.c.NEmbd, TagWidth(len(t.m.Cfg.Labels))
	if len(t.rows) < n*w {
		t.rows = make([]float32, n*w)
		t.pool = make([]float32, n*w)
	}
	if len(t.out) < n*tw {
		t.out = make([]float32, n*tw)
	}
	if len(t.req) < TagRequestWords(n) {
		t.req = make([]uint32, TagRequestWords(n))
	}
	if cap(t.win) < n {
		t.win = make([]int32, 0, n)
	}
}

// Close releases the tagger's own instance; one on a lease is the session's.
func (t *Tagger) Close() {
	if t.own && t.st != nil {
		t.st.Close()
	}
}

// Labels are the classifier's labels, by id.
func (t *Tagger) Labels() []string { return t.m.Cfg.Labels }

// MaxTokens is the longest sequence TagIDs takes, its specials among them.
func (t *Tagger) MaxTokens() int {
	if t.max > 0 && (t.st == nil || t.max < t.st.maxSeq) {
		return t.max
	}
	return t.st.maxSeq
}

// TagIDs reads one sequence's label a token into out, len(ids) of them: the
// sequence as the model reads it, its specials among the ids.
func (t *Tagger) TagIDs(ids []int32, out []TokenTag) error {
	n := len(ids)
	switch {
	case t.st == nil:
		return fmt.Errorf("model: the tagger runs on no instance")
	case n == 0:
		return fmt.Errorf("model: TagIDs called with no tokens")
	case n > t.MaxTokens():
		return fmt.Errorf("model: %d tokens, and this tagger reads at most %d", n, t.MaxTokens())
	case len(out) < n:
		return fmt.Errorf("model: %d tokens into %d tags", n, len(out))
	}
	w := t.st.c.NEmbd
	if err := t.st.TagRows(ids, t.rows[:n*w]); err != nil {
		return err
	}
	return t.labelRows(t.rows, n, out)
}

// labelRows reads n rows' labels into out, through the readout with no span.
func (t *Tagger) labelRows(rows []float32, n int, out []TokenTag) error {
	req := t.req[:TagRequestWords(n)]
	clear(req)
	if err := t.st.TagReadout(rows, n, req, t.out); err != nil {
		return err
	}
	tw := TagWidth(len(t.m.Cfg.Labels))
	for r := range n {
		row := t.out[r*tw:]
		out[r] = TokenTag{Label: int32(row[TagColLabel]), Score: row[TagColScore]}
		if out[r].Label < 0 || int(out[r].Label) >= len(t.m.Cfg.Labels) {
			return fmt.Errorf("model: a row reads label %d of %d", out[r].Label, len(t.m.Cfg.Labels))
		}
	}
	return nil
}

// Tag is the labelled spans of text, in order, made as opts say.
func (t *Tagger) Tag(text string, opts ...TagOption) ([]Span, error) {
	o := tagOptsOf(opts)
	return t.appendSpans(nil, text, &o)
}

// Redact is text with each span Tag finds written as the redaction form.
func (t *Tagger) Redact(text string, opts ...TagOption) (string, error) {
	spans, err := t.Tag(text, opts...)
	if err != nil {
		return "", err
	}
	return RedactSpans(text, spans, opts...), nil
}

// RedactSpans is text with spans, Tag's of it, written as opts' redaction
// form, without reading the model again.
func RedactSpans(text string, spans []Span, opts ...TagOption) string {
	o := tagOptsOf(opts)
	return redact(text, spans, o.form, o.mask)
}

// redact writes each span of text as form, {label} its label, or with mask
// set each of its characters as mask. A span's leading and trailing white
// space stays, as a byte-level token's offsets hold the space before its
// word. A span that starts inside the one before it (two tokens holding one
// character's bytes) writes its label too, and covers what it reaches past
// that one.
func redact(text string, spans []Span, form string, mask rune) string {
	var b strings.Builder
	at := 0
	for _, s := range spans {
		if s.End > len(text) || s.End < s.Start || s.Start < 0 {
			continue
		}
		start, end := trimSpace(text, s.Start, s.End)
		if start == end {
			continue
		}
		from := max(start, at)
		b.WriteString(text[at:from])
		if mask != 0 {
			for range text[from:max(from, end)] {
				b.WriteRune(mask)
			}
		} else {
			b.WriteString(strings.ReplaceAll(form, "{label}", s.Label))
		}
		at = max(at, end)
	}
	b.WriteString(text[at:])
	return b.String()
}

// trimSpace is [start, end) of text without its leading and trailing white
// space.
func trimSpace(text string, start, end int) (int, int) {
	for start < end {
		r, n := utf8.DecodeRuneInString(text[start:end])
		if !unicode.IsSpace(r) {
			break
		}
		start += n
	}
	for end > start {
		r, n := utf8.DecodeLastRuneInString(text[start:end])
		if !unicode.IsSpace(r) {
			break
		}
		end -= n
	}
	return start, end
}

// specials is the tokens the model reads before and after a window's text.
func (t *Tagger) specials() (pre, post []int32) { return t.pre, t.post }

// appendSpans appends text's spans to dst.
func (t *Tagger) appendSpans(dst []Span, text string, o *tagOpts) ([]Span, error) {
	if t.m.Vocab == nil {
		return dst, fmt.Errorf("model: no tokenizer: %v", t.m.TokErr)
	}
	var err error
	t.ids, t.offs, err = t.m.Vocab.EncodeOffsets(text, false, t.ids[:0], t.offs[:0])
	if err != nil {
		return dst, err
	}
	return t.spans(dst, t.ids, t.offs, o)
}

// spans runs the text's tokens through the model window by window, each
// token labelled from the window where it lies farthest from an edge (the
// earlier one on a tie), and reads each entity's mean probability out of
// the rows its tokens took there. A text holds a label a token and the rows
// of the entities still open, never a row a token.
func (t *Tagger) spans(dst []Span, ids []int32, offs []tok.Offset, o *tagOpts) ([]Span, error) {
	n := len(ids)
	if n == 0 {
		return dst, nil
	}
	if t.st == nil {
		return dst, fmt.Errorf("model: the tagger runs on no instance")
	}
	if len(offs) != n {
		return dst, fmt.Errorf("model: %d tokens and %d spans", n, len(offs))
	}
	room := t.MaxTokens() - len(t.pre) - len(t.post)
	if o.window > 0 {
		room = min(room, o.window)
	}
	if room <= 0 {
		return dst, fmt.Errorf("model: a window of %d tokens holds no text", t.MaxTokens())
	}
	stride := o.stride
	if stride < 0 {
		stride = room / 4
	}
	if stride >= room {
		return dst, fmt.Errorf("model: a stride of %d tokens in a window of %d", stride, room)
	}
	step := room - stride
	if cap(t.tags) < n {
		t.tags = make([]TokenTag, n)
	}
	tags := t.tags[:n]
	g := groupState{t: t, o: o, tags: tags, open: -1}
	t.groups = t.groups[:0]
	w := t.st.c.NEmbd
	lo := 0
	for a := 0; lo < n; a += step {
		if o.ctx != nil {
			if err := o.ctx.Err(); err != nil {
				return dst, err
			}
		}
		b := min(a+room, n)
		hi := lo
		for hi < b && owner(step, room, n, hi) == a/step {
			hi++
		}
		if lo < a || (hi == lo && b == n) {
			return dst, fmt.Errorf("model: window [%d,%d) owns tokens [%d,%d)", a, b, lo, hi)
		}
		if hi == lo {
			continue
		}
		t.win = append(append(append(t.win[:0], t.pre...), ids[a:b]...), t.post...)
		if err := t.st.TagRows(t.win, t.rows[:len(t.win)*w]); err != nil {
			return dst, err
		}
		at := len(t.pre) + lo - a
		if err := t.labelRows(t.rows[at*w:], hi-lo, tags[lo:hi]); err != nil {
			return dst, err
		}
		for j := lo; j < hi; j++ {
			if err := g.add(j, t.rows[(at+j-lo)*w:(at+j-lo+1)*w]); err != nil {
				return dst, err
			}
		}
		lo = hi
	}
	if err := g.flush(true); err != nil {
		return dst, err
	}
	labels := t.m.Cfg.Labels
	for _, gr := range t.groups {
		if gr.mean < o.minScore {
			continue
		}
		ent := labels[tags[gr.first].Label]
		if o.agg == AggSimple {
			ent = entityOf(ent)
		}
		dst = append(dst, Span{Start: int(offs[gr.first].Start), End: int(offs[gr.past-1].End), Label: ent, Score: gr.mean})
	}
	return dst, nil
}

// groupState groups a text's labelled tokens into entities as they arrive,
// keeping the entities it reports (t.groups) and the rows of those whose
// mean is not read out yet (t.pool, the first pooled at row 0).
type groupState struct {
	t    *Tagger
	o    *tagOpts
	tags []TokenTag
	// open is the reported entity token j-1 closed or continues, -1 where
	// it is none; pending is the first entity whose rows are in the pool,
	// and pooled the pool's rows.
	open, pending, pooled int
}

// add takes token j, its row of the last block row.
func (g *groupState) add(j int, row []float32) error {
	t, labels := g.t, g.t.m.Cfg.Labels
	label := labels[g.tags[j].Label]
	cont := j > 0 && !opens(labels, g.tags[j-1].Label, g.tags[j].Label, g.o.agg)
	switch {
	case cont && g.open < 0:
		return nil
	case !cont:
		g.open = -1
		if !g.reports(label) {
			return nil
		}
		if g.o.agg == AggNone {
			t.groups = append(t.groups, tagGroup{first: j, past: j + 1, mean: g.tags[j].Score})
			return nil
		}
	}
	w, most := len(row), t.st.maxSeq
	if g.pooled == most {
		if err := g.flush(false); err != nil {
			return err
		}
		if g.pooled == most {
			return fmt.Errorf("model: an entity of more than %d tokens, and a readout pools %d rows at once", most, most)
		}
	}
	if !cont {
		t.groups = append(t.groups, tagGroup{first: j, past: j, at: g.pooled})
		g.open = len(t.groups) - 1
	}
	copy(t.pool[g.pooled*w:], row)
	g.pooled++
	t.groups[g.open].past = j + 1
	return nil
}

// reports is whether an entity labelled label is a span the options keep,
// its score aside.
func (g *groupState) reports(label string) bool {
	ent := entityOf(label)
	key := ent
	if g.o.agg == AggNone {
		key = label
	}
	if g.o.ignoreSet && slices.Contains(g.o.ignore, key) || !g.o.ignoreSet && key == "O" {
		return false
	}
	return len(g.o.labels) == 0 || slices.Contains(g.o.labels, ent)
}

// flush reads the means of the pooled entities out, all of them at the end
// of the text and before it those closed, then keeps only the open one's
// rows, moved to the pool's start.
func (g *groupState) flush(last bool) error {
	t := g.t
	if g.pooled == 0 || g.o.agg == AggNone {
		return nil
	}
	m, w := g.pooled, t.st.c.NEmbd
	req := t.req[:TagRequestWords(m)]
	clear(req)
	lo, hi := req[composer.RequestRows+m:], req[composer.RequestRows+2*m:]
	read := len(t.groups)
	if !last && g.open >= 0 {
		read = g.open
	}
	for _, gr := range t.groups[g.pending:read] {
		for r := gr.at; r < gr.at+gr.past-gr.first; r++ {
			lo[r], hi[r] = uint32(gr.at), uint32(gr.at+gr.past-gr.first)
		}
	}
	if err := t.st.TagReadout(t.pool, m, req, t.out); err != nil {
		return err
	}
	tw := TagWidth(len(t.m.Cfg.Labels))
	for i := g.pending; i < read; i++ {
		t.groups[i].mean = t.out[t.groups[i].at*tw+TagColMean]
	}
	g.pending, g.pooled = read, 0
	if read < len(t.groups) {
		gr := &t.groups[read]
		k := gr.past - gr.first
		copy(t.pool, t.pool[gr.at*w:(gr.at+k)*w])
		gr.at, g.pooled = 0, k
	}
	return nil
}

// opens is whether a token labelled cur after one labelled prev starts an
// entity: under AggNone every token does, under AggSimple a B- label or one
// of another entity.
func opens(labels []string, prev, cur int32, agg Aggregation) bool {
	if agg == AggNone {
		return true
	}
	bi, ent := tagOf(labels[cur])
	_, last := tagOf(labels[prev])
	return ent != last || bi == 'B'
}

// owner is the window, of those every step tokens room tokens of n each,
// that token j is read from: the one where it lies farthest from an edge,
// the earlier on a tie.
func owner(step, room, n, j int) int {
	best, far := 0, -1
	for k := max(0, (j-room+step)/step); k*step <= j && k*step < n; k++ {
		a := k * step
		b := min(a+room, n)
		if j >= b {
			continue
		}
		if d := min(j-a, b-1-j); d > far {
			best, far = k, d
		}
		if a+room >= n {
			break
		}
	}
	return best
}

// tagOf is a label's place in its entity, B or I, and the entity: a bare
// label is an I of itself.
func tagOf(label string) (byte, string) {
	if len(label) > 2 && (label[0] == 'B' || label[0] == 'I') && label[1] == '-' {
		return label[0], label[2:]
	}
	return 'I', label
}

// entityOf is a label's entity.
func entityOf(label string) string {
	_, e := tagOf(label)
	return e
}
