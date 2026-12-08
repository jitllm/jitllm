package engine

import (
	"fmt"
	"slices"
	"strings"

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
	// rows, out and req are one window's working memory: its last rows,
	// its readout and the readout's request words.
	rows []float32
	out  []float32
	req  []uint32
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
	stride   int
	window   int
	mask     rune
	agg      Aggregation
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
func WithIgnoreLabels(labels ...string) TagOption { return func(o *tagOpts) { o.ignore = labels } }

// WithStride is how many tokens two windows of a text longer than the
// tagger reads at once share: a quarter of a window where unset.
func WithStride(n int) TagOption { return func(o *tagOpts) { o.stride = n } }

// WithAggregation is how the spans are made (AggSimple where unset).
func WithAggregation(a Aggregation) TagOption { return func(o *tagOpts) { o.agg = a } }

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
	t := &Tagger{m: m, own: true}
	t.Use(st)
	return t, nil
}

// TaggerFor is a tagger of m that runs on the instance a session's lease
// hands it (Use) rather than an instance of its own: it composes nothing.
func TaggerFor(m *model.Model) (*Tagger, error) {
	if len(m.Cfg.Labels) == 0 {
		return nil, fmt.Errorf("model: not a token classifier (its container states no labels)")
	}
	return &Tagger{m: m, max: TagMaxTokens(m)}, nil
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
	}
	if len(t.out) < n*tw {
		t.out = make([]float32, n*tw)
	}
	if len(t.req) < TagRequestWords(n) {
		t.req = make([]uint32, TagRequestWords(n))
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
	req := t.req[:TagRequestWords(n)]
	clear(req)
	if err := t.st.TagReadout(t.rows, n, req, t.out); err != nil {
		return err
	}
	tw := TagWidth(len(t.m.Cfg.Labels))
	for r := range n {
		row := t.out[r*tw:]
		out[r] = TokenTag{Label: int32(row[TagColLabel]), Score: row[TagColScore]}
	}
	return nil
}

// textTokens is text's tokens, its specials not among them, and each one's
// bytes in text.
func (t *Tagger) textTokens(text string) ([]int32, []tok.Offset, error) {
	if t.m.Vocab == nil {
		return nil, nil, fmt.Errorf("model: no tokenizer: %v", t.m.TokErr)
	}
	return t.m.Vocab.EncodeOffsets(text, false, nil, nil)
}

// Tag is the labelled spans of text, in order, made as opts say.
func (t *Tagger) Tag(text string, opts ...TagOption) ([]Span, error) {
	o := tagOpts{form: "[{label}]", ignore: []string{"O"}, agg: AggSimple, stride: -1}
	for _, f := range opts {
		f(&o)
	}
	ids, offs, err := t.textTokens(text)
	if err != nil {
		return nil, err
	}
	return t.spans(ids, offs, &o)
}

// Redact is text with each span Tag finds written as the redaction form.
func (t *Tagger) Redact(text string, opts ...TagOption) (string, error) {
	o := tagOpts{form: "[{label}]"}
	for _, f := range opts {
		f(&o)
	}
	spans, err := t.Tag(text, opts...)
	if err != nil {
		return "", err
	}
	return redact(text, spans, o.form, o.mask), nil
}

// redact writes each span of text as form, {label} its label, or with mask
// set each of its characters as mask. A span that starts inside the one
// before it (two tokens holding one character's bytes) writes its label
// too, and covers what it reaches past that one.
func redact(text string, spans []Span, form string, mask rune) string {
	var b strings.Builder
	at := 0
	for _, s := range spans {
		if s.End > len(text) || s.End < s.Start {
			continue
		}
		from := max(s.Start, at)
		b.WriteString(text[at:from])
		if mask != 0 {
			for range text[from:max(from, s.End)] {
				b.WriteRune(mask)
			}
		} else {
			b.WriteString(strings.ReplaceAll(form, "{label}", s.Label))
		}
		at = max(at, s.End)
	}
	b.WriteString(text[at:])
	return b.String()
}

// specials is the tokens the model reads before and after a window's text.
func (t *Tagger) specials() (pre, post []int32) {
	v := t.m.Vocab
	if v == nil {
		return nil, nil
	}
	if v.AddBOS && v.BOS >= 0 {
		pre = []int32{v.BOS}
	}
	if v.AddEOS && v.EOS >= 0 {
		post = []int32{v.EOS}
	}
	return pre, post
}

// spans runs the text's tokens through the model window by window, each
// token's last row taken from the window where it lies farthest from an
// edge (the earlier one on a tie), reads the rows out a chunk at a time,
// groups the labels into spans and reads each span's mean probability out.
func (t *Tagger) spans(ids []int32, offs []tok.Offset, o *tagOpts) ([]Span, error) {
	n := len(ids)
	if n == 0 {
		return nil, nil
	}
	if len(offs) != n {
		return nil, fmt.Errorf("model: %d tokens and %d spans", n, len(offs))
	}
	pre, post := t.specials()
	room := t.MaxTokens() - len(pre) - len(post)
	if o.window > 0 {
		room = min(room, o.window)
	}
	if room <= 0 {
		return nil, fmt.Errorf("model: a window of %d tokens holds no text", t.MaxTokens())
	}
	stride := o.stride
	if stride < 0 {
		stride = room / 4
	}
	if stride >= room {
		return nil, fmt.Errorf("model: a stride of %d tokens in a window of %d", stride, room)
	}
	w := t.st.c.NEmbd
	merged := make([]float32, n*w)
	win := make([]int32, 0, t.MaxTokens())
	var starts []int
	for a := 0; ; a += room - stride {
		starts = append(starts, a)
		if a+room >= n {
			break
		}
	}
	for k, a := range starts {
		b := min(a+room, n)
		win = append(append(append(win[:0], pre...), ids[a:b]...), post...)
		if err := t.st.TagRows(win, t.rows[:len(win)*w]); err != nil {
			return nil, err
		}
		for j := a; j < b; j++ {
			if owner(starts, room, n, j) == k {
				copy(merged[j*w:(j+1)*w], t.rows[(len(pre)+j-a)*w:(len(pre)+j-a+1)*w])
			}
		}
	}

	labels := t.m.Cfg.Labels
	tw := TagWidth(len(labels))
	tags := make([]TokenTag, n)
	if err := t.readChunks(merged, n, nil, func(base, m int) {
		for r := range m {
			row := t.out[r*tw:]
			tags[base+r] = TokenTag{Label: int32(row[TagColLabel]), Score: row[TagColScore]}
		}
	}); err != nil {
		return nil, err
	}

	for i, tg := range tags {
		if tg.Label < 0 || int(tg.Label) >= len(labels) {
			return nil, fmt.Errorf("model: token %d reads label %d of %d", i, tg.Label, len(labels))
		}
	}
	groups := groupTags(tags, labels, o.agg)
	means := make([]float32, len(groups))
	if o.agg == AggNone {
		for i, g := range groups {
			means[i] = tags[g[0]].Score
		}
	} else if err := t.readChunks(merged, n, groups, func(base, m int) {
		for i, g := range groups {
			if g[0] >= base && g[0] < base+m {
				means[i] = t.out[(g[0]-base)*tw+TagColMean]
			}
		}
	}); err != nil {
		return nil, err
	}

	var out []Span
	for i, g := range groups {
		label := labels[tags[g[0]].Label]
		ent := entityOf(label)
		if o.agg == AggNone {
			ent = label
		}
		switch {
		case slices.Contains(o.ignore, ent):
		case len(o.labels) != 0 && !slices.Contains(o.labels, entityOf(label)):
		case means[i] < o.minScore:
		default:
			out = append(out, Span{Start: int(offs[g[0]].Start), End: int(offs[g[1]-1].End), Label: ent, Score: means[i]})
		}
	}
	return out, nil
}

// owner is the window of those starting at starts, room tokens of n each,
// that token j is read from: the one where it lies farthest from an edge,
// the earlier on a tie.
func owner(starts []int, room, n, j int) int {
	best, far := 0, -1
	for k, a := range starts {
		b := min(a+room, n)
		if j < a || j >= b {
			continue
		}
		if d := min(j-a, b-1-j); d > far {
			best, far = k, d
		}
	}
	return best
}

// readChunks reads the tag readout of n rows of merged a chunk of at most
// the instance's rows at a time, handing each chunk's first row and count to
// got. With groups, each row's request span is its group's, and a chunk
// ends at a group's end.
func (t *Tagger) readChunks(merged []float32, n int, groups [][2]int, got func(base, m int)) error {
	w, most := t.st.c.NEmbd, t.st.maxSeq
	gi := 0
	for base := 0; base < n; {
		m := min(most, n-base)
		if groups != nil {
			end := base
			for gi < len(groups) && groups[gi][1]-base <= most {
				end = groups[gi][1]
				gi++
			}
			if end == base {
				return fmt.Errorf("model: a span of %d tokens, and a readout reads %d rows at once",
					groups[gi][1]-groups[gi][0], most)
			}
			m = end - base
		}
		req := t.req[:TagRequestWords(m)]
		clear(req)
		if groups != nil {
			lo, hi := req[composer.RequestRows+m:], req[composer.RequestRows+2*m:]
			for _, g := range groups {
				for r := max(g[0], base); r < min(g[1], base+m); r++ {
					lo[r-base], hi[r-base] = uint32(g[0]-base), uint32(g[1]-base)
				}
			}
		}
		if err := t.st.TagReadout(merged[base*w:(base+m)*w], m, req, t.out); err != nil {
			return err
		}
		got(base, m)
		base += m
	}
	return nil
}

// groupTags is the tokens' spans [first, past the last): each token one
// under AggNone, and under AggSimple consecutive tokens of one entity, a B-
// label opening a span and an I- or bare label continuing one of its
// entity.
func groupTags(tags []TokenTag, labels []string, agg Aggregation) [][2]int {
	var out [][2]int
	for i := range tags {
		if agg == AggNone || len(out) == 0 {
			out = append(out, [2]int{i, i + 1})
			continue
		}
		bi, ent := tagOf(labels[tags[i].Label])
		_, last := tagOf(labels[tags[i-1].Label])
		if ent == last && bi != 'B' {
			out[len(out)-1][1] = i + 1
			continue
		}
		out = append(out, [2]int{i, i + 1})
	}
	return out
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
