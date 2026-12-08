package server

import (
	"context"
	"fmt"
	"time"

	"github.com/jitllm/jitllm/engine"
)

// Token classification: a token classifier's labelled spans of a text, and
// the text with them redacted. /v1/tag and /v1/redact call Engine.Tag and
// nothing else, so a span served here is the span `jitllm tag` prints for
// the same model and text.

// DefaultTagMaxBytes is Config.TagMaxBytes where unset.
const DefaultTagMaxBytes = 16 << 20

// TagOptions is Tag's input.
type TagOptions struct {
	// Model is a loaded model's id, or the file name it was loaded from.
	Model string
	// Inputs are the texts, tagged in order.
	Inputs []string
	// Labels keeps only these entities; empty keeps every one.
	Labels []string
	// Ignore drops these entities; nil drops "O".
	Ignore []string
	// MinScore drops a span whose score is below it.
	MinScore float32
	// None makes each token a span of its own, where unset consecutive
	// tokens of one entity are one span.
	None bool
	// Redact writes each input with its spans replaced: by Form ({label} the
	// span's entity, "[{label}]" where empty), or with Mask set each of a
	// span's characters by Mask.
	Redact bool
	Form   string
	Mask   rune
}

// TagResult is each input's spans, and with Redact each input redacted.
type TagResult struct {
	ModelID   string
	Spans     [][]engine.Span
	Redacted  []string
	QueuedFor time.Duration
	Took      time.Duration
}

func (o *TagOptions) opts() []engine.TagOption {
	var out []engine.TagOption
	if len(o.Labels) != 0 {
		out = append(out, engine.WithLabels(o.Labels...))
	}
	if o.Ignore != nil {
		out = append(out, engine.WithIgnoreLabels(o.Ignore...))
	}
	if o.MinScore != 0 {
		out = append(out, engine.WithMinScore(o.MinScore))
	}
	if o.None {
		out = append(out, engine.WithAggregation(engine.AggNone))
	}
	if o.Form != "" {
		out = append(out, engine.WithRedactForm(o.Form))
	}
	if o.Mask != 0 {
		out = append(out, engine.WithRedactMask(o.Mask))
	}
	return out
}

// Tag reads o's inputs through a token classifier, on a Tagger leasing the
// model's instance where its sessions are.
func (e *Engine) Tag(ctx context.Context, o TagOptions) (*TagResult, error) {
	if len(o.Inputs) == 0 {
		return nil, fmt.Errorf("%w: tag needs at least one input", ErrInvalid)
	}
	size := 0
	for _, s := range o.Inputs {
		size += len(s)
	}
	if lim := e.cfg.TagMaxBytes; lim > 0 && size > lim {
		return nil, fmt.Errorf("%w: %d bytes of text, and a tag request holds at most %d", ErrInvalid, size, lim)
	}
	lm, err := e.resolveModel(o.Model)
	if err != nil {
		return nil, err
	}
	if len(lm.m.Cfg.Labels) == 0 {
		return nil, fmt.Errorf("%w: model %q is not a token classifier: its container states no labels",
			ErrInvalid, lm.id)
	}
	if lm.m.Vocab == nil {
		return nil, fmt.Errorf("%w: model %q has no tokenizer (%v)", ErrInvalid, lm.id, lm.m.TokErr)
	}
	t0 := time.Now()
	gs := e.gatesFor(lm.gateIDs())
	gs.acquire(e.nextID("tag"))
	defer gs.release()
	x, err := lm.takeTagger(e.instanceMaxSeq(lm))
	if err != nil {
		return nil, err
	}
	defer lm.giveTagger(x)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	t1 := time.Now()
	res := &TagResult{ModelID: lm.id, Spans: make([][]engine.Span, len(o.Inputs))}
	if o.Redact {
		res.Redacted = make([]string, len(o.Inputs))
	}
	opts := append(o.opts(), engine.WithTagContext(ctx))
	var asked error
	err = x.ms.Run(ctx, engine.PhasePrefill, func(in *engine.Instance) error {
		x.t.Use(in)
		for i, text := range o.Inputs {
			if res.Spans[i], asked = x.t.Tag(text, opts...); asked != nil {
				return asked
			}
			if o.Redact {
				res.Redacted[i] = engine.RedactSpans(text, res.Spans[i], opts...)
			}
		}
		return nil
	})
	if asked != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("%w: %v", ErrInvalid, asked)
	}
	if err != nil {
		return nil, err
	}
	res.QueuedFor, res.Took = t1.Sub(t0), time.Since(t1)
	return res, nil
}

// tagger is a Tagger and the session it reads through: a lease of the
// model's instance, so a tagger composes nothing.
type tagger struct {
	ms *engine.Session
	t  *engine.Tagger
}

func (x *tagger) close() { x.ms.Close() }

// taggers is a model's idle taggers, as deciders are its deciders.
type taggers struct {
	free   []*tagger
	busy   int
	closed bool
	idle   chan struct{}
}

func (lm *LoadedModel) takeTagger(maxSeq int) (*tagger, error) {
	lm.tagMu.Lock()
	if lm.tag.closed {
		lm.tagMu.Unlock()
		return nil, fmt.Errorf("%w: model %q was unloaded", ErrNotFound, lm.id)
	}
	lm.tag.busy++
	if n := len(lm.tag.free); n > 0 {
		x := lm.tag.free[n-1]
		lm.tag.free = lm.tag.free[:n-1]
		lm.tagMu.Unlock()
		return x, nil
	}
	lm.tagMu.Unlock()
	t, err := engine.TaggerFor(lm.m)
	if err != nil {
		lm.giveTagger(nil)
		return nil, fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	lm.attachMu.RLock()
	ms, err := lm.pool.NewSession(min(maxSeq, t.MaxTokens()))
	lm.attachMu.RUnlock()
	if err != nil {
		lm.giveTagger(nil)
		return nil, fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	return &tagger{ms: ms, t: t}, nil
}

func (lm *LoadedModel) giveTagger(x *tagger) {
	lm.tagMu.Lock()
	defer lm.tagMu.Unlock()
	lm.tag.busy--
	if lm.tag.closed {
		if x != nil {
			x.close()
		}
		if lm.tag.busy == 0 {
			close(lm.tag.idle)
		}
		return
	}
	if x != nil {
		lm.tag.free = append(lm.tag.free, x)
	}
}

// closeTaggers closes the idle taggers and waits for the busy ones to come
// back, so none outlives the model.
func (lm *LoadedModel) closeTaggers() {
	lm.tagMu.Lock()
	if lm.tag.closed {
		lm.tagMu.Unlock()
		return
	}
	lm.tag.closed = true
	free := lm.tag.free
	lm.tag.free = nil
	lm.tag.idle = make(chan struct{})
	busy, idle := lm.tag.busy, lm.tag.idle
	lm.tagMu.Unlock()
	for _, x := range free {
		x.close()
	}
	if busy > 0 {
		<-idle
	}
}
