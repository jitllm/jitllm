package server

import (
	"context"
	"fmt"
	"time"

	"github.com/jitllm/jitllm/engine"
)

// Embeddings: one vector per input from an embedding model's pooled readout.
//
// It is the engine's Embedder and nothing else: the Connect InferenceService
// and /v1/embeddings both call Engine.Embed, which tokenizes as `jitllm embed`
// does and hands the sequences to engine.Embedder.EmbedSteps, so a vector
// served here is the vector the CLI prints for the same model and text.
//
// A request queues on the model's gates like any session, and all of its
// inputs run in that one turn through one embedder: as rows of steps across
// the embedder's sessions where the model embeds as rows, one after another
// where it does not.

// EmbedOptions is Embed's input: the Connect RPC and the OpenAI shim both build
// one.
type EmbedOptions struct {
	// Model is a loaded model's id, or the file name it was loaded from.
	Model string
	// Inputs are PromptText or PromptIDs, embedded in order.
	Inputs []Prompt
	// Dimensions is the vector width asked for. Zero means the model's own.
	Dimensions int
	// Normalize is the request's embd_normalize: nil is unit length (2), below
	// 0 the pooled row as it is, 0 scaled into int16's range by its largest
	// magnitude, any other k its k-norm (engine.Embedder.EmbedNorm).
	Normalize *int
}

// EmbedResult is one vector per input, in input order.
type EmbedResult struct {
	ModelID    string
	Vectors    [][]float32
	Tokens     []int
	Pooling    string
	QueuedFor  time.Duration
	QueueDepth int32
	Took       time.Duration
}

// TotalTokens is what usage reports: every input's tokens, specials included.
func (r *EmbedResult) TotalTokens() int {
	n := 0
	for _, t := range r.Tokens {
		n += t
	}
	return n
}

// Embed runs every input through the model's embedder.
func (e *Engine) Embed(ctx context.Context, o EmbedOptions) (*EmbedResult, error) {
	if len(o.Inputs) == 0 {
		return nil, fmt.Errorf("%w: embed needs at least one input", ErrInvalid)
	}
	lm, err := e.resolveModel(o.Model)
	if err != nil {
		return nil, err
	}
	m := lm.m
	if !m.IsEmbedding() {
		return nil, fmt.Errorf("%w: model %q is not an embedding model: its container states no "+
			"pooling, so its last residual has no readout the weights were trained for; generate from it instead",
			ErrInvalid, lm.id)
	}
	dim := m.Cfg.NEmbd
	if o.Dimensions != 0 && o.Dimensions != dim {
		return nil, fmt.Errorf("%w: model %q embeds in %d dimensions and its container records no "+
			"Matryoshka training, so a %d-dimension prefix would not be an embedding in the same space; "+
			"omit dimensions or pass %d", ErrInvalid, lm.id, dim, o.Dimensions, dim)
	}

	seqs := make([][]int32, len(o.Inputs))
	for i, p := range o.Inputs {
		switch p.Kind {
		case PromptText:
			if m.Vocab == nil {
				return nil, fmt.Errorf("%w: model %q has no tokenizer (%v); send token ids", ErrInvalid, lm.id, m.TokErr)
			}
			seqs[i] = m.EmbedIDs(p.Text)
		case PromptIDs:
			for _, id := range p.IDs {
				if id < 0 || int(id) >= m.Cfg.NVocab {
					return nil, fmt.Errorf("%w: input %d carries token id %d, outside the vocabulary of %d",
						ErrInvalid, i, id, m.Cfg.NVocab)
				}
			}
			seqs[i] = p.IDs
		default:
			return nil, fmt.Errorf("%w: input %d is neither text nor token ids", ErrInvalid, i)
		}
		if len(seqs[i]) == 0 {
			return nil, fmt.Errorf("%w: input %d is empty", ErrInvalid, i)
		}
	}

	gs := e.gatesFor(lm.gateIDs())
	var waited time.Duration
	depth := gs.acquire(e.nextID("emb"))
	defer gs.release()

	emb, err := lm.takeEmbedder()
	if err != nil {
		return nil, err
	}
	defer lm.giveEmbedder(emb)
	if limit := emb.e.MaxTokens(); limit > 0 {
		for i, ids := range seqs {
			if len(ids) > limit {
				return nil, fmt.Errorf("%w: input %d is %d tokens and model %q embeds at most %d; "+
					"a truncated input would be an embedding of a different text, so shorten it",
					ErrInvalid, i, len(ids), lm.id, limit)
			}
		}
	}

	res := &EmbedResult{
		ModelID:    lm.id,
		Vectors:    make([][]float32, len(seqs)),
		Tokens:     make([]int, len(seqs)),
		Pooling:    m.Pooling().String(),
		QueuedFor:  waited,
		QueueDepth: depth,
	}
	t0 := time.Now()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	norm := engine.NormUnit
	if o.Normalize != nil {
		norm = *o.Normalize
	}
	if err := emb.embedAll(ctx, lm, seqs, norm, res.Vectors); err != nil {
		return nil, err
	}
	for i, ids := range seqs {
		res.Tokens[i] = len(ids)
	}
	res.Took = time.Since(t0)
	lm.tokensPrefilled.Add(int64(res.TotalTokens()))
	return res, nil
}

// embedder is an Embedder and the sessions it embeds through: histories on
// the model's instance, which each input leases, so an embedder composes
// nothing. ms is its first; rows are the others a request's inputs take as
// rows of one step (Embedder.EmbedSteps), opened as a request first needs
// them.
type embedder struct {
	ms   *engine.Session
	rows []*engine.Session
	sess []*engine.Session
	e    *engine.Embedder
}

// maxEmbedRows is the most of a request's inputs one step carries, each on
// a session of its own.
const maxEmbedRows = 64

func (x *embedder) close() {
	x.ms.Close()
	for _, s := range x.rows {
		s.Close()
	}
}

// embedAll embeds seqs into out, normalised as the embd_normalize norm asks:
// up to maxEmbedRows inputs a step, each on its own session's lease.
func (x *embedder) embedAll(ctx context.Context, lm *LoadedModel, seqs [][]int32, norm int, out [][]float32) error {
	n := min(len(seqs), maxEmbedRows)
	for len(x.rows) < n-1 {
		lm.attachMu.RLock()
		s, err := lm.pool.NewSession(x.e.MaxTokens())
		lm.attachMu.RUnlock()
		if err != nil {
			return fmt.Errorf("%w: %v", ErrInvalid, err)
		}
		x.rows = append(x.rows, s)
	}
	x.sess = append(append(x.sess[:0], x.ms), x.rows[:n-1]...)
	defer clear(x.sess)
	for _, s := range x.sess {
		if err := s.Acquire(ctx, engine.PhasePrefill); err != nil {
			return err
		}
	}
	return x.e.EmbedSteps(x.sess, seqs, norm, out)
}

// embedders is a model's idle embedders. An embedder is one sequence at a
// time, so it is kept and reused. Nothing bounds how many run at once: each
// concurrent request takes one (opening it when the list is empty), so the
// list grows to the highest concurrency the model has seen and keeps that
// many idle.
type embedders struct {
	free   []*embedder
	busy   int
	closed bool
	idle   chan struct{} // closed when busy reaches zero after close
}

func (lm *LoadedModel) takeEmbedder() (*embedder, error) {
	lm.embMu.Lock()
	if lm.emb.closed {
		lm.embMu.Unlock()
		return nil, fmt.Errorf("%w: model %q was unloaded", ErrNotFound, lm.id)
	}
	lm.emb.busy++
	if n := len(lm.emb.free); n > 0 {
		x := lm.emb.free[n-1]
		lm.emb.free = lm.emb.free[:n-1]
		lm.embMu.Unlock()
		return x, nil
	}
	lm.embMu.Unlock()
	e, err := engine.EmbedderFor(lm.m)
	if err != nil {
		lm.giveEmbedder(nil)
		return nil, err
	}
	lm.attachMu.RLock()
	ms, err := lm.pool.NewSession(e.MaxTokens())
	lm.attachMu.RUnlock()
	if err != nil {
		lm.giveEmbedder(nil)
		return nil, fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	return &embedder{ms: ms, e: e}, nil
}

// giveEmbedder returns an embedder to the free list, or closes it when the
// model is being unloaded -- before the model, which is the order the engine
// requires of everything holding a Instance.
func (lm *LoadedModel) giveEmbedder(x *embedder) {
	lm.embMu.Lock()
	defer lm.embMu.Unlock()
	lm.emb.busy--
	if lm.emb.closed {
		if x != nil {
			x.close()
		}
		if lm.emb.busy == 0 {
			close(lm.emb.idle)
		}
		return
	}
	if x != nil {
		lm.emb.free = append(lm.emb.free, x)
	}
}

// closeEmbedders closes the idle embedders and waits for the busy ones to come
// back, so none outlives the model. An embed in flight runs to its end.
func (lm *LoadedModel) closeEmbedders() {
	lm.embMu.Lock()
	if lm.emb.closed {
		lm.embMu.Unlock()
		return
	}
	lm.emb.closed = true
	free := lm.emb.free
	lm.emb.free = nil
	lm.emb.idle = make(chan struct{})
	busy := lm.emb.busy
	idle := lm.emb.idle
	lm.embMu.Unlock()
	for _, x := range free {
		x.close()
	}
	if busy > 0 {
		<-idle
	}
}
