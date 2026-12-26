package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/model"
)

// Embedder is the working memory for embedding one sequence at a time. It is
// not safe for concurrent use; make one per goroutine.
type Embedder struct {
	m      *model.Model
	st     *Instance
	pooled []float32
	// max is the tokens an embedder on a session's lease embeds at most
	// (EmbedderFor), 0 for one with an instance of its own.
	max int
	// skipDense reads the vector out before any projection head, as a GGUF
	// converted without the dense modules leaves it. Tests only.
	skipDense bool
}

// NewEmbedder builds the working memory Embed needs, an instance of m with
// opts. A model whose container carries no pooling is refused: its last
// residual has no readout the weights were trained for.
func NewEmbedder(m *model.Model, opts ...Option) (*Embedder, error) {
	if !m.IsEmbedding() {
		return nil, fmt.Errorf("model: not an embedding model (its container sets no pooling)")
	}
	c := m.Cfg
	st, err := NewInstance(m, min(c.NCtx, model.EmbedMaxSeq), opts...)
	if err != nil {
		return nil, err
	}
	return &Embedder{m: m, st: st, pooled: make([]float32, st.poolWidth())}, nil
}

// EmbedderFor is an embedder of m that runs on the instance a session's
// lease hands it (Use) rather than an instance of its own: it composes
// nothing. It embeds at most model.EmbedMaxSeq tokens, or the model's
// context where that is less.
func EmbedderFor(m *model.Model) (*Embedder, error) {
	if !m.IsEmbedding() {
		return nil, fmt.Errorf("model: not an embedding model (its container sets no pooling)")
	}
	return &Embedder{m: m, max: EmbedMaxTokens(m)}, nil
}

// EmbedMaxTokens is the most tokens an embedder of m on a session's lease
// embeds (EmbedderFor's MaxTokens).
func EmbedMaxTokens(m *model.Model) int { return min(m.Cfg.NCtx, model.EmbedMaxSeq) }

// Use points the embedder at instance in, a lease of its session's
// (Session.Run).
func (e *Embedder) Use(in *Instance) {
	e.st = in
	if w := in.poolWidth(); len(e.pooled) != w {
		e.pooled = make([]float32, w)
	}
}

// Close releases the embedder's session.
func (e *Embedder) Close() { e.st.Close() }

// MaxTokens is the longest sequence Embed takes: the session's context.
func (e *Embedder) MaxTokens() int {
	if e.max > 0 {
		return e.max
	}
	return e.st.maxSeq
}

// EmbedText tokenizes text the way the model's own tokenizer does -- the
// special tokens it adds, and for a last-token pooled model the EOS it pools
// -- and embeds it.
func (e *Embedder) EmbedText(text string) ([]float32, error) {
	if e.m.Vocab == nil {
		return nil, fmt.Errorf("model: no tokenizer: %v", e.m.TokErr)
	}
	return e.Embed(e.m.EmbedIDs(text))
}

// Embed runs one token sequence and returns its pooled, L2-normalised
// embedding. The slice is the embedder's own and is overwritten by the next
// call; copy it to keep it.
func (e *Embedder) Embed(ids []int32) ([]float32, error) { return e.EmbedNorm(ids, NormUnit) }

// NormUnit is unit length, the L2 norm's p and Embed's.
const NormUnit = 2

// EmbedNorm is Embed's vector normalised as norm asks: below 0 as the readout
// leaves it, 0 scaled into int16's range by its largest magnitude, 2 unit
// length (NormUnit), any other p its Lp norm. The slice is Embed's.
func (e *Embedder) EmbedNorm(ids []int32, norm int) ([]float32, error) {
	if len(ids) == 0 {
		return nil, fmt.Errorf("model: Embed called with no tokens")
	}
	if n := e.MaxTokens(); n > 0 && len(ids) > n {
		return nil, fmt.Errorf("model: %d tokens, and this model embeds at most %d", len(ids), n)
	}
	if err := e.st.embedPrefill(ids, e.pooled, e.skipDense, norm); err != nil {
		return nil, err
	}
	if e.skipDense {
		return e.pooled[:e.m.Cfg.NEmbd], nil
	}
	return e.pooled, nil
}

// SetDeviceLayers places the session's blocks on d (Instance.SetDeviceLayers):
// max caps how many are offered, -1 offers every one. A bidirectional
// model's (EmbeddingGemma's) blocks are planned non-causal and placed the
// same way.
func (e *Embedder) SetDeviceLayers(d device.Layer, max int) error {
	return e.st.SetDeviceLayers(d, max)
}

// DeviceBlocks is how many of the session's blocks run on a device.
func (e *Embedder) DeviceBlocks() int { return e.st.GPULayers() }

// DeviceDeclines is why the device refused the blocks it did not take.
func (e *Embedder) DeviceDeclines() []DeviceDecline { return e.st.DeviceDeclines() }
