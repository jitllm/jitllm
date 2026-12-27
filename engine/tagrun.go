package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/device"
)

// A token classifier's readout (jlm.Config.TokenLabels): the prompt's rows
// through every block as one bidirectional chunk, then the stated tag
// readout over the last rows, a row each (model.poolGraph's "tag"): the
// label's id, its probability, the mean of the probabilities over the span
// the request names for the row, the probabilities and the logits.

// Columns of a tag readout row.
const (
	TagColLabel = iota
	TagColScore
	TagColMean
	TagColProbs
)

// TagWidth is the width of a tag readout row of a classifier of labels
// labels: TagColProbs columns, then the probabilities and the logits.
func TagWidth(labels int) int { return TagColProbs + 2*labels }

// TagRequestWords is the request words a tag readout over n rows reads: the
// span slots 1 (first row) and 2 (past the last) of every row.
func TagRequestWords(n int) int { return composer.RequestRows + 3*n }

// TagRows runs ids as one bidirectional chunk and leaves the last block's
// rows, unnormed, in rows: len(ids) rows of the model's width.
func (s *Instance) TagRows(ids []int32, rows []float32) error {
	n, w := len(ids), s.c.NEmbd
	switch {
	case len(s.c.Labels) == 0:
		return fmt.Errorf("model: the container states no token labels")
	case n == 0 || n > s.maxSeq:
		return fmt.Errorf("model: %d tokens, and this instance holds %d", n, s.maxSeq)
	case len(rows) < n*w:
		return fmt.Errorf("model: %d rows of %d into %d", n, w, len(rows))
	}
	s.Reset()
	s.mark = embedMode{bidir: s.c.NonCausal, whole: true, rows: true, total: n, out: rows[:n*w]}
	s.emb = &s.mark
	defer func() { s.emb = nil }()
	_, err := s.Prefill(ids)
	return err
}

// TagReadout reads the tag readout of n rows of the model's width out of
// rows into out, a TagWidth row each. req is TagRequestWords(n) words, row
// r's span from word RequestRows+n+r to word RequestRows+2n+r; a row whose
// span is empty reads a mean of zero.
func (s *Instance) TagReadout(rows []float32, n int, req []uint32, out []float32) error {
	w, tw := s.c.NEmbd, s.poolWidth()
	switch {
	case len(s.c.Labels) == 0:
		return fmt.Errorf("model: the container states no token labels")
	case tw != TagWidth(len(s.c.Labels)):
		return fmt.Errorf("model: a readout %d wide over %d labels", tw, len(s.c.Labels))
	case n <= 0 || n > s.maxSeq:
		return fmt.Errorf("model: %d rows, and this instance holds %d", n, s.maxSeq)
	case len(rows) < n*w || len(out) < n*tw:
		return fmt.Errorf("model: %d rows of %d into %d, out %d", n, w, len(rows), len(out))
	case len(req) < TagRequestWords(n):
		return fmt.Errorf("model: %d request words for %d rows", len(req), n)
	}
	if s.readout == nil || !s.readout.Pool(rows[:n*w], n, req, out[:n*tw], false, 0) {
		if _, err := s.m.UncoveredAt(-3); err != nil {
			return fmt.Errorf("model: the readout's graph: %w", err)
		}
		if s.readout != nil && s.readout.PrepErr() != nil {
			err := s.readout.PrepErr()
			return fmt.Errorf("model: the readout has no composed form on the CPU: %w", err)
		}
		return fmt.Errorf("model: the tag readout has no composed form on this instance: %v", s.prepErr())
	}
	return nil
}

// SetDeviceLayers offers up to max of the tagger's blocks to d (-1 as many
// as it holds, nil d brings them home). The readout stays on the CPU.
func (t *Tagger) SetDeviceLayers(d device.Card, max int) error {
	return t.st.SetDeviceLayers(d, max)
}

// DeviceBlocks is how many of the tagger's blocks run on a device.
func (t *Tagger) DeviceBlocks() int { return t.st.GPULayers() }

// DeviceDeclines is why the device refused the blocks it did not take.
func (t *Tagger) DeviceDeclines() []DeviceDecline { return t.st.DeviceDeclines() }
