package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/composer"
)

// encodeChained writes the rows a chained run puts in the prompt into dst:
// the rows its input brought, cut and padded as the statement reads them
// (Model.RunLength), through its entry, its chained blocks and its head, one
// row of the text model's width for each row the blocks read.
//
// It is named for what it RUNS -- a chain over the rows its input brought --
// and not for a kind of input. The caller has already decoded the input with
// the framing the statement states; nothing here asks what that input was.
func (s *Instance) encodeChained(tr *runState, dst []float32) error {
	tg := tr.run.Graphs
	n := s.m.RunLength(tr.run, tr.in.Samples)
	tr.req[composer.RequestPicW] = uint32(n)
	frames, rows := s.m.RunRows(tr.run, n)
	D := tr.run.Dims().Out
	if cap(tr.out) < tg.Out*D {
		tr.out = make([]float32, tg.Out*D)
	}
	out := tr.out[:tg.Out*D]
	if err := tr.s.chainRun(tr, tg, tr.in.Words, tr.in.Px, out, frames, rows); err != nil {
		return fmt.Errorf("model: the chained run: %w", err)
	}
	if len(dst) != rows*D {
		return fmt.Errorf("an input of %d rows and the run writes %d", len(dst)/D, rows)
	}
	copy(dst, out[:rows*D])
	return nil
}
