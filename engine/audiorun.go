package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/model"
)

// encodeClip writes the rows a clip puts in the prompt into dst: the clip as
// its container stores it, mixed to mono and resampled to the segment's rate
// as ffmpeg does (graph.OpSound), cut and padded as the segment reads it
// (Model.ClipLength), through its entry, its chained blocks and its head,
// one row of the text model's width for each row the blocks read.
func (s *Instance) encodeClip(tr *segmentRun, src model.InputSource, dst []float32) error {
	a := s.m.Container.Vision().Audio
	tg := tr.seg.Graphs
	tr.in.Rate, tr.in.MaxSamples = int(a.SampleRate), int(a.MaxSamples)
	if err := src.Decode(&tr.in); err != nil {
		return err
	}
	n := s.m.ClipLength(tr.in.Samples)
	tr.req[composer.RequestPicW] = uint32(n)
	frames, rows := s.m.ClipRows(n)
	D := tr.seg.Dims.Out
	if cap(tr.out) < tg.Out*D {
		tr.out = make([]float32, tg.Out*D)
	}
	out := tr.out[:tg.Out*D]
	if err := tr.s.chainRun(tr, tg, tr.in.Words, tr.in.Px, out, frames, rows); err != nil {
		return fmt.Errorf("model: the audio segment: %w", err)
	}
	if len(dst) != rows*D {
		return fmt.Errorf("a clip of %d rows and the segment writes %d", len(dst)/D, rows)
	}
	copy(dst, out[:rows*D])
	return nil
}
