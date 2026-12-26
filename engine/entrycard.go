package engine

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// A prediction block's entry -- its tokens' rows and the trunk's hidden
// rows, normed, side by side through its projection (mtpEntryGraph) -- runs
// where the block does. On a device that runs rows apart from any block
// (RowsRunner) it is a part of that device, formed when the block
// is placed there, its tensors read by the device from the file; the block's
// host page then goes as any placed block's does (releasePlacedPage). On the
// CPU device it is the instance's CPU part (Instance.entry), which reads the
// page.

// entryOnDevice forms the entry of prediction block li, the one the
// instance starts at, on the device its blocks run on, and reports whether
// that device serves it.
func (s *Instance) entryOnDevice(li int) bool {
	if li != s.lo || li < s.c.NLayer {
		return false
	}
	rd, ok := s.ld.(RowsRunner)
	if !ok {
		return false
	}
	if s.entryDev == rd {
		return true
	}
	p := s.entryPart(li)
	if p == nil {
		return false
	}
	if !rd.PrepRows(p) {
		why := "the device does not form it"
		if er, ok := s.ld.(ErrReporter); ok && er.Err() != "" {
			why = er.Err()
		}
		s.noteDecline(fmt.Sprintf("prediction block %d's entry stays on the CPU device: %s", li, why))
		return false
	}
	s.entryDev, s.entryRows = rd, p
	s.entryToks = make([]uint32, p.Rows)
	s.entryIn = make([][]float32, 1)
	return true
}

// entryPart is prediction block li's entry as a part of a device: its graph
// at cpuRowsCap rows, its matrices the container's entries (the trunk's
// table where the block carries none), which the device reads into frames
// of its own, and copies of its vectors, so the part outlives the block's
// host page. nil where the model states no entry for li.
func (s *Instance) entryPart(li int) *device.RowsPart {
	fg := s.m.FrontGraphs()
	i := li - s.c.NLayer
	if i < 0 || i >= len(fg.MtpEntry) || fg.MtpEntry[i] == nil {
		return nil
	}
	g, l := fg.MtpEntry[i], s.layer(li)
	p := &device.RowsPart{Graph: g, Rows: cpuRowsCap, Weights: map[jlm.Role]jlm.Weight{}, Vectors: map[jlm.Role][]float32{},
		File: s.m.Container, Part: device.PartMTP}
	for _, o := range g.Ops {
		for _, b := range o.Weight {
			if v := l.Vector(b.Role); len(v) > 0 {
				p.Vectors[b.Role] = slices.Clone(v)
				continue
			}
			t := l.Held(b.Role)
			if t == nil || t.E == nil {
				return nil
			}
			p.Weights[b.Role] = model.Wt(*t)
		}
	}
	return p
}

// deviceEntry writes rows rows of z, the prediction block's input, from the
// tokens toks and the trunk's hidden rows x on the device the entry was
// formed on, a form's rows at a time; false where the block is not on that
// device or the device declined a call (counted there), which leaves the
// rows to the CPU device's part.
func (s *Instance) deviceEntry(z, x []float32, toks []int32, rows int) bool {
	if rd, ok := s.ld.(RowsRunner); !ok || s.entryDev == nil || s.entryDev != rd || !s.devAt(s.lo) {
		return false
	}
	p := s.entryRows
	w := len(x) / rows
	for r0 := 0; r0 < rows; {
		k := min(p.Rows, rows-r0)
		for j := range k {
			s.entryToks[j] = uint32(toks[r0+j])
		}
		// Held rather than built: a ... argument spilled at an interface call
		// escapes, which is one allocation a warm row (entryIn).
		s.entryIn[0] = x[r0*w : (r0+k)*w]
		if !s.entryDev.RunRows(p, k, nil, nil, s.entryToks[:k], z[r0*w:(r0+k)*w], s.entryIn...) {
			return false
		}
		r0 += k
	}
	return true
}
