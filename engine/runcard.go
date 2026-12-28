package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// A run's head and taps -- the rows its last block leaves, and each tap's
// block's, made into a span's rows -- run where the run's last block does.
// On a device that runs rows apart from any block (nn.RowsRunner) each is a
// part of that device, formed when the run's blocks are placed or moved
// (placeRunParts), its tensors read by the device from the file; a part the
// device does not form is declined by name and runs composed on the CPU
// device (runState.parts), as every part does while the run's last block is
// on the CPU device.

// placeRunParts puts the head and taps of tr, whose call the instance runs,
// on the device the run's last block is on: each formed there where that
// device runs rows, each it declines left to the CPU device, and every one
// let go from a device the last block has left.
func (s *Instance) placeRunParts(tr *runState) {
	tg := tr.run.Graphs
	if tg == nil || tg.Chain || tg.Head == nil {
		return
	}
	var rd nn.RowsRunner
	if s.hi > s.lo && s.devAt(s.hi-1) {
		rd, _ = s.ld.(nn.RowsRunner)
	}
	if rd != nil && rd == tr.partsOn {
		return
	}
	tr.releaseParts()
	if rd == nil {
		return
	}
	parts := make([]*nn.RowsPart, 1+len(tg.Taps))
	held := 0
	for k := range parts {
		what, g, l := "head", tg.Head, &s.m.RunsDense
		if k > 0 {
			what, g, l = fmt.Sprintf("tap %d", k-1), tg.Taps[k-1], &s.m.TapTensors[k-1]
		}
		p, why := rowsPartOf(s.m.Container, l, g, tg.Rows)
		if p != nil {
			p.Tap = k
		}
		if why == "" && !rd.PrepRows(p) {
			why = "the device does not form it"
			if er, ok := s.ld.(nn.ErrReporter); ok && er.Err() != "" {
				why = er.Err()
			}
		}
		if why != "" {
			s.noteDecline(fmt.Sprintf("the %s of the run reading %v stays on the CPU device: %s", what, tr.run.Decodes(), why))
			continue
		}
		parts[k] = p
		held++
	}
	if held == 0 {
		return
	}
	tr.partsOn, tr.cardParts = rd, parts
	if tr.partIn == nil {
		tr.partIn = make([][]float32, 1)
	}
}

// releaseParts lets the head's and taps' parts go on their device.
func (tr *runState) releaseParts() {
	for _, p := range tr.cardParts {
		if p != nil {
			tr.partsOn.ReleaseRows(p)
		}
	}
	tr.partsOn, tr.cardParts = nil, nil
}

// runPart runs tr's head (k 0) or its tap k-1 over the n rows in leaves
// into out, whose first o words are its square's: on the device it was
// placed on while the run's last block is there, else -- or where that
// device declines the call, counted there -- on the CPU device.
func (s *Instance) runPart(tr *runState, k, n int, in, out []float32, o int) error {
	if k < len(tr.cardParts) && tr.cardParts[k] != nil && s.devAt(s.hi-1) {
		p := tr.cardParts[k]
		tr.partIn[0] = in[:n*p.Graph.Values[p.Graph.In[0]].Width]
		if tr.partsOn.RunRows(p, n, tr.req[:tr.blockReq], tr.posTab, nil, out[:o], tr.partIn...) {
			return nil
		}
	}
	if k == 0 {
		return tr.parts.Head(n, tr.req, tr.posTab, in, out)
	}
	return tr.parts.Tap(k-1, n, tr.req, tr.posTab, in, out)
}

// rowsPartOf is graph g over rows rows, its weights l's, as a part of a
// device of its own: its matrices the container's entries, which the device
// reads into frames of its own, and its vectors; nil and why where l does
// not hold one it binds.
func rowsPartOf(f *jlm.File, l *model.Layer, g *graph.Graph, rows int) (*nn.RowsPart, string) {
	p := &nn.RowsPart{Graph: g, Rows: rows, Weights: map[jlm.Role]nn.Weight{}, Vectors: map[jlm.Role][]float32{}, File: f}
	for _, o := range g.Ops {
		for _, b := range o.Weight {
			if v := l.Vector(b.Role); len(v) > 0 {
				p.Vectors[b.Role] = v
				continue
			}
			st := l.Matrix(b.Role)
			if st == nil || st.E == nil {
				return nil, fmt.Sprintf("it binds %v, which the model does not hold", b.Role)
			}
			p.Weights[b.Role] = model.Wt(*st)
		}
	}
	return p, ""
}
