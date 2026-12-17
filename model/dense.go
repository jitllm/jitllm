package model

import (
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// Dense is a model's tensors outside its blocks -- the embedding, the
// position table, the output projection, an embedding model's heads, the
// per-layer and stream tables, a segment's entry and
// head and its taps -- as one instance binds them at the frames of the
// device running them (Model.BindDense). The model's own are descriptors:
// shapes and entries, no bytes.
type Dense struct {
	Embd, PosEmbd, Output Tensor
	SegmentDense          Layer
	// Mats is the model's other dense matrices, by role (Model.DenseMats).
	Mats        []roleTensor
	SegmentTaps []Layer
}

// BindDense makes d an instance's own copy of the model's dense tensors,
// bound at fr: each holds its own packed planes, so binding one copy moves
// no other.
func (m *Model) BindDense(fr *jlm.Frames, d *Dense) error {
	d.Embd, d.PosEmbd, d.Output = m.Embd, m.PosEmbd, m.Output
	ts := []*Tensor{&d.Embd, &d.PosEmbd, &d.Output}
	d.Mats = make([]roleTensor, len(m.DenseMats))
	for i, x := range m.DenseMats {
		t := *x.T
		d.Mats[i] = roleTensor{x.Role, &t}
		ts = append(ts, &t)
	}
	for _, t := range ts {
		if t.Packed != nil {
			p := *t.Packed
			t.Packed = &p
		}
		bindOne(fr, t)
	}
	m.SegmentDense.CloneTo(&d.SegmentDense)
	if err := bindPacked(fr, m.Cfg, &d.SegmentDense); err != nil {
		return err
	}
	d.SegmentTaps = make([]Layer, len(m.SegmentTaps))
	for j := range m.SegmentTaps {
		m.SegmentTaps[j].CloneTo(&d.SegmentTaps[j])
		if err := bindPacked(fr, m.Cfg, &d.SegmentTaps[j]); err != nil {
			return err
		}
	}
	return nil
}

// denseNamed reports that a field of Dense names role r's matrix.
func denseNamed(r jlm.Role) bool {
	switch r {
	case jlm.RoleTokenEmbd, jlm.RolePosEmbd, jlm.RoleOutput:
		return true
	}
	return false
}

// Matrix is the dense matrix of role r a field of d does not name, nil for
// none (Dense.Mats).
func (d *Dense) Matrix(r jlm.Role) *Tensor {
	for _, x := range d.Mats {
		if x.Role == r {
			return x.T
		}
	}
	return nil
}

// DenseMatrix is the model's dense matrix of role r a field of Dense does
// not name (Model.DenseMats), nil for none.
func (m *Model) DenseMatrix(r jlm.Role) *Tensor {
	for _, x := range m.DenseMats {
		if x.Role == r {
			return x.T
		}
	}
	return nil
}

// Vector is the model's vector of role r outside its blocks (Model.Vecs),
// nil for none.
func (m *Model) Vector(r jlm.Role) []float32 { return nn.VectorOf(m.Vecs, r) }
