package model

import (
	"fmt"
	"math"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// towerBlock is the reference a family's STATED picture block is held against,
// and it is test-only: nothing the engine runs builds a picture block any more.
// It is the block the engine used to build from a tower's numbers, frozen here
// as what the statements must reproduce -- the same role internal/oracle plays
// for the kernels.
//
// It is here rather than deleted because thirteen of the eighteen families have
// no end-to-end gate that runs a picture through them: only SmolVLM, Qwen2-VL,
// Gemma 3, llava and InternVL do. Until each family has one, this comparison is
// the only thing that says a family's statement is the blocks it ran. Writing
// those gates retires this file.
// towerBlockOracle is block li of the model's block space (the tower's block
// li-NLayer): the stated block over the tensors its inventory holds -- each
// norm before a sublayer where held, biases where held, a gate where held,
// post-norms where held -- attending both ways over the picture's rows.
func towerBlock(li, i int, t *jlm.Tower, v *jlm.Vision, f graph.Facts) (*graph.Graph, error) {
	rot := TowerRotaryOf(t)
	bl := &t.Block
	has := func(r jlm.Role) bool {
		_, ok := f.Inventory[r]
		return ok
	}
	stored := func(r jlm.Role) []jlm.Role {
		if has(r) {
			return []jlm.Role{r}
		}
		return nil
	}
	for _, r := range []jlm.Role{jlm.RoleVAttnQ, jlm.RoleVAttnK, jlm.RoleVAttnV, jlm.RoleVAttnOut, jlm.RoleVFC1, jlm.RoleVFC2} {
		if !has(r) {
			return nil, fmt.Errorf("the block holds no %v", r)
		}
	}
	d, hd := int(v.NEmbd), int(bl.HeadDim)
	qdim, kvDim := int(bl.NHead)*hd, int(bl.NKVHead)*hd
	eps := float64(bl.Eps)
	b := graph.NewBlock(li)
	norm := func(x graph.ValueID, r, bias jlm.Role) graph.ValueID {
		switch {
		case !has(r):
			return x
		case bl.Norm == jlm.NormLayer:
			return b.LayerNorm(x, r, eps, stored(bias)...)
		}
		return b.Norm(x, r, eps)
	}
	// clamp holds x, w wide, to the bounds at slot of the block's clipped
	// linears (RoleVClamp: four a matrix, input then output, min then max),
	// where it holds them.
	clamp := func(x graph.ValueID, w, slot int) graph.ValueID {
		if !has(jlm.RoleVClamp) {
			return x
		}
		return b.Emit(graph.OpClamp, []graph.ValueID{x}, []graph.Result{{Name: "clamp", Width: w}},
			[]graph.Binding{{Role: jlm.RoleVClamp, K: 28}}, graph.Attrs{Offset: slot}, nil, nil)[0]
	}
	// mv is the matrix r over x, in wide to out wide, both clamped by
	// matrix m's bounds.
	mv := func(x graph.ValueID, r jlm.Role, in, out, m int, bias ...jlm.Role) graph.ValueID {
		x = clamp(x, in, 4*m)
		// A matrix stored wider than the row, its k padded to whole blocks
		// (quantizeTower), reads the row widened with zeros.
		if k := f.Inventory[r].K; k > in {
			x = b.Pad(x, k)
		}
		return clamp(b.MatVec(x, r, out, bias...), out, 4*m+2)
	}
	x := b.In("x", d)
	n := norm(x, jlm.RoleVAttnNorm, jlm.RoleVAttnNormBias)
	q := mv(n, jlm.RoleVAttnQ, d, qdim, 0, stored(jlm.RoleVAttnQBias)...)
	k := mv(n, jlm.RoleVAttnK, d, kvDim, 1, stored(jlm.RoleVAttnKBias)...)
	vv := mv(n, jlm.RoleVAttnV, d, kvDim, 2, stored(jlm.RoleVAttnVBias)...)
	if has(jlm.RoleVAttnQNorm) {
		q = b.HeadNorm(q, jlm.RoleVAttnQNorm, hd, eps)
	}
	if has(jlm.RoleVAttnKNorm) {
		k = b.HeadNorm(k, jlm.RoleVAttnKNorm, hd, eps)
	}
	if bl.VNorm {
		vv = b.Emit(graph.OpHeadNorm, []graph.ValueID{vv}, []graph.Result{{Name: "v.norm", Width: kvDim}}, nil,
			graph.Attrs{Eps: eps, HeadDim: hd}, nil, nil)[0]
	}
	if len(bl.Rope.Runs) > 0 {
		layout := graph.RopeNorm
		if bl.Rope.Neox {
			layout = graph.RopeNeox
		}
		a := graph.Attrs{HeadDim: hd, NRot: rot.NRot, Base: rot.Base, Layout: layout}
		q = b.Emit(graph.OpRope, []graph.ValueID{q}, []graph.Result{{Name: "q.rope", Width: qdim}}, nil, a, nil, nil)[0]
		k = b.Emit(graph.OpRope, []graph.ValueID{k}, []graph.Result{{Name: "k.rope", Width: kvDim}}, nil, a, nil, nil)[0]
	}
	hist := graph.StateRef{State: graph.StateKV, Version: b.KVAppend(k, vv, 0)}
	scale := float64(bl.AttnScale)
	if scale == 0 {
		scale = 1 / math.Sqrt(float64(hd))
	}
	// A windowed block reads each row's keys from its window (the step's
	// row windows); a whole-picture block every row's.
	windowed := bl.Window > 0 && !slices.Contains(bl.Full, int32(i))
	att := b.AttendOf(q, hist, graph.Attrs{NHead: int(bl.NHead), NKVHead: int(bl.NKVHead), HeadDim: hd, Scale: scale, Bidir: true,
		RowWindows: windowed})
	ao := mv(att, jlm.RoleVAttnOut, qdim, d, 3, stored(jlm.RoleVAttnOutBias)...)
	if has(jlm.RoleVPostAttnNorm) {
		ao = b.Norm(ao, jlm.RoleVPostAttnNorm, eps)
	}
	x2 := b.Add(x, ao)
	n2 := norm(x2, jlm.RoleVFFNNorm, jlm.RoleVFFNNormBias)
	ffn := f.Inventory[jlm.RoleVFC1].Rows
	var acts []graph.ValueID
	if has(jlm.RoleVFFNGate) {
		acts = append(acts, mv(n2, jlm.RoleVFFNGate, d, ffn, 4, stored(jlm.RoleVFFNGateBias)...))
	}
	acts = append(acts, mv(n2, jlm.RoleVFC1, d, ffn, 5, stored(jlm.RoleVFC1Bias)...))
	h, err := b.Stated("act", &bl.Act, acts, ffn, f)
	if err != nil {
		return nil, fmt.Errorf("the stated activation: %w", err)
	}
	fo := mv(h, jlm.RoleVFC2, ffn, d, 6, stored(jlm.RoleVFC2Bias)...)
	if has(jlm.RoleVPostFFNNorm) {
		fo = b.Norm(fo, jlm.RoleVPostFFNNorm, eps)
	}
	b.Out(b.Add(x2, fo))
	return b.G, graph.Verify(b.G, f)
}
