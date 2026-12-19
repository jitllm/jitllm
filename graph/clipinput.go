package graph

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
)

// ClipInput is p over one more input, first, the clip: each frames op that
// names no input reads it, every other value one index on.
func ClipInput(p jlm.Program) (jlm.Program, error) {
	q := jlm.Program{NIn: p.NIn + 1, Out: p.Out + 1, Ops: make([]jlm.TowerOp, len(p.Ops))}
	read := false
	for i, op := range p.Ops {
		op.In = slices.Clone(op.In)
		for j := range op.In {
			op.In[j]++
		}
		if op.Code == jlm.TOpFrames && len(op.In) == 0 {
			op.In, read = []uint16{0}, true
		}
		q.Ops[i] = op
	}
	if !read {
		return q, fmt.Errorf("no frames op reads the clip")
	}
	return q, nil
}
