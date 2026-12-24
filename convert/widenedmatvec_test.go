package convert

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// TestAStatedMatVecReadsItsMatrixsWidth holds that a stated matvec reads its
// row as wide as the matrix is STORED, not as wide as the row is.
//
// A tower matrix's k is padded to whole blocks when it is quantized
// (quantizeTower), so the matrix is wider than the row that reads it and the
// padding is zeros. The block the engine built widened the row to meet it; a
// stated graph that did not would read every row of the matrix at the wrong
// offset -- the arithmetic still runs, every width still verifies, and the
// answer is wrong.
//
// The end-to-end gate cannot see this: the fixtures' widths land on whole
// blocks, so nothing is ever padded there and it passes with the widening
// taken out.
func TestAStatedMatVecReadsItsMatrixsWidth(t *testing.T) {
	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	recipe := &mjGraph{Block: []mjBlockOp{
		{Op: "in", Out: "x", Width: "embd"},
		{Op: "matvec", In: mjNames{"x"}, W: mjNames{"attn_output"}, Rows: "embd", Out: "o"},
		{Op: "out", In: mjNames{"o"}},
	}}
	if err := recipe.check(names); err != nil {
		t.Fatalf("the statement: %v", err)
	}
	used, err := usedGraphs(recipe)
	if err != nil {
		t.Fatal(err)
	}

	// The row is 8 wide and the matrix is stored 32 wide: its k was padded.
	const row, stored = 8, 32
	for _, c := range []struct {
		name string
		k    uint64
		pads bool
	}{
		{"stored wider than its row", stored, true},
		{"stored at its row's width", row, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg := &jlm.Config{NLayer: 1, NEmbd: row, NHead: 2, NKVHead: 2, HeadDim: 4, NFFN: 16, RMSEps: 1e-6}
			s := &jlm.Source{Config: cfg, Tensors: []jlm.Tensor{{
				Role: jlm.RoleAttnOut, Block: 0, Index: -1, Type: jlm.TypeF32,
				NDim: 2, Dims: [4]uint64{c.k, row}}}}
			g, _, err := blockGraphOf(cfg, newSource(s), 0, 0, jlm.OwnerTokens, recipe, used, jinja.NewDict(), names, nil)
			if err != nil {
				t.Fatalf("the stated block: %v", err)
			}
			var pad *graph.Op
			for i := range g.Ops {
				if g.Ops[i].Kind == graph.OpPad {
					pad = &g.Ops[i]
				}
			}
			switch {
			case c.pads && pad == nil:
				t.Fatalf("VIOLATION: the matrix is stored %d wide and the row is %d, and the block widens nothing: "+
					"it reads the matrix at the wrong stride", c.k, row)
			case !c.pads && pad != nil:
				t.Fatalf("VIOLATION: the matrix is stored at the row's width and the block widens the row anyway")
			case !c.pads:
				return
			}
			if w := g.Values[pad.Out[0]].Width; w != stored {
				t.Errorf("VIOLATION: the row is widened to %d and the matrix is stored %d wide", w, stored)
			}
		})
	}
}
