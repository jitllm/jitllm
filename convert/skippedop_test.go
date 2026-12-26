package convert

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// TestAnOpWhoseWeightTheModelLacksIsNotAStep holds that a statement may name a
// step the model may not take -- a norm whose weight some checkpoints of the
// family hold and others do not -- and that where the weight is absent the op
// is LEFT OUT, its output being its input.
//
// Without this a statement cannot say what the family does: the op would run
// over no weight at all, which is a step the reference never takes, and the
// alternative is a statement per checkpoint.
func TestAnOpWhoseWeightTheModelLacksIsNotAStep(t *testing.T) {
	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	recipe := &mjGraph{Block: []mjBlockOp{
		{Op: "in", Out: "x", Width: "embd"},
		{Op: "norm", In: mjNames{"x"}, W: mjNames{"attn_norm?"}, Out: "n"},
		{Op: "matvec", In: mjNames{"n"}, W: mjNames{"attn_output"}, Rows: "embd", Out: "o"},
		{Op: "out", In: mjNames{"o"}},
	}}
	if err := recipe.check(names); err != nil {
		t.Fatalf("the statement: %v", err)
	}
	used, err := usedGraphs(recipe)
	if err != nil {
		t.Fatal(err)
	}

	build := func(t *testing.T, holdsNorm bool) *graph.Graph {
		t.Helper()
		cfg := &jlm.Config{NLayer: 1, NEmbd: 8, NHead: 2, NKVHead: 2, HeadDim: 4, NFFN: 16, RMSEps: 1e-6}
		s := &jlm.Source{Config: cfg, Tensors: []jlm.Tensor{{
			Role: jlm.RoleAttnOut, Block: 0, Index: -1, Type: jlm.TypeF32, NDim: 2, Dims: [4]uint64{8, 8}}}}
		if holdsNorm {
			s.Tensors = append(s.Tensors, jlm.Tensor{Role: jlm.RoleAttnNorm, Block: 0, Index: -1,
				Type: jlm.TypeF32, NDim: 1, Dims: [4]uint64{8}})
		}
		g, _, err := blockGraphOf(cfg, newSource(s), 0, 0, jlm.OwnerTokens, recipe, used, jinja.NewDict(), names, nil)
		if err != nil {
			t.Fatalf("the stated block: %v", err)
		}
		return g
	}
	norms := func(g *graph.Graph) int {
		n := 0
		for i := range g.Ops {
			if g.Ops[i].Kind == graph.OpNorm {
				n++
			}
		}
		return n
	}

	t.Run("held, the block takes the step", func(t *testing.T) {
		if n := norms(build(t, true)); n != 1 {
			t.Errorf("VIOLATION: the model holds the norm's weight and the block states %d norms, wants 1", n)
		}
	})
	t.Run("absent, the block does not", func(t *testing.T) {
		g := build(t, false)
		if n := norms(g); n != 0 {
			t.Fatalf("VIOLATION: the model holds no norm weight and the block states %d norms: "+
				"it takes a step the reference does not", n)
		}
		// And what the norm would have written is what it would have read: the
		// matvec reads the block's input.
		var mv *graph.Op
		for i := range g.Ops {
			if g.Ops[i].Kind == graph.OpMatVec {
				mv = &g.Ops[i]
			}
		}
		if mv == nil {
			t.Fatal("VIOLATION: the block states no matvec, so this gate proved nothing")
		}
		if got, want := g.Values[mv.In[0]].Width, 8; got != want {
			t.Errorf("VIOLATION: the matvec reads a value %d wide, and the block's input is %d", got, want)
		}
	})

	// An op that may be left out writes one value from one. Nothing here gates
	// that: the graph language's own checker pins every op's operand and weight
	// counts before a statement is built from, so a norm stated over two values
	// is refused as "op 1 (norm): 2 operands and 1 weights" and never reaches
	// this rule. The guard in blockGraphOf states what the rule needs rather
	// than covering a path a checked statement can take.
}

// TestAnEmittedScaleIsLeftOutWhereItsWeightIs holds the leave-out for the one
// op shape whose weight count cannot say which weight defines it: an emitted
// op states none, because it is the generic emitter and what it binds is the
// statement's. One binding can say it -- an emit over a single weight IS that
// weight's op -- and a statement that marks it with ? has said so.
//
// The case this exists for: a family applies an elementwise scale that a
// reference folds into the weight beside it instead. A source carrying the
// folded weight carries no scale, and the scale's op is then not a step the
// model takes; a source carrying both runs it. The arithmetic is the same
// either way, because scaling a norm's weight and scaling its output are the
// same product.
func TestAnEmittedScaleIsLeftOutWhereItsWeightIs(t *testing.T) {
	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	recipe := &mjGraph{Block: []mjBlockOp{
		{Op: "in", Out: "x", Width: "embd"},
		{Op: "norm", In: mjNames{"x"}, W: mjNames{"attn_norm"}, Out: "n"},
		{Op: "emit", Kind: "map", In: mjNames{"n"}, Attr: map[string]string{"Fn": "'mul'"},
			Bind: []mjBinding{{W: "attn_out_gain?"}},
			Outs: []mjResult{{Name: "attn.gained", Width: "embd"}}, Out: "n"},
		{Op: "matvec", In: mjNames{"n"}, W: mjNames{"attn_output"}, Rows: "embd", Out: "o"},
		{Op: "out", In: mjNames{"o"}},
	}}
	if err := recipe.check(names); err != nil {
		t.Fatalf("the statement: %v", err)
	}
	used, err := usedGraphs(recipe)
	if err != nil {
		t.Fatal(err)
	}
	build := func(t *testing.T, holdsGain bool) *graph.Graph {
		t.Helper()
		cfg := &jlm.Config{NLayer: 1, NEmbd: 8, NHead: 2, NKVHead: 2, HeadDim: 4, NFFN: 16, RMSEps: 1e-6}
		s := &jlm.Source{Config: cfg, Tensors: []jlm.Tensor{
			{Role: jlm.RoleAttnOut, Block: 0, Index: -1, Type: jlm.TypeF32, NDim: 2, Dims: [4]uint64{8, 8}},
			{Role: jlm.RoleAttnNorm, Block: 0, Index: -1, Type: jlm.TypeF32, NDim: 1, Dims: [4]uint64{8}},
		}}
		if holdsGain {
			r, ok := names.blockRole("attn_out_gain")
			if !ok {
				t.Fatal("no role is named attn_out_gain: this gate names the wrong weight")
			}
			s.Tensors = append(s.Tensors, jlm.Tensor{Role: r, Block: 0, Index: -1,
				Type: jlm.TypeF32, NDim: 1, Dims: [4]uint64{8}})
		}
		g, _, err := blockGraphOf(cfg, newSource(s), 0, 0, jlm.OwnerTokens, recipe, used, jinja.NewDict(), names, nil)
		if err != nil {
			t.Fatalf("the stated block: %v", err)
		}
		return g
	}
	scales := func(g *graph.Graph) int {
		n := 0
		for _, o := range g.Ops {
			if o.Kind == graph.OpMap {
				n++
			}
		}
		return n
	}
	with, without := scales(build(t, true)), scales(build(t, false))
	if with != 1 {
		t.Errorf("VIOLATION: holding the gain, the block takes %d elementwise scale(s), wants 1", with)
	}
	if without != 0 {
		t.Errorf("VIOLATION: holding no gain, the block takes %d elementwise scale(s): "+
			"the op is a step over a weight the model does not hold", without)
	}
	// And the gate rests on the two differing, or it reads one block twice.
	if with == without {
		t.Fatalf("both blocks take %d scale(s): this gate sees nothing", with)
	}
}
