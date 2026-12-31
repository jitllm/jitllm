// The stated programs' lowering: a block's statement names a few small
// programs of its own -- an indexer's key, query and weight, a delta rule's
// decay and gate, a router's score -- and a container stores each as ops of
// this one little language (jlm.Program). Every program outside the blocks is a graph
// the container states, built at conversion and read back whole.
package graph

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
)

// LowerProgram adds p's ops to b over its inputs in, each op the graph's of
// the same arithmetic, and is the value p names as its result. rows is how
// many rows the call runs, for an op whose output count differs from its
// input's.
func LowerProgram(b *Builder, p *jlm.Program, in []ValueID, rows int, f Facts) (ValueID, error) {
	vals, err := LowerValues(b, p, in, rows, f, nil)
	if err != nil {
		return 0, err
	}
	return vals[p.Out], nil
}

// LowerValues is LowerProgram handing back every value, with blockOps
// lowering the ops only a block has (a rotary, an n-gram's rows, a recurrent
// tail): nil refuses them.
func LowerValues(b *Builder, p *jlm.Program, in []ValueID, rows int, f Facts,
	blockOps func([]ValueID, *jlm.StatedOp) (ValueID, error)) ([]ValueID, error) {
	if len(in) != int(p.NIn) {
		return nil, fmt.Errorf("a program of %d inputs over %d", p.NIn, len(in))
	}
	vals := append([]ValueID(nil), in...)
	shape := func(r jlm.Role) (Shape, error) {
		s, ok := f.Inventory[r]
		if !ok {
			return s, fmt.Errorf("binds %v, which the container does not hold", r)
		}
		return s, nil
	}
	width := func(v ValueID) int { return b.G.Values[v].Width }
	for i := range p.Ops {
		op := &p.Ops[i]
		ins := make([]ValueID, len(op.In))
		for j, v := range op.In {
			ins[j] = vals[v]
		}
		name := fmt.Sprintf("op%d", i)
		var out ValueID
		switch op.Code {
		case jlm.TOpLinear:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			// A matrix stored wider than the row, its k padded to whole
			// blocks, reads the row widened with zeros.
			x := ins[0]
			if width(x) < s.K {
				x = b.Pad(x, s.K)
			}
			out = b.MatVec(x, op.Bind[0], s.Rows, op.Bind[1:]...)
		case jlm.TOpAdd:
			out = b.Add(ins[0], ins[1])
		case jlm.TOpSub:
			out = b.Emit(OpMap, ins, []Result{{Name: "diff", Width: width(ins[0])}}, nil,
				Attrs{Fn: MapSub}, nil, nil)[0]
		case jlm.TOpLayerNorm:
			out = b.LayerNorm(ins[0], op.Bind[0], float64(op.Eps), op.Bind[1:]...)
		case jlm.TOpRMSNorm:
			if len(op.Bind) == 0 {
				w, hd := width(ins[0]), width(ins[0])
				if op.Span > 0 {
					hd = int(op.Span)
				}
				out = b.Emit(OpHeadNorm, ins, []Result{{Name: name, Width: w}}, nil,
					Attrs{Eps: float64(op.Eps), HeadDim: hd}, nil, nil)[0]
				break
			}
			if op.Span > 0 && int(op.Span) < width(ins[0]) {
				out = b.HeadNorm(ins[0], op.Bind[0], int(op.Span), float64(op.Eps))
				break
			}
			out = b.Norm(ins[0], op.Bind[0], float64(op.Eps))
		case jlm.TOpRope, jlm.TOpNGramRows, jlm.TOpTailConv:
			if blockOps == nil {
				return nil, fmt.Errorf("op %d is code %d, which only a block has", i, op.Code)
			}
			v, err := blockOps(ins, op)
			if err != nil {
				return nil, err
			}
			out = v
		case jlm.TOpScale, jlm.TOpShift:
			s, err := shape(op.Bind[0])
			if err != nil {
				return nil, err
			}
			fn := MapMul
			if op.Code == jlm.TOpShift {
				fn = MapAdd
			}
			out = b.Map(name, Attrs{Fn: fn}, []Binding{{Role: op.Bind[0], K: s.K, Rows: s.Rows}},
				width(ins[0]), ins[0])
		case jlm.TOpSum, jlm.TOpMax:
			fn := MapAdd
			if op.Code == jlm.TOpMax {
				fn = MapMax
			}
			w, a := 1, Attrs{Fn: fn}
			if op.Span > 0 {
				w, a.Span = width(ins[0])/int(op.Span), int(op.Span)
			}
			out = b.Emit(OpReduce, ins, []Result{{Name: name, Width: w}}, nil, a, nil, nil)[0]
		case jlm.TOpConcat:
			w := 0
			for _, v := range ins {
				w += width(v)
			}
			out = b.Emit(OpConcat, ins, []Result{{Name: name, Width: w}}, nil, Attrs{}, nil, nil)[0]
		case jlm.TOpSlice:
			out = b.Emit(OpSlice, ins, []Result{{Name: name, Width: int(op.Width)}}, nil,
				Attrs{Offset: int(op.Offset), Width: int(op.Width)}, nil, nil)[0]
		case jlm.TOpStated:
			w := int(op.Width)
			if w == 0 {
				w = width(ins[0])
			}
			v, err := b.Stated(name, op.Expr, ins, w, f)
			if err != nil {
				return nil, err
			}
			out = v
		default:
			return nil, fmt.Errorf("op %d is code %d, which this engine does not lower", i, op.Code)
		}
		vals = append(vals, out)
	}
	if int(p.Out) >= len(vals) {
		return nil, fmt.Errorf("a program naming value %d of %d as its result", p.Out, len(vals))
	}
	return vals, nil
}
