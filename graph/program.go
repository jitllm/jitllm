package graph

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
)

// A program outside the blocks is a stored graph that begins with the op
// reading what a request brings -- a picture's pixels (OpPicture), a clip's
// samples (OpSound) or rows handed in (OpRowsIn) -- where it reads one, and
// ends with the op stating where its rows go (OpWrite). Those two ops state
// facts; they are not run. Stripped is the program as it runs: the input
// op's value its first input, the written value its result.

// InputOp is the program's input op, nil where it reads none.
func (g *Graph) InputOp() *Op {
	if len(g.Ops) == 0 {
		return nil
	}
	switch o := &g.Ops[0]; o.Kind {
	case OpPicture, OpSound, OpRowsIn:
		if o.Kind == OpRowsIn || o.Attr.statesInput() {
			return o
		}
	}
	return nil
}

// WriteOp is the program's output op, nil where it states none.
func (g *Graph) WriteOp() *Op {
	if n := len(g.Ops); n > 0 && g.Ops[n-1].Kind == OpWrite {
		return &g.Ops[n-1]
	}
	return nil
}

// statesInput says a picture or a clip op states what a program's input reads
// rather than being a step of one.
func (a *Attrs) statesInput() bool {
	return len(a.Steps) != 0 || a.Side != 0 || a.Geometry != nil || a.Video != nil || a.Rate != 0 ||
		a.Hop != 0 || a.MostSamples != 0 || a.EntryDrop != 0
}

// Stripped is program g as it runs: without its input op, whose value
// becomes its first input, and without its output op, whose rows become its
// result. g is left as it is.
func (g *Graph) Stripped() *Graph {
	out := &Graph{Version: g.Version, Block: g.Block, Values: g.Values, In: g.In, Out: g.Out, Routed: g.Routed}
	ops := g.Ops
	if in := g.InputOp(); in != nil {
		if len(in.Out) == 1 {
			out.In = append([]ValueID{in.Out[0]}, g.In...)
		}
		ops = ops[1:]
	}
	if w := g.WriteOp(); w != nil {
		if len(w.In) == 1 {
			out.Out = []ValueID{w.In[0]}
		}
		ops = ops[:len(ops)-1]
	}
	out.Ops = append([]Op(nil), ops...)
	return out
}

// VerifyProgram holds program g to what its input and output ops state and
// verifies the program as it runs (Stripped) against f.
func VerifyProgram(g *Graph, f Facts) error {
	if err := programValid(g); err != nil {
		return err
	}
	return Verify(g.Stripped(), f)
}

// ProgramValid holds program g's input and output ops to what this build
// reads, without the tensors a verification needs: a container stating
// something this build cannot run is refused where it is read.
func ProgramValid(g *Graph) error { return programValid(g) }

func programValid(g *Graph) error {
	w := g.WriteOp()
	if w == nil {
		return fmt.Errorf("graph: a program states no place its rows go")
	}
	a := &w.Attr
	switch a.To {
	case WriteBlock, WriteAdd, WriteOut:
		if a.Of < 0 {
			return fmt.Errorf("graph: a program writes its rows at block %d", a.Of)
		}
	case WritePrompt:
	default:
		return fmt.Errorf("graph: a program writes its rows to place %d", a.To)
	}
	if len(w.In) != 1 || len(w.Out) != 0 {
		return fmt.Errorf("graph: a program's output op reads %d values and writes %d", len(w.In), len(w.Out))
	}
	if len(a.From) != 0 && (len(a.From) != len(g.In) || g.InputOp() != nil) {
		return fmt.Errorf("graph: a program reads %d inputs and names %d blocks' rows for them", len(g.In), len(a.From))
	}
	for _, f := range a.From {
		if f < jlm.ChainBounds {
			return fmt.Errorf("graph: a program reads block %d", f)
		}
	}
	if a.Group < 0 || a.ReadoutRows < 0 || a.RowParts < 0 {
		return fmt.Errorf("graph: a program groups %d rows, reads out %d and lays a row over %d parts",
			a.Group, a.ReadoutRows, a.RowParts)
	}
	if a.Prompt != nil && a.Prompt.GridDiv < 0 {
		return fmt.Errorf("graph: the stated rows are a grid divided by %d", a.Prompt.GridDiv)
	}
	for i := 1; i < len(g.Ops)-1; i++ {
		if k := g.Ops[i].Kind; k == OpRowsIn || k == OpWrite || (k == OpPicture || k == OpSound) && g.Ops[i].Attr.statesInput() {
			return fmt.Errorf("graph: a program states its input or output at op %d of %d", i, len(g.Ops))
		}
	}
	in := g.InputOp()
	if in == nil {
		if len(g.Ops) > 0 && g.Ops[0].Kind == OpRowsIn {
			return fmt.Errorf("graph: a program's first op states rows handed in and reads them as a value")
		}
		return nil
	}
	ia := &in.Attr
	switch in.Kind {
	case OpPicture:
		if err := jlm.PicturesValid(ia.Steps, int32(ia.Side), ia.Geometry, ia.Video, false); err != nil {
			return err
		}
	case OpSound:
		if ia.Hop != 0 && ia.MostSamples == 0 {
			return fmt.Errorf("graph: a clip framed every %d samples and bounded at none", ia.Hop)
		}
		if ia.Rate <= 0 || ia.Hop < 0 || ia.MostSamples < 0 || ia.EntryDrop < 0 {
			return fmt.Errorf("graph: a clip read at %d Hz, a frame every %d of at most %d samples, %d rows left out",
				ia.Rate, ia.Hop, ia.MostSamples, ia.EntryDrop)
		}
	case OpRowsIn:
		if err := jlm.AsksValid(ia.Asks); err != nil {
			return err
		}
		if ia.CondWidth < 0 || ia.CondRows < 0 {
			return fmt.Errorf("graph: rows handed in conditioned by %d rows of %d", ia.CondRows, ia.CondWidth)
		}
	}
	if len(in.In) != 0 || len(in.Out) > 1 {
		return fmt.Errorf("graph: a program's input op reads %d values and writes %d", len(in.In), len(in.Out))
	}
	return nil
}
