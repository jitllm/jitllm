package cpudev

import (
	"unsafe"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// Weights is where a part's form reads its weights, resolved for the block
// the part reads them in, or why the device cannot read one.
type Weights interface {
	Bind(f *Form) ([]unsafe.Pointer, device.Decline)
}

// boundWeights is a part's weights as the execution's bindings read them.
type boundWeights struct {
	b *Bindings
	w PartWeights
}

func (w boundWeights) Bind(f *Form) ([]unsafe.Pointer, device.Decline) {
	return w.b.Bind(f, w.w.Block, w.w.Of)
}

// PlaceLanes is Place (engine.LanePlacer).
func (e *Exec) PlaceLanes(n int, l Lease, planes [graph.MaxRopeTables][]float32, nExpert int, prof bool) {
	e.Place(n, l, planes, nExpert, prof)
}

// PlaceParts composes every part of p (engine.PartsPlacer): a part the plan
// states none of is nil.
func (e *Exec) PlaceParts(p *PartsPlan) PlacedParts {
	defer e.comp.Place()()
	var out PlacedParts
	pp := e.placeParts(p)
	if pp.Head != nil {
		out.Head = pp.Head
	}
	if pp.Pool != nil {
		out.Pool = pp.Pool
	}
	if pp.Entry != nil {
		out.Entry = pp.Entry
	}
	if pp.Inputs != nil {
		out.Inputs = pp.Inputs
	}
	if pp.Tables != nil {
		out.Tables = pp.Tables
	}
	for f, c := range pp.KVConv {
		if c != nil {
			out.KVConv[f] = c
		}
	}
	return out
}

// PlaceStated composes a tower's parts on the execution (engine.PartPlacer).
func (e *Exec) PlaceStated(p PartPlans, dense Tensors, taps []Tensors) (StatedParts, error) {
	defer e.comp.Place()()
	t, err := NewTower(e, p, dense, taps)
	if err != nil {
		return nil, err
	}
	return t, nil
}

// RowsServed says whether block li's rows run as one call, and why not
// (engine.BlockRows).
func (e *Exec) RowsServed(li int) device.Decline {
	cb, why := e.Block(li)
	switch {
	case cb == nil:
		return why
	case cb.Rows == nil:
		return max(cb.Why, cb.RowsWhy)
	}
	return device.DeclineServes
}

// BankViews is the bindings' (engine.BankViewer).
func (e *Exec) BankViews(li, n int, ent [3]*jlm.Entry) bool { return e.b.BankViews(li, n, ent) }
