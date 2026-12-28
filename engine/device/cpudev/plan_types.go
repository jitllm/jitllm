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
	w device.PartWeights
}

func (w boundWeights) Bind(f *Form) ([]unsafe.Pointer, device.Decline) {
	return w.b.Bind(f, w.w.Block, w.w.Of)
}

// PlaceLanes is Place.
func (e *Exec) PlaceLanes(n int, l device.Lease, planes [graph.MaxRotaries][]float32, nExpert int, prof bool) {
	e.Place(n, l, planes, nExpert, prof)
}

// PlaceParts composes every part of p: a part the plan
// states none of is nil.
func (e *Exec) PlaceParts(p *device.PartsPlan) Parts {
	defer e.comp.Place()()
	return e.placeParts(p)
}

// PlaceStated composes a tower's parts on the execution.
func (e *Exec) PlaceStated(p device.PartPlans, dense device.Tensors, taps []device.Tensors) (*Statement, error) {
	defer e.comp.Place()()
	return NewTower(e, p, dense, taps)
}

// RowsServed says whether block li's rows run as one call, and why not.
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

// BankViews is the bindings'.
func (e *Exec) BankViews(li, n int, ent [3]*jlm.Entry) bool { return e.b.BankViews(li, n, ent) }
