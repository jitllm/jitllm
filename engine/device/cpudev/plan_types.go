package cpudev

import (
	"unsafe"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// The placement's vocabulary is nn's; these name it where cpudev did.
type (
	Tensors     = nn.Tensors
	Source      = nn.Source
	ExpertPager = nn.ExpertPager
	Lease       = nn.Lease
	PartPlan    = nn.PartPlan
	PartsPlan   = nn.PartsPlan
	TablePlan   = nn.TablePlan
	KVConvPlan  = nn.KVConvPlan
	PartPlans   = nn.PartPlans
)

// Weights is where a part's form reads its weights, resolved for the block
// the part reads them in, or why the device cannot read one.
type Weights interface {
	Bind(f *Form) ([]unsafe.Pointer, nn.Decline)
}

// boundWeights is a part's weights as the execution's bindings read them.
type boundWeights struct {
	b *Bindings
	w nn.PartWeights
}

func (w boundWeights) Bind(f *Form) ([]unsafe.Pointer, nn.Decline) {
	return w.b.Bind(f, w.w.Block, w.w.Of)
}

// PlaceLanes is Place.
func (e *Exec) PlaceLanes(n int, l nn.Lease, planes [nn.MaxRopeTables][]float32, nExpert int, prof bool) {
	e.Place(n, l, planes, nExpert, prof)
}

// PlaceParts composes every part of p: a part the plan
// states none of is nil.
func (e *Exec) PlaceParts(p *nn.PartsPlan) Parts {
	defer e.comp.Place()()
	return e.placeParts(p)
}

// PlaceStated composes a tower's parts on the execution.
func (e *Exec) PlaceStated(p nn.PartPlans, dense nn.Tensors, taps []nn.Tensors) (*Statement, error) {
	defer e.comp.Place()()
	return NewTower(e, p, dense, taps)
}

// RowsServed says whether block li's rows run as one call, and why not.
func (e *Exec) RowsServed(li int) nn.Decline {
	cb, why := e.Block(li)
	switch {
	case cb == nil:
		return why
	case cb.Rows == nil:
		return max(cb.Why, cb.RowsWhy)
	}
	return nn.DeclineServes
}

// BankViews is the bindings'.
func (e *Exec) BankViews(li, n int, ent [3]*jlm.Entry) bool { return e.b.BankViews(li, n, ent) }
