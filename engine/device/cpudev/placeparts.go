package cpudev

import (
	"fmt"
	"unsafe"

	"github.com/jitllm/jitllm/nn"
)

// Parts is an instance's parts on the CPU device; a part the plan states
// none of is nil.
type Parts struct {
	Head   *Head
	Pool   *Pool
	Entry  *Entry
	Inputs *Inputs
	Tables *Tables
	KVConv [nn.KVFormats]*KVConv
}

// formAhead forms every part p names side by side, ahead of the walk that
// makes them the parts the instance runs: the walk finds each in the forms'
// cache, its error among them. The parts are independent of one another.
func (e *Exec) formAhead(p *PartsPlan) {
	if !e.comp.Lowers() {
		return
	}
	plans := append([]PartPlan(nil), p.Head[:]...)
	if p.Pool {
		plans = append(plans, p.PoolPart)
	}
	if p.Entry {
		plans = append(plans, p.EntryParts[:]...)
	}
	plans = append(plans, p.Inputs[:]...)
	for _, t := range p.Tables {
		plans = append(plans, t.One, t.Many)
	}
	for _, kv := range p.KV {
		for _, k := range kv {
			plans = append(plans, k.Narrow, k.Widen)
		}
	}
	// The target is probed once, before the forms read it side by side.
	e.comp.Device()
	sideBySide(e.comp.forms.fan, len(plans), func(i int) {
		if q := plans[i]; !q.Skip && q.Graph != nil {
			e.FormGraph(q)
		}
	})
}

// FormPartsAhead starts forming every part p names (formAhead) beside the
// rest of the placement's composition, the blocks' forms among it, and
// returns the wait for them (nn.PartsAheadFormer).
func (e *Exec) FormPartsAhead(p *PartsPlan) func() {
	if e.dev == nil || !e.comp.Lowers() {
		return func() {}
	}
	placed := e.comp.Place()
	// The target is probed here, before the forms on both sides read it.
	e.comp.Device()
	done := make(chan struct{})
	go func() {
		defer close(done)
		e.formAhead(p)
	}()
	return func() {
		<-done
		placed()
	}
}

// PlaceParts composes every part of p and makes it the part the instance
// runs, each counted served or declined in the execution's steps. Nothing
// before the execution's first placement.
func (e *Exec) placeParts(p *PartsPlan) Parts {
	var out Parts
	if e.dev == nil {
		return out
	}
	e.formAhead(p)
	var h [27]Part
	for i := range p.Head {
		h[i] = e.FormPart(p.Head[i])
	}
	out.Head = NewHead(e.dev, &e.steps, HeadParts{Head: h[0], Hidden: h[1], Rows: h[2], Pick: h[3], Sample: h[4], Walk: h[5],
		Row: h[6], Cut: h[7], WalkProb: h[8], CutProb: h[9], CutK: h[10], CutKProb: h[11], OutNorm: h[12], Logprobs: h[13],
		Mask: h[14], Decide: h[15], CutTyp: h[16], CutTypProb: h[17], CutKTyp: h[18], CutKTypProb: h[19], Miro: h[20], MiroV1: h[21], WalkInfill: h[22], Adaptive: h[23], Stage: h[24], LogprobsRow: h[25], Keep: h[26]}, p.HeadNorm, boundWeights{e.b, p.HeadW}, p.D, p.NVocab, p.TopLog, p.Infill, max(p.Planes, 1))
	out.Head.PlaneFault = e.PlaneFault
	if p.Pool {
		part := e.FormPart(p.PoolPart)
		var weights []unsafe.Pointer
		if f := part.F; f != nil {
			ws, why := boundWeights{e.b, p.PoolW}.Bind(f)
			if why != nn.DeclineServes {
				part.F, part.Why = nil, why
				part.Err = fmt.Errorf("the readout's weights: %w", e.b.Err())
			}
			weights = ws
		}
		out.Pool = NewPool(e.dev, &e.steps, part, weights, p.PoolRows, p.D, p.PoolWidth, p.PoolRaw, p.PoolNorm)
	}
	if p.Entry {
		out.Entry = NewEntry(e.dev, &e.steps, e.FormPart(p.EntryParts[0]), e.FormPart(p.EntryParts[1]), boundWeights{e.b, p.EntryW}, p.EntryWidth)
	}
	out.Inputs, out.Tables = e.callParts(p)
	// A plan stating no history's conversions (a call's whose blocks keep
	// none) leaves the execution's as they are.
	kv := false
	for _, plans := range p.KV {
		kv = kv || len(plans) > 0
	}
	if kv {
		e.kvconv = nil
	}
	for f, plans := range p.KV {
		if len(plans) == 0 {
			continue
		}
		conv := make([]KVConvForms, len(plans))
		for i, k := range plans {
			conv[i] = KVConvForms{FW: k.FW, HW: k.HW, Narrow: e.FormPart(k.Narrow), Widen: e.FormPart(k.Widen)}
		}
		kc := NewKVConv(e.dev, conv, nn.KVFmt(f).Halves())
		out.KVConv[f] = kc
		if nn.KVFmt(f) == p.KVFmt {
			e.kvconv = kc
		}
	}
	return out
}

// callParts is a call's input rows and rotary tables, as p states them.
func (e *Exec) callParts(p *PartsPlan) (*Inputs, *Tables) {
	var in [4]Part
	for i := range in {
		in[i] = e.FormPart(p.Inputs[i])
	}
	inputs := NewInputs(e.dev, &e.steps, in[0], in[1], in[2], in[3], p.Given, p.WritesX, boundWeights{e.b, p.InputsW}, p.D, p.PleW, max(p.InPlanes, 1))
	inputs.PlaneFault = e.PlaneFault
	one, many := make([]Part, len(p.Tables)), make([]Part, len(p.Tables))
	for i, t := range p.Tables {
		one[i], many[i] = e.FormPart(t.One), e.FormPart(t.Many)
	}
	return inputs, NewTables(e.dev, one, many, p.TablePlanes, p.TableWidths, boundWeights{e.b, p.TablesW})
}
