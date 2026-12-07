package graph

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
)

// ExpertSelection is the selection g's routed banks read (an expert
// matvec's In[1]), -1 for a graph reading none.
func ExpertSelection(g *Graph) ValueID {
	for _, o := range g.Ops {
		if o.Kind == OpExpertMatVec && len(o.In) == 2 && len(o.Weight) > 0 && jlm.ExpertBank(o.Weight[0].Role) {
			return o.In[1]
		}
	}
	return -1
}

// routedWeights is the picks' weights g's routed banks' outputs are
// multiplied by and the op multiplying them, -1 for a graph weighting none:
// a bank's output may pass through ops of its own width first (a norm of
// each pick's row, a scale a pick reads) before the product with a value
// one word a pick.
func routedWeights(g *Graph) (w ValueID, at int) {
	sel := ExpertSelection(g)
	if sel < 0 {
		return -1, -1
	}
	k := g.Values[sel].Width
	bank := map[ValueID]bool{}
	for i, o := range g.Ops {
		if o.Kind == OpExpertMatVec && len(o.In) == 2 && len(o.Weight) > 0 && jlm.ExpertBank(o.Weight[0].Role) {
			bank[o.Out[0]] = true
			continue
		}
		if len(o.Out) != 1 {
			continue
		}
		from := ValueID(-1)
		for _, v := range o.In {
			if bank[v] {
				from = v
			}
		}
		if from < 0 {
			continue
		}
		if o.Kind == OpMap && o.Attr.Fn == MapMul && len(o.In) == 2 {
			other := o.In[0]
			if other == from {
				other = o.In[1]
			}
			if g.Values[other].Width == k && g.Values[from].Width > k {
				return other, i
			}
		}
		if g.Values[o.Out[0]].Width == g.Values[from].Width && (o.Kind == OpMap || o.Kind == OpHeadNorm) {
			bank[o.Out[0]] = true
		}
	}
	return -1, -1
}

// RoutedInputs is what g's routed experts (g.Routed) read from the ops
// before them, in the order they first read it, and their weighted sum: the
// one value they make that a later op reads, as wide as the residual. It
// refuses a region reading a state, or one of the block's inputs but its
// mask (RoutedMask).
func RoutedInputs(g *Graph) (in []ValueID, sum ValueID, err error) {
	r := g.Routed
	if r == (Region{}) || r.Lo < 0 || r.Hi > len(g.Ops) || r.Lo >= r.Hi {
		return nil, -1, fmt.Errorf("a graph stating no routed experts")
	}
	made := map[ValueID]bool{}
	seen := map[ValueID]bool{}
	for _, v := range g.In {
		seen[v] = true
	}
	mask := RoutedMask(g)
	for i := r.Lo; i < r.Hi; i++ {
		o := g.Ops[i]
		if len(o.Reads) != 0 || len(o.Writes) != 0 {
			return nil, -1, fmt.Errorf("the routed experts' op %d (%v) touches a state", i, o.Kind)
		}
		for _, v := range o.In {
			switch {
			case made[v], v == mask:
			case seen[v] && !inList(in, v):
				return nil, -1, fmt.Errorf("the routed experts read the block's input %s", g.Values[v].Name)
			case !seen[v]:
				if x := g.Values[v]; x.Elem != ElemF32 || x.Rows != 0 {
					return nil, -1, fmt.Errorf("the routed experts read %s, a %v row of %d rows", x.Name, x.Elem, x.Rows)
				}
				seen[v] = true
				in = append(in, v)
			}
		}
		for _, v := range o.Out {
			made[v] = true
		}
	}
	sum = -1
	for i := r.Hi; i < len(g.Ops); i++ {
		for _, v := range g.Ops[i].In {
			if made[v] && v != sum {
				if sum >= 0 {
					return nil, -1, fmt.Errorf("the routed experts make two values later ops read")
				}
				sum = v
			}
		}
	}
	for _, v := range g.Out {
		if made[v] {
			return nil, -1, fmt.Errorf("the routed experts make the block's output")
		}
	}
	if sum < 0 {
		return nil, -1, fmt.Errorf("no later op reads the routed experts' sum")
	}
	out := g.Values[g.Out[0]].Width
	if g.Values[sum].Width != out || len(g.Out) != 1 {
		return nil, -1, fmt.Errorf("the routed experts' sum is %d wide beside a residual of %d", g.Values[sum].Width, out)
	}
	return in, sum, nil
}

func inList(vs []ValueID, v ValueID) bool {
	for _, x := range vs {
		if x == v {
			return true
		}
	}
	return false
}

// SplitRouted is g's routed experts, masked (MaskRouted), as a graph of
// their own that adds them to a residual, for a device running some of a
// selection's experts while another runs the rest: it reads one row, what
// the experts read (RoutedInputs' in, end to end), the mask, then the
// residual, and writes the residual plus their weighted sum. w is the
// row's width before the residual.
func SplitRouted(g *Graph) (part *Graph, w int, err error) {
	g, err = MaskRouted(g)
	if err != nil {
		return nil, 0, err
	}
	in, sum, err := RoutedInputs(g)
	if err != nil {
		return nil, 0, err
	}
	mask := RoutedMask(g)
	in = append(in, mask)
	for _, v := range in {
		w += g.Values[v].Width
	}
	rw := g.Values[g.Out[0]].Width
	part = &Graph{Version: g.Version, Block: g.Block}
	m := remap{g: g, to: part, ids: map[ValueID]ValueID{}}
	row := part.value("split", w+rw)
	part.In = []ValueID{row}
	off := 0
	for _, v := range in {
		x := g.Values[v]
		s := part.value(x.Name, x.Width)
		part.op(Op{Kind: OpSlice, In: []ValueID{row}, Out: []ValueID{s}, Attr: Attrs{Offset: off, Width: x.Width}})
		m.ids[v] = s
		off += x.Width
	}
	resid := part.value("resid", rw)
	part.op(Op{Kind: OpSlice, In: []ValueID{row}, Out: []ValueID{resid}, Attr: Attrs{Offset: w, Width: rw}})
	for i := g.Routed.Lo; i < g.Routed.Hi; i++ {
		m.op(g.Ops[i])
	}
	out := part.value(g.Values[g.Out[0]].Name, rw)
	part.op(Op{Kind: OpAdd, In: []ValueID{resid, m.id(sum)}, Out: []ValueID{out}})
	part.Out = []ValueID{out}
	return part, w, nil
}

// MaskRouted is g with one more input, its last, a word an expert: each
// pick's weight multiplied by its expert's word before the banks' outputs
// are weighted by it, so a device runs of a selection only the experts its
// mask holds at one, every other weighed zero. The routed region grows by
// the two ops.
func MaskRouted(g *Graph) (*Graph, error) {
	if RoutedMask(g) >= 0 {
		return g, nil
	}
	sel := ExpertSelection(g)
	wv, at := routedWeights(g)
	if sel < 0 || wv < 0 || at < g.Routed.Lo || at >= g.Routed.Hi {
		return nil, fmt.Errorf("the routed experts weigh their picks by no value a mask can scale")
	}
	n := 0
	for _, o := range g.Ops {
		if o.Kind == OpExpertMatVec && len(o.Weight) > 0 && jlm.ExpertBank(o.Weight[0].Role) && o.Weight[0].Sheets > 0 {
			n = o.Weight[0].Sheets
		}
	}
	if n <= 0 {
		return nil, fmt.Errorf("the routed banks state no count of experts")
	}
	d := *g
	d.Values = append([]Value(nil), g.Values...)
	d.In = append([]ValueID(nil), g.In...)
	mask := d.value("routed_mask", n)
	d.In = append(d.In, mask)
	picked := d.value("routed_mask.picked", g.Values[wv].Width)
	kept := d.value(g.Values[wv].Name+"_masked", g.Values[wv].Width)
	d.Ops = make([]Op, 0, len(g.Ops)+2)
	d.Ops = append(d.Ops, g.Ops[:at]...)
	d.Ops = append(d.Ops,
		Op{Kind: OpTake, In: []ValueID{mask, sel}, Out: []ValueID{picked}},
		Op{Kind: OpMap, In: []ValueID{wv, picked}, Out: []ValueID{kept}, Attr: Attrs{Fn: MapMul}})
	o := g.Ops[at]
	in := append([]ValueID(nil), o.In...)
	for k, v := range in {
		if v == wv {
			in[k] = kept
		}
	}
	o.In = in
	d.Ops = append(d.Ops, o)
	d.Ops = append(d.Ops, g.Ops[at+1:]...)
	d.Routed.Hi += 2
	return &d, nil
}

// RoutedMask is the input MaskRouted added to g, -1 for a graph without
// one: an input one op reads, an OpTake by the routed selection.
func RoutedMask(g *Graph) ValueID {
	sel := ExpertSelection(g)
	if sel < 0 || len(g.In) < 2 {
		return -1
	}
	for _, v := range g.In[1:] {
		n, take := 0, false
		for _, o := range g.Ops {
			for _, x := range o.In {
				if x == v {
					n++
				}
			}
			take = take || o.Kind == OpTake && len(o.In) == 2 && o.In[0] == v && o.In[1] == sel
		}
		if n == 1 && take {
			return v
		}
	}
	return -1
}

// SplitAddend is g with one more input, its last, added to the routed
// experts' weighted sum before any later op reads it: what another device
// ran of a selection (SplitRouted), summed where the block sums its own
// experts, ahead of whatever the block does with the sum (a norm, a
// scale). The addition is placed right after the routed region, which
// stays where it was.
func SplitAddend(g *Graph) (*Graph, error) {
	_, sum, err := RoutedInputs(g)
	if err != nil {
		return nil, err
	}
	d := *g
	d.Values = append([]Value(nil), g.Values...)
	d.In = append([]ValueID(nil), g.In...)
	rest := d.value("routed_rest", g.Values[sum].Width)
	d.In = append(d.In, rest)
	both := d.value(g.Values[sum].Name+"_split", g.Values[sum].Width)
	at := g.Routed.Hi
	d.Ops = make([]Op, 0, len(g.Ops)+1)
	d.Ops = append(d.Ops, g.Ops[:at]...)
	d.Ops = append(d.Ops, Op{Kind: OpAdd, In: []ValueID{sum, rest}, Out: []ValueID{both}})
	for _, o := range g.Ops[at:] {
		if inList(o.In, sum) {
			in := append([]ValueID(nil), o.In...)
			for k, v := range in {
				if v == sum {
					in[k] = both
				}
			}
			o.In = in
		}
		d.Ops = append(d.Ops, o)
	}
	return &d, nil
}

// RoutedAddend is the input SplitAddend added to g's routed experts' sum,
// -1 for a graph without one: an input of g that one op reads, the
// addition of that sum and it.
func RoutedAddend(g *Graph) ValueID {
	if len(g.In) < 2 {
		return -1
	}
	_, sum, err := RoutedInputs(g)
	if err != nil {
		return -1
	}
	v := g.In[len(g.In)-1]
	n, adds := 0, false
	for _, o := range g.Ops {
		for _, x := range o.In {
			if x == v {
				n++
			}
		}
		if o.Kind == OpAdd && len(o.In) == 2 && (o.In[0] == sum && o.In[1] == v || o.In[1] == sum && o.In[0] == v) {
			adds = true
		}
	}
	if n != 1 || !adds {
		return -1
	}
	return v
}
