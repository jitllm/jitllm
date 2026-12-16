package graph

import (
	"fmt"
	"slices"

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

// RouterLogits is the matrix product g's selection is made from: the first
// one back from its top-k's input through the ops before it; -1 for a graph
// that selects no experts.
func RouterLogits(g *Graph) ValueID {
	sel := ExpertSelection(g)
	if sel < 0 {
		return -1
	}
	made := map[ValueID]int{}
	for i, o := range g.Ops {
		for _, v := range o.Out {
			made[v] = i
		}
	}
	i, ok := made[sel]
	if !ok || g.Ops[i].Kind != OpTopK || len(g.Ops[i].In) == 0 {
		return -1
	}
	v := g.Ops[i].In[0]
	for range g.Ops {
		i, ok := made[v]
		if !ok || len(g.Ops[i].In) == 0 {
			return -1
		}
		if g.Ops[i].Kind == OpMatVec {
			return v
		}
		v = g.Ops[i].In[0]
	}
	return -1
}

// ExpertWeights is the picks' weights g's banks' outputs are multiplied by,
// then the values of their width each is an elementwise map of, back to the
// first that is not: nil for a graph that weights none.
func ExpertWeights(g *Graph) []ValueID {
	bank := map[ValueID]bool{}
	made := map[ValueID]int{}
	w := ValueID(-1)
	for i, o := range g.Ops {
		for _, v := range o.Out {
			made[v] = i
		}
		if o.Kind == OpExpertMatVec && len(o.In) == 2 && len(o.Weight) > 0 && jlm.ExpertBank(o.Weight[0].Role) {
			bank[o.Out[0]] = true
		}
		if w >= 0 || o.Kind != OpMap || o.Attr.Fn != MapMul || len(o.In) != 2 {
			continue
		}
		switch {
		case bank[o.In[0]]:
			w = o.In[1]
		case bank[o.In[1]]:
			w = o.In[0]
		}
	}
	var ws []ValueID
	for w >= 0 && len(ws) < len(g.Ops) {
		ws = append(ws, w)
		i, ok := made[w]
		if o := g.Ops[i]; !ok || o.Kind != OpMap || len(o.In) == 0 || g.Values[o.In[0]].Width != g.Values[w].Width {
			break
		}
		w = g.Ops[i].In[0]
	}
	return ws
}

// PickWeights is the value of one weight a pick that g's banks' outputs
// are multiplied by, -1 for none: the first value as wide as the selection
// that multiplies what a bank made -- its output, or what ops over it made
// (a norm per expert, a scale per expert).
func PickWeights(g *Graph) ValueID {
	sel := ExpertSelection(g)
	if sel < 0 {
		return -1
	}
	k := g.Values[sel].Width
	from := map[ValueID]bool{}
	for _, o := range g.Ops {
		if o.Kind == OpExpertMatVec && len(o.In) == 2 && len(o.Weight) > 0 && jlm.ExpertBank(o.Weight[0].Role) {
			from[o.Out[0]] = true
			continue
		}
		if o.Kind == OpMap && o.Attr.Fn == MapMul && len(o.In) == 2 {
			for j, x := range o.In {
				if y := o.In[1-j]; from[x] && !from[y] && g.Values[y].Width == k {
					return y
				}
			}
		}
		if slices.ContainsFunc(o.In, func(v ValueID) bool { return from[v] }) {
			for _, v := range o.Out {
				from[v] = true
			}
		}
	}
	return -1
}

// RoutedInputs is what g's routed experts (g.Routed) read from the ops
// before them, in the order they first read it, and their weighted sum: the
// one value they make that a later op reads. It refuses a region reading
// the block's inputs or a state, or making the block's output; the input a
// split adds (SplitAdd) is the device's, not what the experts read.
func RoutedInputs(g *Graph) (in []ValueID, sum ValueID, err error) {
	r := g.Routed
	if r == (Region{}) || r.Lo < 0 || r.Hi > len(g.Ops) || r.Lo >= r.Hi {
		return nil, -1, fmt.Errorf("a graph stating no routed experts")
	}
	made := map[ValueID]bool{}
	share, _, _ := SplitInput(g)
	seen := map[ValueID]bool{}
	for _, v := range g.In {
		seen[v] = true
	}
	for i := r.Lo; i < r.Hi; i++ {
		o := g.Ops[i]
		if len(o.Reads) != 0 || len(o.Writes) != 0 {
			return nil, -1, fmt.Errorf("the routed experts' op %d (%v) touches a state", i, o.Kind)
		}
		for _, v := range o.In {
			switch {
			case made[v], v == share:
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
	for _, o := range g.Ops[r.Hi:] {
		for _, v := range o.In {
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
	if x := g.Values[sum]; x.Elem != ElemF32 || x.Rows != 0 {
		return nil, -1, fmt.Errorf("the routed experts' sum is a %v row of %d rows", x.Elem, x.Rows)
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

// SplitRouted is g's routed experts as a graph of their own, for a device
// running some of a selection's experts while another runs the rest: it
// reads one row, what the experts read (RoutedInputs' in, end to end) then
// a mask over the picks their weights are multiplied by (PickWeights), and
// writes their weighted sum. w is the row's width before the mask, k the
// mask's.
func SplitRouted(g *Graph) (part *Graph, w, k int, err error) {
	in, sum, err := RoutedInputs(g)
	if err != nil {
		return nil, 0, 0, err
	}
	pw := PickWeights(g)
	if pw < 0 {
		return nil, 0, 0, fmt.Errorf("the routed experts weight no pick")
	}
	k = g.Values[pw].Width
	for _, v := range in {
		w += g.Values[v].Width
	}
	part = &Graph{Version: g.Version, Block: g.Block}
	m := remap{g: g, to: part, ids: map[ValueID]ValueID{}}
	row := part.value("split", w+k)
	part.In = []ValueID{row}
	slice := func(name string, off, n int) ValueID {
		s := part.value(name, n)
		part.op(Op{Kind: OpSlice, In: []ValueID{row}, Out: []ValueID{s}, Attr: Attrs{Offset: off, Width: n}})
		return s
	}
	mask := slice("split mask", w, k)
	masked := func() {
		v := part.value(g.Values[pw].Name, k)
		part.op(Op{Kind: OpMap, In: []ValueID{m.id(pw), mask}, Out: []ValueID{v}, Attr: Attrs{Fn: MapMul}})
		m.ids[pw] = v
	}
	off := 0
	for _, v := range in {
		m.ids[v] = slice(g.Values[v].Name, off, g.Values[v].Width)
		off += g.Values[v].Width
		if v == pw {
			masked()
		}
	}
	for i := g.Routed.Lo; i < g.Routed.Hi; i++ {
		m.op(g.Ops[i])
		if slices.Contains(g.Ops[i].Out, pw) {
			masked()
		}
	}
	if _, ok := m.ids[pw]; !ok {
		return nil, 0, 0, fmt.Errorf("the routed experts' pick weights are made outside them")
	}
	part.Out = []ValueID{m.id(sum)}
	return part, w, k, nil
}

// SplitShare names the input SplitAdd adds to a block's graph.
const SplitShare = "split share"

// SplitInput is the input SplitAdd added to g, with the widths of its two
// parts a row: the mask over the picks, then the other device's sum. -1
// where g reads none.
func SplitInput(g *Graph) (in ValueID, k, sum int) {
	if g == nil || len(g.In) == 0 {
		return -1, 0, 0
	}
	in = g.In[len(g.In)-1]
	if g.Values[in].Name != SplitShare {
		return -1, 0, 0
	}
	for _, o := range g.Ops {
		if o.Kind == OpSlice && len(o.In) == 1 && o.In[0] == in {
			if o.Attr.Offset == 0 {
				k = o.Attr.Width
			} else {
				sum = o.Attr.Width
			}
		}
	}
	return in, k, sum
}

// SplitAdd is g as a device runs it with a selection split between it and
// another (SplitRouted): an input of its own, each row's mask over the
// picks then the other's sum of that row's experts, the mask multiplying
// each pick's weight (PickWeights) and the sum added to the routed experts'
// weighted sum before any later op reads it. The device binds a row of
// ones then zeros for a step it runs whole, and for a split one writes 0
// at the picks the other runs and their sum there, each row its own. The
// mask is read where the picks' weights are first read, past the banks.
// The sum enters the rest of the block as the graph states it -- a shared
// expert added to it, a norm over both -- so the split is exact whatever
// follows.
func SplitAdd(g *Graph) (*Graph, error) {
	_, rs, err := RoutedInputs(g)
	if err != nil {
		return nil, err
	}
	pw := PickWeights(g)
	if pw < 0 {
		return nil, fmt.Errorf("the routed experts weight no pick")
	}
	k, sk := g.Values[pw].Width, g.Values[rs].Width
	d := *g
	d.Values = slices.Clip(g.Values)
	add := func(name string, w int) ValueID {
		d.Values = append(d.Values, Value{Name: name, Width: w})
		return ValueID(len(d.Values) - 1)
	}
	share := add(SplitShare, k+sk)
	d.In = append(slices.Clip(g.In), share)
	mask, pm := add(SplitShare+" mask", k), add(g.Values[pw].Name+" masked", k)
	sum, sm := add(SplitShare+" sum", sk), add(g.Values[rs].Name+" shared", sk)
	repl := map[ValueID]ValueID{}
	d.Ops = make([]Op, 0, len(g.Ops)+4)
	for i, o := range g.Ops {
		if i == g.Routed.Lo {
			d.Routed.Lo = len(d.Ops)
		}
		if _, done := repl[pw]; !done && slices.Contains(o.In, pw) {
			d.Ops = append(d.Ops,
				Op{Kind: OpSlice, In: []ValueID{share}, Out: []ValueID{mask}, Attr: Attrs{Offset: 0, Width: k}},
				Op{Kind: OpMap, In: []ValueID{pw, mask}, Out: []ValueID{pm}, Attr: Attrs{Fn: MapMul}})
			repl[pw] = pm
		}
		if slices.ContainsFunc(o.In, func(v ValueID) bool { _, ok := repl[v]; return ok }) {
			o.In = slices.Clone(o.In)
			for j, v := range o.In {
				if r, ok := repl[v]; ok {
					o.In[j] = r
				}
			}
		}
		d.Ops = append(d.Ops, o)
		if i == g.Routed.Hi-1 {
			d.Routed.Hi = len(d.Ops)
			d.Ops = append(d.Ops,
				Op{Kind: OpSlice, In: []ValueID{share}, Out: []ValueID{sum}, Attr: Attrs{Offset: k, Width: sk}},
				Op{Kind: OpMap, In: []ValueID{rs, sum}, Out: []ValueID{sm}, Attr: Attrs{Fn: MapAdd}})
			repl[rs] = sm
		}
	}
	if _, ok := repl[pw]; !ok {
		return nil, fmt.Errorf("the routed experts' pick weights are read by no op")
	}
	return &d, nil
}
