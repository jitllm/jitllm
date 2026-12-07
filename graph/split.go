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

// RoutedInputs is what g's routed experts (g.Routed) read from the ops
// before them, in the order they first read it, and their weighted sum: the
// one value they make that a later op reads. It refuses a region whose sum
// reaches the block's output through anything but additions -- a split of
// the selection between two devices adds each device's share to the
// residual, which only a sum the residual adds keeps exact -- and a region
// reading the block's inputs or a state.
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
	for i := r.Lo; i < r.Hi; i++ {
		o := g.Ops[i]
		if len(o.Reads) != 0 || len(o.Writes) != 0 {
			return nil, -1, fmt.Errorf("the routed experts' op %d (%v) touches a state", i, o.Kind)
		}
		for _, v := range o.In {
			switch {
			case made[v]:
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
	reads := map[ValueID]int{}
	for i, o := range g.Ops {
		for _, v := range o.In {
			reads[v]++
			if i >= r.Hi && made[v] && v != sum {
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
	at := sum
	for i := r.Hi; i < len(g.Ops) && at != g.Out[0]; i++ {
		o := g.Ops[i]
		if !inList(o.In, at) {
			continue
		}
		add := o.Kind == OpAdd || o.Kind == OpMap && o.Attr.Fn == MapAdd
		if reads[at] != 1 || !add || len(o.In) != 2 || len(o.Weight) != 0 ||
			o.In[0] == o.In[1] || g.Values[o.Out[0]].Width != out {
			return nil, -1, fmt.Errorf("the routed experts' sum reaches the residual through op %d (%v), not an addition", i, o.Kind)
		}
		at = o.Out[0]
	}
	if at != g.Out[0] {
		return nil, -1, fmt.Errorf("the routed experts' sum does not reach the residual")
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

// SplitRouted is g's routed experts as a graph of their own that adds them
// to a residual, for a device running some of a selection's experts while
// another runs the rest (RoutedInputs): it reads one row, what the experts
// read (RoutedInputs' in, end to end) then the residual, and writes the
// residual plus their weighted sum. w is the row's width before the
// residual.
func SplitRouted(g *Graph) (part *Graph, w int, err error) {
	in, sum, err := RoutedInputs(g)
	if err != nil {
		return nil, 0, err
	}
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
