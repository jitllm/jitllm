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

// pickSum is how a block's routed experts make their sum of k picks, sk wide:
// one map multiplies each pick's output u (k*sk wide, a pick's after a
// pick's) by the pick's weight pw into the weighted outputs, and the sum
// adds one slice of those a pick.
type pickSum struct {
	mul   int
	u, pw ValueID
	sel   ValueID
	in    []ValueID
	k, sk int
}

// pickSumOf reads how g makes its routed sum, refusing a region that makes
// it otherwise.
func pickSumOf(g *Graph) (ps pickSum, err error) {
	in, sum, err := RoutedInputs(g)
	if err != nil {
		return ps, err
	}
	sel, pw := ExpertSelection(g), PickWeights(g)
	if sel < 0 || pw < 0 {
		return ps, fmt.Errorf("the routed experts weight or select no pick")
	}
	k := g.Values[sel].Width
	if k < 1 || g.Values[pw].Width != k || g.Values[sel].Elem != ElemU32 {
		return ps, fmt.Errorf("the routed experts select %d picks, weigh %d", k, g.Values[pw].Width)
	}
	made := map[ValueID]int{}
	for i := g.Routed.Lo; i < g.Routed.Hi; i++ {
		for _, v := range g.Ops[i].Out {
			made[v] = i
		}
	}
	var leaves []Op
	var walk func(v ValueID) error
	walk = func(v ValueID) error {
		i, ok := made[v]
		if !ok {
			return fmt.Errorf("the routed experts' sum is not made by them")
		}
		switch o := g.Ops[i]; {
		case o.Kind == OpAdd && len(o.In) == 2 && len(o.Out) == 1:
			for _, x := range o.In {
				if err := walk(x); err != nil {
					return err
				}
			}
		case o.Kind == OpSlice && len(o.In) == 1 && len(o.Weight) == 0 && o.Attr.HeadDim == 0:
			leaves = append(leaves, o)
		default:
			return fmt.Errorf("the routed experts' sum is made by a %v, not adds of slices", o.Kind)
		}
		return nil
	}
	if err := walk(sum); err != nil {
		return ps, err
	}
	T, sk := leaves[0].In[0], g.Values[sum].Width
	if len(leaves) != k || g.Values[T].Width != k*sk {
		return ps, fmt.Errorf("the routed experts add %d slices of a row of %d into %d picks of %d", len(leaves), g.Values[T].Width, k, sk)
	}
	at := make([]bool, k)
	for _, o := range leaves {
		j := o.Attr.Offset / max(sk, 1)
		if o.In[0] != T || o.Attr.Width != sk || o.Attr.Offset != j*sk || j >= k || at[j] {
			return ps, fmt.Errorf("the routed experts' slices are not one pick's each of one value")
		}
		at[j] = true
	}
	i := made[T]
	o := g.Ops[i]
	if o.Kind != OpMap || o.Attr.Fn != MapMul || len(o.In) != 2 || len(o.Weight) != 0 || !slices.Contains(o.In, pw) {
		return ps, fmt.Errorf("the routed experts' weighted outputs are made by a %v, not the picks' weights multiplying their outputs", o.Kind)
	}
	u := o.In[0]
	if u == pw {
		u = o.In[1]
	}
	if g.Values[u].Width != k*sk || g.Values[u].Elem != ElemF32 {
		return ps, fmt.Errorf("the routed experts' picks are %d wide, not %d of %d", g.Values[u].Width, k, sk)
	}
	return pickSum{mul: i, u: u, pw: pw, sel: sel, in: in, k: k, sk: sk}, nil
}

// SplitMissed is g's routed experts as a graph of their own that runs one
// pick the router has already made, for a device handing a selection's
// misses to another: it reads one row, what the experts read (RoutedInputs'
// in, end to end, w wide) then the pick's expert as the word the selection
// holds, and writes the pick's output, sk wide, before the pick's weight
// multiplies it: the device that made the selection applies the weights
// (SplitAddPicks). The router is not in it, nor are the weights or the picks
// the other device runs. It refuses a region whose outputs are not
// multiplied by the picks' weights and added as slices of one value, and one
// whose ops over the pick-wide values are not an expert matvec, a map, an
// expression, a head norm, a scale, a clamp, a row table read at the
// selection or the tile of the input they read.
func SplitMissed(g *Graph) (part *Graph, w, sk int, err error) {
	ps, err := pickSumOf(g)
	if err != nil {
		return nil, 0, 0, err
	}
	k, sel, pw, u := ps.k, ps.sel, ps.pw, ps.u
	made := map[ValueID]int{}
	for i := g.Routed.Lo; i < g.Routed.Hi; i++ {
		for _, v := range g.Ops[i].Out {
			made[v] = i
		}
	}
	need := map[int]bool{}
	weighed := false
	var back func(v ValueID)
	back = func(v ValueID) {
		if v == pw {
			weighed = true
		}
		if v == sel || v == pw || inList(ps.in, v) {
			return
		}
		i, ok := made[v]
		if !ok || need[i] {
			return
		}
		need[i] = true
		for _, x := range g.Ops[i].In {
			back(x)
		}
	}
	back(u)
	if weighed {
		return nil, 0, 0, fmt.Errorf("the routed experts' picks read their weights")
	}
	picked := map[ValueID]bool{sel: true}
	for i := g.Routed.Lo; i < g.Routed.Hi; i++ {
		if !need[i] {
			continue
		}
		o := g.Ops[i]
		from := slices.ContainsFunc(o.In, func(v ValueID) bool { return picked[v] })
		switch {
		case o.Kind == OpTile && !from && len(o.In) == 1 && len(o.Out) == 1:
			span := o.Attr.Span
			if span == 0 {
				span = g.Values[o.In[0]].Width
			}
			if g.Values[o.Out[0]].Width != k*span {
				return nil, 0, 0, fmt.Errorf("the routed experts tile a row into %d, not %d picks of it", g.Values[o.Out[0]].Width, k)
			}
		case from && (o.Kind == OpExpertMatVec || o.Kind == OpMap || o.Kind == OpExpr || o.Kind == OpHeadNorm || o.Kind == OpScale || o.Kind == OpClamp || o.Kind == OpEmbed):
		default:
			return nil, 0, 0, fmt.Errorf("the routed experts' %v is not one pick's", o.Kind)
		}
		for _, v := range o.Out {
			if g.Values[v].Width%k != 0 || g.Values[v].Elem != ElemF32 {
				return nil, 0, 0, fmt.Errorf("the routed experts make %s, %d wide, for %d picks", g.Values[v].Name, g.Values[v].Width, k)
			}
			picked[v] = true
		}
	}
	for _, v := range ps.in {
		w += g.Values[v].Width
	}
	part = &Graph{Version: g.Version, Block: g.Block}
	m := remap{g: g, to: part, ids: map[ValueID]ValueID{}}
	row := part.value("split", w+1)
	part.In = []ValueID{row}
	slice := func(name string, off, n int) ValueID {
		s := part.value(name, n)
		part.op(Op{Kind: OpSlice, In: []ValueID{row}, Out: []ValueID{s}, Attr: Attrs{Offset: off, Width: n}})
		return s
	}
	off := 0
	for _, v := range ps.in {
		m.ids[v] = slice(g.Values[v].Name, off, g.Values[v].Width)
		off += g.Values[v].Width
	}
	m.ids[sel] = slice(g.Values[sel].Name, w, 1)
	part.Values[m.ids[sel]].Elem = ElemU32
	for i := g.Routed.Lo; i < g.Routed.Hi; i++ {
		if !need[i] {
			continue
		}
		for _, v := range g.Ops[i].Out {
			if _, done := m.ids[v]; !done {
				x := g.Values[v]
				x.Width /= k
				part.Values = append(part.Values, x)
				m.ids[v] = ValueID(len(part.Values) - 1)
			}
		}
	}
	for i := g.Routed.Lo; i < g.Routed.Hi; i++ {
		if need[i] {
			m.op(g.Ops[i])
		}
	}
	part.Out = []ValueID{m.id(u)}
	return part, w, ps.sk, nil
}

// SplitAddPicks is g as a device runs it with a selection split between it
// and another that runs the picks it does not (SplitMissed): an input of its
// own, each row's mask over the picks -- nonzero where this device runs the
// pick -- then the other device's output for each pick, a pick's after a
// pick's. Each pick's output is this device's where the mask says so and the
// other's where not, before the picks' weights multiply them and the sum
// adds them, so a pick run elsewhere is weighted and summed as it is here.
// The mask is read where the picks' outputs are first weighted, past the
// banks.
func SplitAddPicks(g *Graph) (*Graph, error) {
	ps, err := pickSumOf(g)
	if err != nil {
		return nil, err
	}
	d := *g
	d.Values = slices.Clip(g.Values)
	add := func(name string, w int) ValueID {
		d.Values = append(d.Values, Value{Name: name, Width: w})
		return ValueID(len(d.Values) - 1)
	}
	k, n := ps.k, ps.k*ps.sk
	share := add(SplitShare, k+n)
	d.In = append(slices.Clip(g.In), share)
	mask, host, blend := add(SplitShare+" mask", k), add(SplitShare+" picks", n), add(g.Values[ps.u].Name+" blended", n)
	d.Ops = make([]Op, 0, len(g.Ops)+3)
	for i, o := range g.Ops {
		if i == g.Routed.Lo {
			d.Routed.Lo = len(d.Ops)
		}
		if i == ps.mul {
			d.Ops = append(d.Ops,
				Op{Kind: OpSlice, In: []ValueID{share}, Out: []ValueID{mask}, Attr: Attrs{Offset: 0, Width: k}},
				Op{Kind: OpSlice, In: []ValueID{share}, Out: []ValueID{host}, Attr: Attrs{Offset: k, Width: n}},
				Op{Kind: OpMap, In: []ValueID{mask, ps.u, host}, Out: []ValueID{blend}, Attr: Attrs{Fn: MapWhere}})
			o.In = slices.Clone(o.In)
			for j, v := range o.In {
				if v == ps.u {
					o.In[j] = blend
				}
			}
		}
		d.Ops = append(d.Ops, o)
		if i == g.Routed.Hi-1 {
			d.Routed.Hi = len(d.Ops)
		}
	}
	return &d, nil
}
