package composer

import (
	"math"

	"github.com/jitllm/jitllm/composer/ir"
)

// SplitRange splits a normalized exponential reduction over a range of
// positions -- a maximum over the range, the terms' exp less it, their sum
// and their weighted sum, the latter divided by the former, and what
// computes the terms -- into partitions of each row's live span: the
// range's axis or loop becomes a partition and a position in it, the
// partition's share of the live span rounded up to the range's alignment,
// at most a workgroup's chunk; the live end the partition's. The partitions'
// maxima, sums and weighted sums go into a partial, the weighted sums padded
// to Work.Pad then Work.Copies copies of the maximum and of the sum; the division
// becomes the split's combine, each partition weighted by exp of its
// maximum less the greatest.
type SplitRange struct {
	Work Workgroups
}

func (SplitRange) Name() string { return "splitrange" }

func (s SplitRange) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	var out []*Kernel
	for i := 0; i < len(ks); i++ {
		if used, ns, ok := s.split(ks[i:], d); ok {
			for _, n := range ns {
				n.Passes = append(n.Passes, s.Name())
			}
			out = append(out, ns...)
			i += used - 1
			continue
		}
		out = append(out, ks[i])
	}
	return out, nil
}

// member is a kernel of the split and what the split does with it.
type member struct {
	k          *Kernel
	axis, loop int
	out        Operand
}

func (s SplitRange) split(ch []*Kernel, d Device) (int, []*Kernel, bool) {
	c, ok := rangeChain(ch)
	if !ok {
		return 0, nil, false
	}
	mem, mx, sm, vl, last := c.mem, c.mx, c.sm, c.vl, c.last
	h := *mx.k.Heads
	C := mx.k.Loops[mx.loop].Trip
	g := s.Work.geometry(h, d)
	// A partition's share is rounded up to the positions' alignment, so the
	// chunk is a whole number of them, or a share past it leaves positions
	// counted in the span that no thread computes: at one lane the chunk is
	// only a multiple of the warps.
	l := d.Lanes * g.warps
	for _, m := range mem {
		a := m.k.Positions.Align
		l = l / gcd(l, a) * a
	}
	g.chunk = max(l, g.chunk/l*l)
	S := s.Work.splits(g, h, C, d)
	if S < 1 {
		return 0, nil, false
	}
	run := S > 1 && s.Work.sequential(g, h, d.Slots)
	rows, slots, hp := h.Rows, S, h
	if run {
		slots = 1
	}
	// A band of a step of a sequence a row (Device.SplitRows) takes the
	// partitions its rows fill the device with, where its partial is no
	// larger than the capacity's -- and where its rows are a call's, held to
	// them: a split whose rows a call does not reach (a cross attention's
	// queries, a grid of the step's rows) runs every row at a call of two,
	// past a partial sized for two.
	if r := d.SplitRows; h.Seqs == 0 && r > 0 && r < h.Rows && mx.k.Capacity == h.Rows {
		hs := h
		hs.Rows = r
		if b := s.Work.splits(g, hs, C, d); b > 1 && !s.Work.sequential(g, hs, d.Slots) && r*b <= rows*slots {
			S, run, rows, slots, hp = b, false, r, b, hs
		}
	}
	// Partitions side by side are a step's by its own history (Partitions): a
	// row takes those its live span does, a share each, and the merge
	// combines those; the launch takes the call's history's. Where the merge
	// cannot read a row's span the partitions are the form's.
	var parts Partitions
	pos := mx.k.Positions
	if !run && S > 1 && liveSpans(mem, mx.k) {
		if parts = s.Work.parts(g, hp, C, d); parts.Of(0) != S {
			return 0, nil, false
		}
	}
	J := g.chunk
	D := h.Dim
	stride := s.Work.stride(D)
	no := last.Bufs[last.Stores[0].Buf].Operand
	part := Operand{Kind: OperandScratch, Name: no.Name + ".part", Of: no.Of}
	split := map[Operand]*member{}
	for i := range mem {
		split[mem[i].out] = &mem[i]
	}
	// Partitions one workgroup runs in order leave one partial a row and
	// head, the running one (Running), and take a chunk each: a row whose
	// span the first holds leaves the rest empty.
	var running *RunningSplit
	if run {
		running = &RunningSplit{Part: part, Stride: stride, Copies: s.Work.Copies}
	}
	sp := splitter{S: S, J: J, split: split, chunked: running != nil, parts: parts}
	var ns []*Kernel
	for i := range mem {
		m := &mem[i]
		k, ok := sp.partition(m)
		if !ok {
			return 0, nil, false
		}
		if m == vl {
			st := &k.Stores[0]
			coords := k.coordNodes()
			rh := k.bin(OpAdd, ir.U32, k.bin(OpMul, ir.U32, coords[0], k.u32(h.Query)), coords[1])
			slot := k.bin(OpMul, ir.U32, rh, k.u32(slots))
			if running == nil {
				slot = k.bin(OpAdd, ir.U32, slot, coords[3])
			}
			st.Ax, st.Ix = nil, k.bin(OpAdd, ir.U32, k.bin(OpMul, ir.U32, slot, k.u32(stride)), coords[2])
			st.Buf = k.buf(Buf{Kind: BufOut, Elem: ir.F32, Operand: part, Extent: rows * h.Query * slots * stride})
		}
		k.Running, k.Parts = running, parts
		ns = append(ns, k)
	}
	var live func(*Kernel, []int) int
	if len(parts.Count) > 0 {
		live = func(k *Kernel, coords []int) int {
			leaf := func(i int, nd Node) (int, bool) {
				if nd.Op == OpCoord {
					return coords[nd.A], true
				}
				return 0, false
			}
			_, _, n := sp.live(k, pos.Align, copyInto(k, mx.k, pos.First, leaf), copyInto(k, mx.k, pos.End, leaf))
			return n
		}
	}
	cp, mg := s.copies(h, rows, S, slots, stride, part, mx.out, sm.out), s.merge(last, h, rows, slots, stride, part, vl.out, sm.out, mx.out, live)
	cp.Parts = parts
	cp.Part, cp.Of, mg.Of = last.Part, last.Of, last.Of
	cp.Capacity, mg.Capacity = last.Capacity, last.Capacity
	cp.Running = running
	ns = append(ns, cp, mg)
	return len(mem) + 1, ns, true
}

func hasNode(k *Kernel, op Op) bool {
	for _, nd := range k.Nodes {
		if nd.Op == op {
			return true
		}
	}
	return false
}

// coordNodes is a node for each of k's coordinates.
func (k *Kernel) coordNodes() []int {
	c := make([]int, len(k.Space))
	for i := range c {
		c[i] = k.add(Node{Op: OpCoord, A: i, Type: ir.U32})
	}
	return c
}

type splitter struct {
	S, J  int
	split map[Operand]*member
	// chunked is a split whose partitions are a chunk of positions each
	// rather than a share of the span.
	chunked bool
	// parts, where set, is the partitions a row's live span takes.
	parts Partitions
}

// liveSpans reports whether a split's rows take partitions by their own
// spans: its members' positions share one alignment, and the range's
// bounds read a row's and a head's coordinates and nothing of the range,
// so the merge can read them too.
func liveSpans(mem []member, mx *Kernel) bool {
	pos := mx.Positions
	for _, m := range mem {
		if m.k.Positions.Align != pos.Align {
			return false
		}
	}
	return mx.rowOnly(pos.First) && mx.rowOnly(pos.End)
}

// rowOnly reports whether node i reads no coordinate past a row's and a
// head's and no loop's values.
func (k *Kernel) rowOnly(i int) bool {
	seen := map[int]bool{}
	var walk func(i int) bool
	walk = func(i int) bool {
		if seen[i] {
			return true
		}
		seen[i] = true
		nd := k.Nodes[i]
		switch {
		case nd.Op == OpCoord && nd.A > 1, nd.Op == OpIter, nd.Op == OpFold, nd.Op == OpThread, nd.Op == OpFlat:
			return false
		}
		for a := range k.Reads(&nd) {
			if !walk(a) {
				return false
			}
		}
		return true
	}
	return walk(i)
}

// partition is member m over the partitions: the range's coordinate a
// partition and a position in it, a read of a member's output at the
// position read at the partition's, the live end the partition's.
func (sp splitter) partition(m *member) (*Kernel, bool) {
	U := ir.U32
	k := m.k.clone()
	pos := *m.k.Positions
	k.Positions = &pos
	var key []int
	var part, j int
	if m.axis >= 0 {
		a := m.axis
		k.Space = append(append(append([]int(nil), k.Space[:a]...), sp.S, sp.J), k.Space[a+1:]...)
		for i, nd := range k.Nodes {
			if nd.Op == OpCoord && nd.A == a {
				key = append(key, i)
			}
			if nd.Op == OpCoord && nd.A > a {
				k.Nodes[i].A++
			}
		}
		part = k.add(Node{Op: OpCoord, A: a, Type: U})
		j = k.add(Node{Op: OpCoord, A: a + 1, Type: U})
		pos.Axis = a + 1
	} else {
		k.Space = append(append([]int(nil), k.Space...), sp.S)
		part = k.add(Node{Op: OpCoord, A: len(k.Space) - 1, Type: U})
		k.Loops[m.loop].Trip = sp.J
		it := k.iterOf(m.loop)
		key = []int{it}
		j = k.add(Node{Op: OpIter, At: m.loop, Type: U})
	}
	isKey := func(x int) bool {
		for _, y := range key {
			if x == y {
				return true
			}
		}
		return false
	}
	// The chain's own reads and stores follow the partition.
	for i, nd := range k.Nodes {
		if nd.Op != OpLoad || nd.Ax == nil {
			continue
		}
		q, ok := sp.split[k.Bufs[nd.Buf].Operand]
		if !ok {
			continue
		}
		ax, ok := sp.relayout(q, nd.Ax, isKey, part, j)
		if !ok {
			return nil, false
		}
		k.Nodes[i].Ax = ax
	}
	for b := range k.Bufs {
		if q, ok := sp.split[k.Bufs[b].Operand]; ok {
			k.Bufs[b].Shape = sp.shape(q, k.Bufs[b].Shape)
		}
	}
	if st := &k.Stores[0]; st.Ax != nil {
		ax, ok := sp.relayout(m, st.Ax, isKey, part, j)
		if !ok {
			return nil, false
		}
		st.Ax = ax
	}
	lo, hi, base, live := sp.bounds(k, &pos, part)
	at := k.bin(OpAdd, U, k.bin(OpSub, U, lo, base), j)
	for _, x := range key {
		k.redirect(x, at, at)
	}
	for _, l := range pos.Live {
		k.redirect(l, hi, hi)
	}
	pos.Live = []int{hi}
	pos.Span = k.bin(OpSub, U, hi, lo) + 1
	pos.Part = part + 1
	pos.Parts = live + 1
	return k, true
}

// shape is buffer shape sh of member q's output after the split.
func (sp splitter) shape(q *member, sh []int) []int {
	if q.axis >= 0 {
		a := q.axis
		return append(append(append([]int(nil), sh[:a]...), sp.S, sp.J), sh[a+1:]...)
	}
	return append(append([]int(nil), sh...), sp.S)
}

// relayout is coordinates ax of member q's output after the split: the
// position's coordinate the partition's and the position in it, an output
// the range was reduced away from the partition's appended.
func (sp splitter) relayout(q *member, ax []int, isKey func(int) bool, part, j int) ([]int, bool) {
	if q.axis < 0 {
		return append(append([]int(nil), ax...), part), true
	}
	a := q.axis
	if a >= len(ax) || !isKey(ax[a]) {
		return nil, false
	}
	return append(append(append([]int(nil), ax[:a]...), part, j), ax[a+1:]...), true
}

// bounds is a partition's first position, the first past it, the range's
// aligned start and the partitions the row's span takes: the live span from
// the aligned start, a partition's share of it rounded up to the
// alignment, or where the split is chunked a chunk of it.
func (sp splitter) bounds(k *Kernel, pos *Positions, part int) (lo, hi, base, live int) {
	U, A := ir.U32, pos.Align
	end := pos.End
	base, span, live := sp.live(k, A, pos.First, end)
	share := k.bin(OpDiv, U, k.bin(OpAdd, U, span, k.u32(sp.S-1)), k.u32(sp.S))
	if len(sp.parts.Count) > 0 {
		share = k.bin(OpDiv, U, k.bin(OpAdd, U, span, k.bin(OpSub, U, live, k.u32(1))), live)
	}
	per := k.bin(OpMul, U, k.bin(OpDiv, U, k.bin(OpAdd, U, share, k.u32(A-1)), k.u32(A)), k.u32(A))
	if sp.chunked {
		per = k.u32(sp.J)
	}
	lo = k.bin(OpMin, U, end, k.bin(OpAdd, U, base, k.bin(OpMul, U, part, per)))
	hi = k.bin(OpMin, U, end, k.bin(OpAdd, U, lo, per))
	return lo, hi, base, live
}

// live is a row's range of positions from first to end at alignment A: its
// aligned start, its live span from there and the partitions the span
// takes -- a chunk each where the split is chunked, by the span where it
// states its parts, else every one.
func (sp splitter) live(k *Kernel, A, first, end int) (base, span, n int) {
	U := ir.U32
	base = k.bin(OpMul, U, k.bin(OpDiv, U, first, k.u32(A)), k.u32(A))
	span = k.add(Node{Op: OpSelect, Type: U, A: k.add(Node{Op: OpLess, Type: ir.Pred, A: first, B: end}),
		B: k.bin(OpSub, U, end, base), C: k.u32(0)})
	switch {
	case sp.chunked:
		chunks := k.bin(OpDiv, U, k.bin(OpAdd, U, span, k.u32(sp.J-1)), k.u32(sp.J))
		n = k.bin(OpMin, U, k.bin(OpMax, U, chunks, k.u32(1)), k.u32(sp.S))
	case len(sp.parts.Count) > 0:
		n = k.u32(sp.parts.Count[0])
		for i := 1; i < len(sp.parts.From); i++ {
			n = k.add(Node{Op: OpSelect, Type: U, A: k.add(Node{Op: OpLess, Type: ir.Pred, A: span, B: k.u32(sp.parts.From[i])}),
				B: n, C: k.u32(sp.parts.Count[i])})
		}
	default:
		n = k.u32(sp.S)
	}
	return base, span, n
}

// copies is each partition's maximum and sum into the partial, Copies times
// each: into its own of slots slots a row and head, or where there is one
// slot (Running) the one its workgroup combines from.
func (s SplitRange) copies(h Heads, rows, S, slots, stride int, part, maxes, sums Operand) *Kernel {
	U := ir.U32
	k := &Kernel{Name: "map", Kind: PrimMap, Space: []int{h.Rows, h.Query, S, s.Work.Copies}, Heads: &h}
	c := k.coordNodes()
	k.Positions = &Positions{Axis: -1, Loop: -1, Part: c[2] + 1}
	heads := []int{h.Rows, h.Query, S}
	mb := k.buf(Buf{Kind: BufIn, Elem: ir.F32, Operand: maxes, Shape: heads})
	lb := k.buf(Buf{Kind: BufIn, Elem: ir.F32, Operand: sums, Shape: heads})
	pb := k.buf(Buf{Kind: BufOut, Elem: ir.F32, Operand: part, Extent: rows * h.Query * slots * stride})
	rh := k.bin(OpAdd, U, k.bin(OpMul, U, c[0], k.u32(h.Query)), c[1])
	slot := k.bin(OpMul, U, rh, k.u32(slots))
	if slots == S {
		slot = k.bin(OpAdd, U, slot, c[2])
	}
	at := func(off int) int {
		return k.bin(OpAdd, U, k.bin(OpAdd, U, k.bin(OpMul, U, slot, k.u32(stride)), k.u32(off)), c[3])
	}
	mv := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: mb, Ax: []int{c[0], c[1], c[2]}})
	lv := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: lb, Ax: []int{c[0], c[1], c[2]}})
	k.Stores = []Store{{Buf: pb, Ix: at(stride - 2*s.Work.Copies), Val: mv, At: -1}, {Buf: pb, Ix: at(stride - s.Work.Copies), Val: lv, At: -1}}
	return k
}

// merge is the normalization last with its reads of the weighted sums and
// the sums the split's combine, the partitions weighted by exp of their
// maximum less the greatest, and its reads of the maximum the greatest:
// every one of the S, or where live is set the row's, live(k, coords) of
// them at the normalization's coordinates.
func (s SplitRange) merge(last *Kernel, h Heads, rows, S, stride int, part, values, sums, maxes Operand, live func(*Kernel, []int) int) *Kernel {
	U, F := ir.U32, ir.F32
	// The normalization's own elements a row and head, which a fold into a
	// running partial (foldPasses) writes two more of than a head is wide.
	inner, n := last.Space[len(last.Space)-1], 1
	for _, x := range last.Space {
		n *= x
	}
	k := &Kernel{Name: "map", Kind: PrimMap, Space: []int{n}, Heads: &h, Part: last.Part, Apart: last.Apart}
	e := k.add(Node{Op: OpCoord, A: 0, Type: U})
	rh, d := k.bin(OpDiv, U, e, k.u32(inner)), k.bin(OpRem, U, e, k.u32(inner))
	pb := k.buf(Buf{Kind: BufIn, Elem: F, Operand: part, Extent: rows * h.Query * S * stride})
	at := func(p, off int) int {
		return k.bin(OpAdd, U, k.bin(OpMul, U, k.bin(OpAdd, U, k.bin(OpMul, U, rh, k.u32(S)), p), k.u32(stride)), k.u32(off))
	}
	least := k.f32(math.Float32bits(math.Float32frombits(0xff7fffff)))
	coords := k.decode(e, last.Space)
	var big, L, N int
	if live == nil {
		big = least
		maxv, sumsv := make([]int, S), make([]int, S)
		for p := 0; p < S; p++ {
			maxv[p] = k.load(pb, at(k.u32(p), stride-2*s.Work.Copies))
			sumsv[p] = k.load(pb, at(k.u32(p), stride-s.Work.Copies))
			big = k.bin(OpMax, F, big, maxv[p])
		}
		L, N = k.f32(0), k.f32(0)
		for p := 0; p < S; p++ {
			x := k.un(OpExp, F, k.bin(OpSub, F, maxv[p], big))
			L = k.add(Node{Op: OpFma, Type: F, A: sumsv[p], B: x, C: L})
			num := k.load(pb, k.bin(OpAdd, U, at(k.u32(p), 0), d))
			N = k.add(Node{Op: OpFma, Type: F, A: num, B: x, C: N})
		}
	} else {
		// One pass over the row's partitions, Merge of them a trip, each a
		// load of its own so their latencies overlap: a trip's greatest
		// maximum rescales the sums carried so far once, and the last
		// trip's surplus reads the row's last partition again and weighs
		// it nothing.
		n := live(k, coords)
		u := min(max(s.Work.Merge, 1), S)
		end := k.bin(OpSub, U, n, k.u32(1))
		l := k.loop((S+u-1)/u, -1)
		k.Loops[l].Count, k.Loops[l].Capped = k.bin(OpDiv, U, k.bin(OpAdd, U, n, k.u32(u-1)), k.u32(u))+1, true
		t := k.bin(OpMul, U, k.add(Node{Op: OpIter, At: l, Type: U}), k.u32(u))
		big = k.add(Node{Op: OpFold, At: l, Type: F, B: least})
		L = k.add(Node{Op: OpFold, At: l, Type: F, B: k.f32(0)})
		N = k.add(Node{Op: OpFold, At: l, Type: F, B: k.f32(0)})
		ps, ms := make([]int, u), make([]int, u)
		m := big
		for j := range u {
			ps[j] = k.bin(OpMin, U, k.bin(OpAdd, U, t, k.u32(j)), end)
			ms[j] = k.load(pb, at(ps[j], stride-2*s.Work.Copies))
			m = k.bin(OpMax, F, m, ms[j])
		}
		r := k.un(OpExp, F, k.bin(OpSub, F, big, m))
		lv, nv := k.bin(OpMul, F, L, r), k.bin(OpMul, F, N, r)
		for j, p := range ps {
			in := k.add(Node{Op: OpLess, Type: ir.Pred, A: k.bin(OpAdd, U, t, k.u32(j)), B: n})
			x := k.add(Node{Op: OpSelect, Type: F, A: in, B: k.un(OpExp, F, k.bin(OpSub, F, ms[j], m)), C: k.f32(0)})
			lv = k.add(Node{Op: OpFma, Type: F, A: k.load(pb, at(p, stride-s.Work.Copies)), B: x, C: lv})
			nv = k.add(Node{Op: OpFma, Type: F, A: k.load(pb, k.bin(OpAdd, U, at(p, 0), d)), B: x, C: nv})
		}
		k.Nodes[big].A, k.Nodes[L].A, k.Nodes[N].A = m, lv, nv
	}
	st := last.Stores[0]
	leaf := func(i int, nd Node) (int, bool) {
		switch {
		case nd.Op == OpCoord:
			return coords[nd.A], true
		case nd.Op == OpLoad && last.Bufs[nd.Buf].Operand == sums:
			return L, true
		case nd.Op == OpLoad && last.Bufs[nd.Buf].Operand == values:
			return N, true
		case nd.Op == OpLoad && last.Bufs[nd.Buf].Operand == maxes:
			return big, true
		}
		return 0, false
	}
	v := copyInto(k, last, st.Val, leaf)
	ns := Store{Buf: k.bufLike(last.Bufs[st.Buf]), Val: v, At: -1}
	for _, a := range st.Ax {
		ns.Ax = append(ns.Ax, copyInto(k, last, a, leaf))
	}
	if st.Ax == nil {
		ns.Ix = copyInto(k, last, st.Ix, leaf)
	}
	k.Stores = []Store{ns}
	k.Passes = append([]string(nil), last.Passes...)
	return k
}
