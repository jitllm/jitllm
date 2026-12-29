package composer

import (
	"cmp"
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
)

// Split cuts a sum over a loop into contiguous segments, each element's
// segments threads of their own writing partial planes, and a combine that
// sums the planes. The segments double while they stay under Max, the
// threads under four times the device's resident threads (groupThreads, or
// Fill of them where it is set), and the trips divide into Block-wide
// blocks a segment. Where Parts is set the segments
// are instead the most, at most Parts and a power of two, that divide the
// trips and keep the elements' threads within the device's slots: elements
// that fill the device alone -- a vocabulary's rows -- are not split. Where
// Group is set and the elements allow, a row's segments are
// instead one workgroup's (main's GroupSplit), the most segments that
// divide the trips, any count: 32 rows by the segments,
// 128 to 1024 threads, each segment's sum through workgroup memory and the
// row written whole, with no partial planes and no combine. Where Matrix is
// set it cuts only a sum over a weight matrix -- a projection's. A form of a
// capacity whose threads each sum a tile of rows is always cut within a
// workgroup, by the segments one unit of its rows takes (groupSplitRows).
type Split struct {
	Max, Block int
	Parts      int
	// SegmentThreads, where set, is the resident threads this split sizes
	// its segments against in place of the device's own: one figure on every
	// device. No shipped profile states one; only a harness forcing a
	// segment count does (BenchmarkComposedDecode's sweep). It sizes
	// segments and is never a launch's geometry, which is Spread's, from
	// Device.Units.
	SegmentThreads int
	Group, Matrix  bool
	// Fill is the share of the device's resident threads a workgroup split's threads stay under.
	Fill float64
	// Width, where set, forces a workgroup split's threads.
	Width int
	// Floats, where above Max, is the most segments of a workgroup split
	// over a float weight: a word a trip, a router's few rows of float
	// words leave the device idle at Max.
	Floats int
	Kinds  []PrimKind
	// Spread, where set, narrows a workgroup split's workgroups, each
	// holding fewer rows of the same segments, until the launch holds a
	// workgroup for a quarter of the device's units (Device.Units) or the
	// workgroup is Spread threads: a few rows' sum then reads its weights
	// from every multiprocessor and not from the few whose workgroups it
	// made. The sums are the segments' as before.
	Spread int
	// Drop adds every float sum's segments but the last: a gate's violation.
	Drop bool
}

func (Split) Name() string { return "split" }

// noProfileSlots is the resident threads a split sizes against where its
// device states none: a composer formed with no card behind it (a library, a
// test), which carries no profile for the tier to read one from. It is 20 SMs
// x 1536 threads (sm_86's per-SM thread limit, CUDA programming guide), a
// default and no hardware figure. A tier always resolves one
// (devTier.residentThreads; TestEveryCardStatesItsResidency), so no served
// form reaches it.
const noProfileSlots = 30720

// slots is the resident threads the split sizes its segments against: its
// own where a harness forced one, else the device's, else noProfileSlots.
func (s Split) slots(d Device) int { return cmp.Or(s.SegmentThreads, d.Slots, noProfileSlots) }

func (s Split) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	widths := s.siblingWidths(ks, d)
	out, err := eachKernel(s.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) { return s.apply(k, d, widths[k]) })
	for _, k := range out {
		if k.spread {
			k.Passes, k.spread = append(slices.Clone(k.Passes), "spread"), false
		}
	}
	return out, err
}

func (s Split) groupThreads(d Device) int {
	if s.Fill > 0 && d.Slots > 0 {
		return int(s.Fill * float64(d.Slots))
	}
	return 4 * s.slots(d)
}

func (s Split) groupSegments(n *Kernel, d Device) (S, G int, ok bool) {
	if !s.Group || s.Parts > 0 || n.Work || n.Tile > 1 && n.Capacity > 0 || !covers(s.Kinds, n.Kind) || s.Matrix && !readsMatrix(n) {
		return 0, 0, false
	}
	c, _, ok := sums(n)
	if !ok {
		return 0, 0, false
	}
	T, E, limit := n.Loops[c].Trip, n.bandElements(d), s.groupThreads(d)
	most := s.Max
	if s.Floats > most && readsFloats(n) {
		most = s.Floats
		if d.SplitRows > 0 {
			// A band's few rows of float words fill the device only cut as
			// finely as a workgroup holds.
			most = max(most, d.groupMost())
		}
	}
	for g := most; g > 1; g-- {
		if G := groupWidth(g, d); T%g == 0 && E*g < limit && groupFits(n.Elements(), T, g, G) {
			return g, G, true
		}
	}
	return 0, 0, false
}

// spread is G narrowed (Split.Spread) for a launch of n that runs alone and
// would run fewer workgroups than a quarter of d's units: a launch of more
// already reads from most of them. A launch that joins siblings is spread as
// the run (spreadRun), whose launch Siblings reads as one width.
func (s Split) spread(n *Kernel, T, S, G int, d Device) (int, bool) {
	if s.Spread <= 0 || d.Units <= 0 {
		return G, false
	}
	E, G0 := n.Elements(), G
	for G/2 >= max(s.Spread, S) && 4*(E/(G/S)) < d.Units && groupFits(E, T, S, G/2) {
		G /= 2
	}
	return G, G != G0
}

// markSpread flags a kernel whose workgroups the spread narrowed, for Apply to
// name in its passes: a gate counts the launches it reached.
func markSpread(k *Kernel, spread bool) *Kernel {
	k.spread = spread
	return k
}

// spreadRun is the width G of a run of siblings narrowed (Split.Spread)
// while the run's workgroups together are under a quarter of d's units and
// every sibling still takes its own segments at it (segmentsAt): a narrower
// width than a sibling's segments allow would cut its segments, and the
// sums with them.
func (s Split) spreadRun(run []*Kernel, ss []int, G int, d Device) int {
	if s.Spread <= 0 || d.Units <= 0 {
		return G
	}
	wide := func(G int) int {
		w := 0
		for x, k := range run {
			w += k.Elements() * ss[x] / G
		}
		return w
	}
	for G/2 >= s.Spread && 4*wide(G) < d.Units {
		whole := true
		for x, k := range run {
			whole = whole && segmentsAt(k, ss[x], G/2) == ss[x]
		}
		if !whole {
			break
		}
		G /= 2
	}
	return G
}

// groupWidth is the threads of a workgroup split in S segments on d: 32 a
// segment, 128 to the most d's workgroups take.
func groupWidth(S int, d Device) int { return min(max(32*S, 128), d.groupMost()) }

func groupFits(E, T, S, G int) bool { return G%S == 0 && E%(G/S) == 0 && T%S == 0 }

// siblingWidths gives kernels reading one activation the narrowest of their
// workgroups, so Siblings runs them as one launch; a segment keeps eight rows,
// a 32-byte sector. Forms of a capacity whose threads each sum a tile of
// rows (groupSplitRows) join only one another, of one capacity and one row
// tiling of their leading axis, as Siblings runs them.
func (s Split) siblingWidths(ks []*Kernel, d Device) map[*Kernel]int {
	if s.Width > 0 {
		return nil
	}
	segs := func(k *Kernel) (int, int, bool) {
		if s.tilesRows(k) {
			return s.rowSegments(k, d)
		}
		return s.groupSegments(k, d)
	}
	at := func(k *Kernel, S, G int) int {
		if s.tilesRows(k) {
			return rowSegmentsAt(k, S, G, d)
		}
		return segmentsAt(k, S, G)
	}
	alike := func(a, b *Kernel) bool {
		return s.tilesRows(a) == s.tilesRows(b) && a.Capacity == b.Capacity && (!s.tilesRows(a) || a.Space[0] == b.Space[0])
	}
	var out map[*Kernel]int
	for i := 0; i < len(ks); {
		S0, G, ok := segs(ks[i])
		if !ok {
			i++
			continue
		}
		run, ss, between := []*Kernel{ks[i]}, []int{S0}, []*Kernel(nil)
		j := i + 1
		// A kernel after a sibling reading what it writes -- its bias, which
		// Epilogue joins to it -- stands between siblings and not across them.
		for ; j < len(ks); j++ {
			k := ks[j]
			apart := !writesInto(k, ks[i])
			for _, m := range run {
				apart = apart && !writesInto(k, m) && !writesInto(m, k)
			}
			for _, m := range between {
				apart = apart && !writesInto(m, k) && !writesInto(k, m)
			}
			Sj, Gj, ok := segs(k)
			if ok && apart && alike(ks[i], k) && sharesActivation(ks[i], k) {
				run, ss, G = append(run, k), append(ss, Sj), min(G, Gj)
				continue
			}
			if !ok && !sharesActivation(ks[i], k) && slices.ContainsFunc(run, func(m *Kernel) bool { return writesInto(m, k) }) &&
				!slices.ContainsFunc(run, func(m *Kernel) bool { return writesInto(k, m) }) {
				between = append(between, k)
				continue
			}
			break
		}
		fits := len(run) > 1
		for x, S := range ss {
			fits = fits && at(run[x], S, G) > 0
		}
		if fits {
			G = s.spreadRun(run, ss, G, d)
			if out == nil {
				out = map[*Kernel]int{}
			}
			for _, k := range run {
				out[k] = G
			}
		}
		i = j
	}
	return out
}

// segmentsAt is the most segments, at most S, that k's sum takes in
// workgroups of G threads, a segment keeping eight rows; 0 where none does.
func segmentsAt(k *Kernel, S, G int) int {
	c, _, _ := sums(k)
	for ; S > 1; S-- {
		if G >= 8*S && groupFits(k.Elements(), k.Loops[c].Trip, S, G) {
			return S
		}
	}
	return 0
}

func (s Split) apply(n *Kernel, d Device, width int) ([]*Kernel, bool, error) {
	if s.tilesRows(n) {
		if gs, ok := s.groupSplitRows(n, d, width); ok {
			return gs, true, nil
		}
		return nil, false, nil
	}
	c, f, term, st, ok := splittable(n)
	if !ok {
		c, folds, ok := sums(n)
		if !ok || n.Work || !s.Group || s.Parts > 0 || !covers(s.Kinds, n.Kind) || s.Matrix && !readsMatrix(n) {
			return nil, false, nil
		}
		S, G, ok := s.groupSegments(n, d)
		spread := false
		switch {
		case !ok:
			T, E, slots := n.Loops[c].Trip, n.bandElements(d), s.slots(d)
			for S = 1; S < s.Max && E*S < 2*slots && T%(s.Block*S*2) == 0; S *= 2 {
			}
			G = groupWidth(S, d)
		case s.Width > 0:
			G = min(s.Width, d.groupMost())
		case width > 0:
			G = min(width, d.groupMost())
			S = segmentsAt(n, S, G)
		default:
			G, spread = s.spread(n, n.Loops[c].Trip, S, G, d)
		}
		if S < 2 {
			return nil, false, nil
		}
		if k, ok := groupSplitOf(n, c, folds, -1, 0, S, G, s.Drop); ok {
			return []*Kernel{markSpread(k, spread)}, true, nil
		}
		return nil, false, nil
	}
	if n.Work || !covers(s.Kinds, n.Kind) || s.Matrix && !readsMatrix(n) {
		return nil, false, nil
	}
	T, E := n.Loops[c].Trip, n.bandElements(d)
	slots := s.slots(d)
	S := 1
	if s.Parts > 0 {
		S = s.Parts
		for S > 1 && (T%S != 0 || E*S > slots) {
			S /= 2
		}
	}
	if g, G, ok := s.groupSegments(n, d); ok {
		spread := false
		switch {
		case s.Width > 0:
			G = min(s.Width, d.groupMost())
		case width > 0:
			G = min(width, d.groupMost())
			g = segmentsAt(n, g, G)
		default:
			G, spread = s.spread(n, T, g, G, d)
		}
		if k, ok := groupSplit(n, c, f, term, st, g, G, s.Drop); ok {
			return []*Kernel{markSpread(k, spread)}, true, nil
		}
	}
	for s.Parts == 0 && S < s.Max && E*S < 2*slots && T%(s.Block*S*2) == 0 {
		S *= 2
	}
	if S == 1 {
		return nil, false, nil
	}
	if s.Group {
		if g, ok := groupSplit(n, c, f, term, st, S, groupWidth(S, d), s.Drop); ok {
			return []*Kernel{g}, true, nil
		}
	}
	// The planes are named after the kernel cut as well as its output: a
	// combine cut again writes the same output, and planes named after it
	// alone would be the planes it reads.
	out := n.Bufs[n.Stores[st].Buf].Operand
	planes := Operand{Kind: OperandScratch, Name: n.Name + "." + out.Name + ".planes", Of: out.Of}
	at := segmentAxis(n)
	shape := slices.Insert(slices.Clone(n.Space), at, S)
	p := n.clone()
	p.Name = n.Name + ".part"
	p.Space = shape
	for i := range p.Nodes {
		if p.Nodes[i].Op == OpCoord && p.Nodes[i].A >= at {
			p.Nodes[i].A++
		}
	}
	seg := p.add(Node{Op: OpCoord, A: at, Type: ir.U32})
	p.Loops[c].Trip = T / S
	if it := p.iterOf(c); it >= 0 {
		k := p.bin(OpAdd, ir.U32, p.bin(OpMul, ir.U32, seg, p.u32(T/S)), it)
		p.redirect(it, k, k)
	}
	// The planes hold the sum's own type: an integer dot's sum is summed
	// as integers.
	t := n.Nodes[f].Type
	zero := func(k *Kernel) int { return k.add(Node{Op: OpConst, Type: t}) }
	b := p.buf(Buf{Kind: BufOut, Elem: t, Operand: planes, Shape: shape})
	val := f
	if term >= 0 {
		first := p.add(Node{Op: OpLess, Type: ir.Pred, A: seg, B: p.u32(1)})
		val = p.bin(OpAdd, t, f, p.add(Node{Op: OpSelect, Type: t, A: first, B: term, C: zero(p)}))
	}
	ax := slices.Insert(slices.Clone(p.Stores[st].Ax), at, seg)
	p.Stores[st] = Store{Buf: b, Val: val, At: -1, Ax: ax}

	m := &Kernel{Name: n.Name + ".combine", Kind: n.Kind, Space: append([]int(nil), n.Space...), Group: n.Group, Part: n.Part, Apart: n.Apart, Of: n.Of,
		Capacity: n.Capacity}
	coords := make([]int, len(m.Space))
	for i := range coords {
		coords[i] = m.add(Node{Op: OpCoord, A: i, Type: ir.U32})
	}
	in := m.buf(Buf{Kind: BufIn, Elem: t, Operand: planes, Shape: shape})
	ob := m.buf(n.Bufs[n.Stores[st].Buf])
	l := m.loop(kept(S, t, s.Drop), -1)
	it := m.add(Node{Op: OpIter, At: l, Type: ir.U32})
	acc := m.add(Node{Op: OpFold, At: l, Type: t, B: zero(m)})
	x := m.add(Node{Op: OpLoad, Type: t, Buf: in, Ax: slices.Insert(slices.Clone(coords), at, it)})
	m.Nodes[acc].A = m.bin(OpAdd, t, acc, x)
	m.Stores = append(m.Stores, Store{Buf: ob, Val: acc, At: -1, Ax: coords})
	return []*Kernel{p, m}, true, nil
}

// kept is how many of S segments a split of a sum of type t adds: a float
// sum drops its last where drop, an integer one (a count, an offset) none.
func kept(S int, t ir.Type, drop bool) int {
	if drop && t == ir.F32 {
		return S - 1
	}
	return S
}

// segmentAxis is the axis a cut's segments take in a kernel's space: the
// front, or behind the leading axis of a form of a capacity, which stays the
// step's rows for the passes after (CallRows holds a call to the rows of the
// leading axis).
func segmentAxis(n *Kernel) int {
	if n.Capacity > 0 && len(n.Space) > 0 {
		return 1
	}
	return 0
}

// readsFloats says every weight n reads is of float words: its matrix, and
// not only a bias or a norm's weight beside a quantized one.
func readsFloats(n *Kernel) bool {
	float := false
	for _, b := range n.Bufs {
		if b.Kind != BufIn || b.Operand.Kind != OperandWeight {
			continue
		}
		if f := b.Operand.Format; f != jlm.TypeF32 && f != jlm.TypeF16 && f != jlm.TypeBF16 {
			return false
		}
		float = true
	}
	return float
}

// cutElements is the elements a split of n's sums is decided by: its own,
// or where its elements are rows a selection picks (Kernel.Pick), the form's
// over every row, so a picked row's sum is cut as the whole form cuts it and
// is that row's value to the bit.
func (n *Kernel) cutElements() int {
	e := n.Elements()
	if p := n.Pick; p != nil && p.Rows > 0 && e%p.Rows == 0 {
		return e / p.Rows * p.Of
	}
	return e
}

// bandElements is cutElements at the most rows a call of d's band takes
// (Device.SplitRows): a form of a capacity run at a few of its rows has
// their elements to fill the device with, not the capacity's.
func (n *Kernel) bandElements(d Device) int {
	e := n.cutElements()
	if r := d.SplitRows; r > 0 && r < n.Capacity && len(n.Space) > 0 && n.Space[0] > 0 {
		return max(1, e/n.Space[0]*liveUnits(r, n.Space[0], n.Capacity, n.RowsPer))
	}
	return e
}

// bandRows is the rows of k's leading axis a call of d's band reaches: the
// band's (Device.SplitRows) where k is a form of a capacity above them,
// else the axis's.
func bandRows(k *Kernel, d Device) int {
	if r := d.SplitRows; r > 0 && k.Capacity > r && len(k.Space) > 0 {
		return min(k.Space[0], r)
	}
	if len(k.Space) == 0 {
		return 0
	}
	return k.Space[0]
}

// groupSplit is n's sum over loop c in S segments within one workgroup:
// G = 32*S threads (128 to 1024), rpg = G/S elements a workgroup, thread t
// segment t/rpg of element t%rpg, or where a trip reads one element of a
// verbatim weight's row segment t%S of element t/S, its trips s, s+S, ...,
// so adjacent threads read adjacent words; each segment's partial to workgroup
// memory, a barrier, and every thread of an element its segments' sum
// stored at the element. False where the elements do not fill whole
// workgroups, but for several elements fewer than one holds of a lone sum
// reading no weight, a row's heads: one workgroup, a surplus thread
// clamped to the last element.
func groupSplit(n *Kernel, c, f, term, st, S, G int, drop bool) (*Kernel, bool) {
	return groupSplitOf(n, c, []int{f}, term, st, S, G, drop)
}

// groupSplitOf is groupSplit of a value made of several sums over loop c.
func groupSplitOf(n *Kernel, c int, folds []int, term, st, S, G int, drop bool) (*Kernel, bool) {
	E, T := n.Elements(), n.Loops[c].Trip
	few := E > 1 && E < G/S && G%S == 0 && T%S == 0 && len(n.Loops) == 1 && !n.readsWeight()
	if !groupFits(E, T, S, G) && !few {
		return nil, false
	}
	rpg := G / S
	g := n.clone()
	g.Name = n.Name + ".group"
	g.Work, g.Group, g.Space = true, G, []int{max(E/rpg, 1)}
	U := ir.U32
	tid := g.add(Node{Op: OpThread, Type: U})
	seg := g.bin(OpDiv, U, tid, g.u32(rpg))
	rl := g.bin(OpRem, U, tid, g.u32(rpg))
	slot := func(i int) int { return g.bin(OpAdd, U, rl, g.u32(i*rpg)) }
	wide := elementTrips(n)
	if wide {
		seg, rl = g.bin(OpRem, U, tid, g.u32(S)), g.bin(OpDiv, U, tid, g.u32(S))
		slot = func(i int) int { return g.bin(OpAdd, U, g.bin(OpMul, U, rl, g.u32(S)), g.u32(i)) }
	}
	var old []int
	for i, nd := range n.Nodes {
		if nd.Op == OpCoord {
			old = append(old, i)
		}
	}
	e := g.bin(OpAdd, U, g.bin(OpMul, U, g.add(Node{Op: OpCoord, A: 0, Type: U}), g.u32(rpg)), rl)
	if few {
		e = g.bin(OpMin, U, e, g.u32(E-1))
	}
	coords := g.decode(e, n.Space)
	for _, i := range old {
		a := n.Nodes[i].A
		g.redirect(i, coords[a], coords[a])
	}
	g.Loops[c].Trip = T / S
	if it := g.iterOf(c); it >= 0 {
		if wide {
			m := g.bin(OpMul, U, it, g.u32(S))
			g.redirect(it, g.bin(OpAdd, U, m, seg), m)
		} else {
			k := g.bin(OpAdd, U, g.bin(OpMul, U, seg, g.u32(T/S)), it)
			g.redirect(it, k, k)
		}
	}
	f := folds[0]
	t := n.Nodes[f].Type
	val := f
	if term >= 0 {
		first := g.add(Node{Op: OpLess, Type: ir.Pred, A: seg, B: g.u32(1)})
		val = g.bin(OpAdd, t, f, g.add(Node{Op: OpSelect, Type: t, A: first, B: term, C: g.add(Node{Op: OpConst, Type: t})}))
	}
	sh := g.buf(Buf{Kind: BufShared, Elem: t, Size: G * len(folds)})
	final := g.Stores[st]
	at := func(ix, j int) int {
		if j == 0 {
			return ix
		}
		return g.bin(OpAdd, U, ix, g.u32(j*G))
	}
	g.Stores = nil
	total := map[int]int{}
	for j, fj := range folds {
		v := fj
		if j == 0 {
			v = val
		}
		g.Stores = append(g.Stores, Store{Buf: sh, Ix: at(tid, j), Val: v, At: -1})
	}
	g.Stores = append(g.Stores, Store{Barrier: true, At: -1})
	for j, fj := range folds {
		sum := -1
		for i := range kept(S, t, drop) {
			x := g.add(Node{Op: OpLoad, Type: t, Buf: sh, A: at(slot(i), j)})
			if sum < 0 {
				sum = x
				continue
			}
			sum = g.bin(OpAdd, t, sum, x)
		}
		total[fj] = sum
	}
	if len(folds) == 1 {
		final.Val = total[f]
	} else {
		final.Val = copyInto(g, g, final.Val, func(i int, nd Node) (int, bool) {
			v, ok := total[i]
			return v, ok
		})
	}
	g.Stores = append(g.Stores, final)
	return g, true
}

// sums is splittable's loop and sums for a store made of one or more sums.
func sums(n *Kernel) (c int, folds []int, ok bool) {
	if c, f, _, _, ok := splittable(n); ok {
		return c, []int{f}, true
	}
	if len(n.Stores) != 1 || n.Stores[0].At != -1 || !n.storesOwn(n.Stores[0]) {
		return 0, nil, false
	}
	c, ok = -1, true
	seen := map[int]bool{}
	var walk func(i int)
	walk = func(i int) {
		if seen[i] || !ok {
			return
		}
		seen[i] = true
		nd := n.Nodes[i]
		switch {
		case nd.Op == OpFold:
			if c >= 0 && nd.At != c || n.Loops[nd.At].Parent != -1 || !n.sumFold(i) {
				ok = false
				return
			}
			c = nd.At
			folds = append(folds, i)
			return
		case nd.Op == OpIter, (nd.Op == OpLoad || nd.Op == OpTileLoad) && nd.At > 0:
			ok = false
			return
		}
		for a := range n.Reads(&nd) {
			walk(a)
		}
	}
	walk(n.Stores[0].Val)
	if !ok || len(folds) < 2 || len(n.foldsOf(c)) != len(folds) {
		return 0, nil, false
	}
	slices.Sort(folds)
	for _, f := range folds {
		if n.Nodes[f].Type != n.Nodes[folds[0]].Type {
			return 0, nil, false
		}
	}
	return c, folds, true
}

// elementTrips reports whether n reads a weight and every weight it reads
// is verbatim: a trip of its sum reads one element of a row.
func elementTrips(n *Kernel) bool {
	reads := false
	for _, b := range n.Bufs {
		if b.Kind == BufIn && b.Operand.Kind == OperandWeight {
			if !jlm.Verbatim(b.Operand.Format) {
				return false
			}
			reads = true
		}
	}
	return reads
}

// splitShared is the workgroup memory, in words, a split of a tile of rows
// holds its partial sums in: within every device's 48 KiB with room beside.
const splitShared = 8 << 10

// splitWords is splitShared on d, or the words one workgroup of d may
// declare where it states fewer (groupShared).
func splitWords(d Device) int {
	if gs := d.groupShared(); gs > 0 {
		return min(splitShared, gs/4)
	}
	return splitShared
}

// groupSplitRows is groupSplit for a form of a capacity whose threads each
// sum a tile of rows (RowTiles, Kernel.Tile): its stores each a sum over one
// loop. The segments are those one unit of the leading axis alone would
// take -- the unit's elements by S -- so a call of one row runs as many
// threads as a form of one row. A row's sum is cut alike within one BAND and
// not across bands: a band states its rows (Device.SplitRows) and cuts its
// sums for the elements those rows have, so the cut of a band of few rows is
// not the capacity's. A workgroup is S segments of rpg elements of
// one unit: each thread's partials of every row of its tile to workgroup
// memory, a barrier, and then thread (s, e) sums the segments of element e's
// rows s, s+S, ... in order and stores them -- a row past the call's the
// call's last, its sum from that row's partials, so no row's value depends
// on which of the tile's copies of it a driver computed. The launch keeps
// the leading axis (Space: units, then the unit's workgroups), so a call
// holds its rows' units whole (CallRows). Where width is set (siblings
// reading one activation, siblingWidths) a workgroup is width threads, the
// segments the most of S's halvings it takes.
func (s Split) groupSplitRows(n *Kernel, d Device, width int) ([]*Kernel, bool) {
	S, G, ok := s.rowSegments(n, d)
	if !ok {
		return nil, false
	}
	if width > 0 && width < G {
		G = width
		if S = rowSegmentsAt(n, S, G, d); S == 0 {
			return nil, false
		}
	}
	g, ok := splitTile(n, S, G, s.Drop, d)
	if !ok {
		return nil, false
	}
	return []*Kernel{g}, true
}

// tilesRows says the split cuts n as a form of a capacity whose threads
// each sum a tile of rows (groupSplitRows).
func (s Split) tilesRows(n *Kernel) bool {
	return n.Tile > 1 && n.Capacity > 0 && !n.Work && len(n.Space) > 0 && s.tiles(n.Kind) && (!s.Matrix || readsMatrix(n))
}

// rowSegments is the segments and the workgroup's threads groupSplitRows
// cuts n in alone, where it cuts it.
func (s Split) rowSegments(n *Kernel, d Device) (S, G int, ok bool) {
	T, O := n.Tile, max(n.TileOut, 1)
	if !s.tilesRows(n) || len(n.Stores) != T*O || n.TileFirst == 0 || n.TileBase == 0 {
		return 0, 0, false
	}
	c, _, _, ok := rowsSplittable(n)
	if !ok {
		return 0, 0, false
	}
	K, U := n.Loops[c].Trip, n.Space[0]
	E := n.Elements() / U
	S = s.tileSegments(E, K, T*O, O, readsFloats(n), d)
	if S == 1 {
		return 0, 0, false // rows wide enough to fill the device whole
	}
	// A workgroup's segments hold whole elements of one unit: fewer
	// elements than a workgroup's share take a narrower one, in a band of
	// few rows, or a float unit of fewer elements than a subgroup (a few
	// outputs over a long row), down to a thread a segment of one element.
	// Codes read as packed words keep a subgroup's segments.
	G, least := groupWidth(S, d), 32*S
	if d.SplitRows > 0 || E < 32 && readsFloats(n) {
		least = S
	}
	for G > least && E%(G/S) != 0 {
		G /= 2
	}
	return S, G, true
}

// rowSegmentsAt is the most segments, S or a halving of it, that a tile of
// rows of n takes in workgroups of G threads, a segment keeping eight rows;
// 0 where none does.
func rowSegmentsAt(n *Kernel, S, G int, d Device) int {
	c, _, _, ok := rowsSplittable(n)
	if !ok || G*n.Tile*max(n.TileOut, 1) > splitWords(d) {
		return 0
	}
	K, E := n.Loops[c].Trip, n.Elements()/n.Space[0]
	for ; S > 1; S /= 2 {
		if G >= 8*S && G%S == 0 && E%(G/S) == 0 && K%S == 0 {
			return S
		}
	}
	return 0
}

// tileSegments is the segments groupSplitRows cuts a sum of K trips in,
// where one unit of the rows is E elements and a thread sums cells sums of
// outs outputs: doubling while they stay under Max, the unit's threads
// under twice the slots for each output a thread holds (so a thread of
// outs outputs sums a segment outs times shorter, its work and live
// values a trip what one output's are), the trips divide into Block-wide
// blocks a segment, and every thread's partials fit the workgroup memory a
// split holds. In a band of few rows (Device.SplitRows) a sum over float
// words (floats) is cut as groupSegments cuts one: up to Floats segments, a
// word a trip, its threads under the workgroup split's.
func (s Split) tileSegments(E, K, cells, outs int, floats bool, d Device) int {
	most, block, limit := s.Max, s.Block, 2*outs*s.slots(d)
	if floats && d.SplitRows > 0 && s.Floats > most {
		most, block, limit = s.Floats, 1, max(limit, s.groupThreads(d))
	}
	S := 1
	for S < most && E*S < limit && K%(block*S*2) == 0 && groupWidth(S*2, d)*cells <= splitWords(d) {
		S *= 2
	}
	return S
}

// tiles reports whether s cuts a tiled form of a capacity's sum of kind
// kind over a weight (groupSplitRows).
func (s Split) tiles(kind PrimKind) bool {
	return s.Parts == 0 && covers(s.Kinds, kind)
}

// splitTile is n, whose threads each sum a tile of n.Tile rows (one where
// untiled) by n.TileOut outputs, split in S segments within a workgroup of
// G threads (groupSplitRows).
func splitTile(n *Kernel, S, G int, drop bool, d Device) (*Kernel, bool) {
	T, O := n.Tile, max(n.TileOut, 1)
	if len(n.Stores) != T*O || n.TileFirst == 0 || n.TileBase == 0 {
		return nil, false
	}
	c, folds, terms, ok := rowsSplittable(n)
	if !ok {
		return nil, false
	}
	K, U := n.Loops[c].Trip, n.Space[0]
	E := n.Elements() / U
	if S == 1 || G%S != 0 || E%(G/S) != 0 || K%S != 0 || G*T*O > splitWords(d) {
		return nil, false
	}
	rpg := G / S
	first := n.TileFirst - 1
	dep := make([]bool, len(n.Nodes))
	for changed := true; changed; {
		changed = false
		for i := range n.Nodes {
			if dep[i] {
				continue
			}
			d := i == first
			for a := range n.Reads(&n.Nodes[i]) {
				d = d || dep[a]
			}
			if d {
				dep[i], changed = true, true
			}
		}
	}
	g := n.clone()
	if n.TileLast > 0 {
		g.unclampRows(n.TileBase-1, n.TileLast-1, n.TileRows, T)
	}
	g.Name = n.Name + ".group"
	g.Work, g.Group, g.Space = true, G, []int{U, E / rpg}
	g.Tile, g.TileOut, g.TileBase, g.TileLast, g.TileFirst, g.TileRows = 0, 0, 0, 0, 0, 0
	I := ir.U32
	var old []int
	for i, nd := range n.Nodes {
		if nd.Op == OpCoord && nd.A > 0 {
			old = append(old, i)
		}
	}
	tid := g.add(Node{Op: OpThread, Type: I})
	seg := g.bin(OpDiv, I, tid, g.u32(rpg))
	rl := g.bin(OpRem, I, tid, g.u32(rpg))
	e := g.bin(OpAdd, I, g.bin(OpMul, I, g.add(Node{Op: OpCoord, A: 1, Type: I}), g.u32(rpg)), rl)
	coords := g.decode(e, n.Space[1:])
	for _, i := range old {
		a := n.Nodes[i].A - 1
		g.redirect(i, coords[a], coords[a])
	}
	g.Loops[c].Trip = K / S
	if it := g.iterOf(c); it >= 0 {
		k := g.bin(OpAdd, I, g.bin(OpMul, I, seg, g.u32(K/S)), it)
		g.redirect(it, k, k)
	}
	t := n.Nodes[folds[0]].Type
	for _, f := range folds {
		if n.Nodes[f].Type != t {
			return nil, false
		}
	}
	firsts := slices.Clone(g.Stores[(T-1)*O:])
	sh := g.buf(Buf{Kind: BufShared, Elem: t, Size: G * T * O})
	lead := g.add(Node{Op: OpLess, Type: ir.Pred, A: seg, B: g.u32(1)})
	g.Stores = nil
	for j, f := range folds {
		val := f
		if terms[j] >= 0 {
			val = g.bin(OpAdd, t, f, g.add(Node{Op: OpSelect, Type: t, A: lead, B: terms[j], C: g.add(Node{Op: OpConst, Type: t})}))
		}
		g.Stores = append(g.Stores, Store{Buf: sh, Ix: g.bin(OpAdd, I, tid, g.u32(j*G)), Val: val, At: -1})
	}
	g.Stores = append(g.Stores, Store{Barrier: true, At: -1})
	for k := 0; k*S < T; k++ {
		jj := g.bin(OpMin, I, g.bin(OpAdd, I, seg, g.u32(k*S)), g.u32(T-1))
		if n.TileLast > 0 {
			jj = g.bin(OpMin, I, jj, g.bin(OpSub, I, n.TileLast-1, first))
		}
		row := g.bin(OpAdd, I, n.TileBase-1, jj)
		if n.TileLast > 0 {
			row = g.bin(OpMin, I, row, n.TileLast-1)
		}
		leaf := func(i int, _ Node) (int, bool) {
			switch {
			case i == first:
				return row, true
			case i < len(dep) && !dep[i]:
				return i, true
			}
			return 0, false
		}
		for o, st := range firsts {
			at := g.bin(OpAdd, I, g.bin(OpMul, I, g.bin(OpSub, I, g.u32(T-1), jj), g.u32(G*O)), g.bin(OpAdd, I, rl, g.u32(o*G)))
			sum := -1
			for i := range kept(S, t, drop) {
				x := g.add(Node{Op: OpLoad, Type: t, Buf: sh, A: g.bin(OpAdd, I, at, g.u32(i*rpg))})
				if sum < 0 {
					sum = x
					continue
				}
				sum = g.bin(OpAdd, t, sum, x)
			}
			st.Val = sum
			if st.Ax == nil {
				st.Ix = copyInto(g, g, st.Ix, leaf)
			} else {
				ax := make([]int, len(st.Ax))
				for a, x := range st.Ax {
					ax[a] = copyInto(g, g, x, leaf)
				}
				st.Ax = ax
			}
			g.Stores = append(g.Stores, st)
		}
	}
	return g, true
}

// unclampRows reads the rows of a tile past its first at the tile's row
// base plus their place, no longer held to the call's last row last: the
// sums splitTile stores read the partials of no row past the call's, so a
// row past it reads its own row of the capacity's R. Each row's loads are
// then one address and a constant past it (Affine), not an address and a
// clamp a row. Rows stay held where tiles of T rows do not cover R: a last
// tile started T rows before R's end recomputes rows of the tile before,
// and on a SPIR-V card the two workgroups stored two values of a row.
// They stay held too where a row's load is indexed by a value it loads:
// that index past the call's rows is no row's.
func (k *Kernel) unclampRows(base, last, R, T int) {
	if R%T != 0 {
		return
	}
	same := map[int]int{}
	for i, nd := range k.Nodes {
		if nd.Op != OpMin || nd.Type != ir.U32 {
			continue
		}
		row, other := nd.A, nd.B
		if other != last {
			row, other = nd.B, nd.A
		}
		r := k.Nodes[row]
		if other == last && r.Op == OpAdd && (r.A == base && k.Nodes[r.B].Op == OpConst || r.B == base && k.Nodes[r.A].Op == OpConst) {
			same[i] = row
		}
	}
	if len(same) == 0 || k.loadsIndexedByLoads(same) {
		return
	}
	k.redirectMany(same)
}

// loadsIndexedByLoads reports whether a load of k whose index depends on
// one of rows' nodes is indexed by a value a load of such a row reads.
func (k *Kernel) loadsIndexedByLoads(rows map[int]int) bool {
	dep := make([]bool, len(k.Nodes))
	loaded := make([]bool, len(k.Nodes))
	for changed := true; changed; {
		changed = false
		for i := range k.Nodes {
			_, d := rows[i]
			l := false
			for a := range k.Reads(&k.Nodes[i]) {
				d = d || dep[a]
				l = l || loaded[a]
			}
			l = l || d && k.Nodes[i].Op == OpLoad
			if d != dep[i] || l != loaded[i] {
				dep[i], loaded[i], changed = d || dep[i], l || loaded[i], true
			}
		}
	}
	for i := range k.Nodes {
		if k.Nodes[i].Op != OpLoad || !dep[i] {
			continue
		}
		for a := range k.Reads(&k.Nodes[i]) {
			if loaded[a] {
				return true
			}
		}
	}
	return false
}

// rowsSplittable finds each store's sum in a kernel whose stores are each a
// sum over one top-level loop, alone or with a term beside it the loop does
// not change (-1 for none): a tile of rows' sums (RowTiles).
func rowsSplittable(n *Kernel) (c int, folds, terms []int, ok bool) {
	c = -1
	for _, st := range n.Stores {
		if st.At != -1 || st.Barrier || st.Run {
			return 0, nil, nil, false
		}
		f, term := st.Val, -1
		if v := n.Nodes[f]; v.Op == OpAdd {
			switch {
			case n.Nodes[v.A].Op == OpFold:
				f, term = v.A, v.B
			case n.Nodes[v.B].Op == OpFold:
				f, term = v.B, v.A
			}
		}
		nd := n.Nodes[f]
		if nd.Op != OpFold || n.Loops[nd.At].Parent != -1 || c >= 0 && nd.At != c || !n.sumFold(f) ||
			term >= 0 && n.Varies(term, nd.At) || slices.Contains(folds, f) {
			return 0, nil, nil, false
		}
		c = nd.At
		folds, terms = append(folds, f), append(terms, term)
	}
	if c < 0 || len(n.foldsOf(c)) != len(folds) {
		return 0, nil, nil, false
	}
	return c, folds, terms, true
}

// splittable finds the element's sum: a top-level loop with one fold, a sum,
// which the element's one store writes at its own place, alone or with a
// term beside it the loop does not change (-1 for none).
func splittable(n *Kernel) (c, f, term, st int, ok bool) {
	if len(n.Stores) != 1 || n.Stores[0].At != -1 || !n.storesOwn(n.Stores[0]) {
		return 0, 0, 0, 0, false
	}
	f, term = n.Stores[0].Val, -1
	if v := n.Nodes[f]; v.Op == OpAdd {
		switch {
		case n.Nodes[v.A].Op == OpFold:
			f, term = v.A, v.B
		case n.Nodes[v.B].Op == OpFold:
			f, term = v.B, v.A
		}
	}
	nd := n.Nodes[f]
	if nd.Op != OpFold || n.Loops[nd.At].Parent != -1 || len(n.foldsOf(nd.At)) != 1 || !n.sumFold(f) ||
		term >= 0 && n.Varies(term, nd.At) {
		return 0, 0, 0, 0, false
	}
	return nd.At, f, term, 0, true
}

// Blocks runs a sum loop Size trips at a time: each block's trips unrolled
// as one chain from zero, the chain added into the sum once a block.
type Blocks struct {
	Size  int
	Kinds []PrimKind
}

func (Blocks) Name() string { return "blocks" }

func (b Blocks) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(b, ks, d) }

func (b Blocks) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return b.apply(k)
}

func (b Blocks) apply(n *Kernel) ([]*Kernel, bool, error) {
	B := b.Size
	if !covers(b.Kinds, n.Kind) {
		return nil, false, nil
	}
	var r *Kernel
	for c := range n.Loops {
		folds := n.foldsOf(c)
		it := n.iterOf(c)
		if B <= 1 || n.Loops[c].Count > 0 || n.Loops[c].Trip%B != 0 || len(folds) != 1 || it < 0 || !n.sumFold(folds[0]) {
			continue
		}
		if r == nil {
			r = n.clone()
		}
		f := folds[0]
		step := r.Nodes[f].A
		r.Loops[c].Trip /= B
		base := r.bin(OpMul, ir.U32, it, r.u32(B))
		chain := r.f32(0)
		for j := 0; j < B; j++ {
			k := base
			if j > 0 {
				k = r.bin(OpAdd, ir.U32, base, r.u32(j))
			}
			chain = r.copyOf(step, map[int]int{f: chain, it: k})
		}
		r.Nodes[f].A = r.bin(OpAdd, r.Nodes[f].Type, f, chain)
	}
	if r == nil {
		return nil, false, nil
	}
	return []*Kernel{r}, true, nil
}

func covers(kinds []PrimKind, k PrimKind) bool {
	for _, x := range kinds {
		if x == k {
			return true
		}
	}
	return false
}
