package composer

import (
	"math"

	"github.com/jitllm/jitllm/composer/ir"
)

// Flash forms a normalized exponential reduction over a range of positions
// -- an attention as decomposed: the dots of a row's factor and a
// position's, the scores, their maximum, the exponentials, their sum and
// weighted sum of a second position factor, the division -- whose rows are
// one sequence's (Heads.Seqs), on the device's matrix unit. A workgroup
// takes a tile of the sequence's consecutive rows and one head, a warp each
// Matrix[0] of them, and runs the positions the tile attends in blocks: the
// position factors of a block staged in workgroup memory once for every row
// of the tile, the dots of the block on the matrix unit, each row's scores,
// running maximum, exponentials and running sum by a thread a row, the
// exponentials' products with the second factor on the matrix unit, and the
// weighted sums carried in registers, rescaled by exp of the old maximum
// less the new. No buffer holds a row's scores, and the blocks run to the
// tile's last live position, read from the row descriptors at run time.
//
// The matrix unit multiplies binary16, so the form is taken only where Half
// admits binary16 operands: the row factor, the position factors and the
// second factor rounded, one product a block of dots, and the exponentials
// rounded, one product a block of weighted sums. Remainders stages the
// exponentials' remainders' halves as well, two products a block, so a
// weight carries some 22 bits: rounded to eleven, the weights of
// synth-apertus's near one-hot rows (q/k-normed heads) put its prompt
// 1.3e-4 from the CPU with an argmax flip, 1.2e-7 with the remainders, for
// 10-20% of the kernel's time on sm_70.
//
// A head wide enough that a warp's share of the row factor and of the
// weighted sums would not fit its registers is sliced: S warps take each
// warp's rows, each its S-th of the head's dots and of its weighted sums,
// the dots' partials summed in workgroup memory before the scores, 2S
// threads a row. Where the second factor is the first's rows (a latent
// history, its values its keys'), a block is staged once for both.
//
// Rows, Keys and Shared bound a workgroup's rows, a block's positions and
// the workgroup memory it takes, in bytes; fewer rows or positions are
// taken where the head is too wide for them. A head too wide for half Rows
// within Shared takes the unit's memory where the device states more
// (Device.Shared): two warps a workgroup stage the history for few rows and
// hide no latency.
//
// Split, past 1, deals a tile's blocks over that many workgroups, each its
// share in order: each leaves its weighted sums, maximum and sum in a
// partial, and the normalization becomes the partials' merge (SplitRange's),
// each weighted by exp of its maximum less the greatest. A tile with fewer
// blocks than workgroups leaves the rest's partials empty. 1 splits none.
// 0 forms both ways where the device's waves leave slots idle (flashSplit):
// the form unsplit at a call's history of up to the positions where the
// model prices the split less (crossing), split past them. The model is a
// block's products on a unit (a tile's rows by a block's positions by both
// heads' widths, by the workgroups the unit holds at once) by each
// workgroup's blocks by the waves its grid spans, and the merge's Launch
// and Plane a word its partials move on one unit (written, read, and the
// output written), in the same products. A windowed history
// is not split.
//
// A head whose widths the unit's tiles do not divide is formed at the
// widths rounded up to them (flashWidths): the factors' columns past a
// head's are staged as zeros, so the dots and weighted sums past them are
// zeros too, and only the head's own columns are written.
//
// Scalar forms the same tile on the float units where the matrix unit's
// form is not taken -- a device stating no unit, or a head the unit's form
// does not hold: the row factor and each block's factors staged in
// workgroup memory as float32, each thread a micro-tile of the block's dots
// and of the weighted sums in fused multiply-adds, the exponentials kept in
// float32 (tilesLayout). Its kernel is "tiles" and its pass "tiles".
//
// Slices, past 0, is the warps a warp's rows are sliced over in place of
// flashSlices's pick; a form whose head it does not divide is not formed.
//
// Folded leaves the normalization out of the kernel: the tile's weighted
// sums, maximum and sum go to a partial as a split's do, one partition, and
// the chain's last reads them through the partitions' merge. It is what a
// history read in passes needs (History.Passes) -- every pass's maximum,
// sum and weighted values, for the fold into the running partial -- and the
// merge is the fold itself.
type Flash struct {
	Rows, Keys, Shared int
	Half, Remainders   bool
	Scalar             bool
	Folded             bool
	Split, Slices      int
	Launch, Plane      int
}

func (Flash) Name() string { return "flash" }

func (p Flash) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	if d.warp() != ir.SubgroupLanes || !p.Scalar && (!p.Half || d.Matrix[0] == 0) {
		return ks, nil
	}
	var out []*Kernel
	for i := 0; i < len(ks); i++ {
		if ch, ok := rangeChain(ks[i:]); ok {
			if fs, ok := p.form(ch, d); ok {
				name := p.Name()
				if fs[0].Name == "tiles" {
					name = "tiles"
				}
				for _, k := range fs {
					k.Passes = append(append([]string(nil), ch.last.Passes...), name)
					k.Sweep = ch.last.Sweep
				}
				// The last kernel is what writes the chain's own output: a
				// fused form, or the partitions' merge.
				fs[len(fs)-1].Folds = ch.last.Folds
				out = append(out, fs...)
				i += ch.n - 1
				continue
			}
		}
		out = append(out, ks[i])
	}
	return out, nil
}

// expChain is a normalized exponential reduction over a range of positions
// as decomposed: its members, among them the maximum, the exponentials, the
// sum and the weighted sum, then last, the normalization; n kernels in all.
type expChain struct {
	mem            []member
	mx, wt, sm, vl *member
	last           *Kernel
	n              int
}

// rangeChain is the normalized exponential reduction ch starts with.
func rangeChain(ch []*Kernel) (expChain, bool) {
	var c expChain
	for _, k := range ch {
		p := k.Positions
		if p == nil || k.Heads == nil || len(k.Stores) != 1 || p.Align <= 1 {
			break
		}
		c.mem = append(c.mem, member{k: k, axis: p.Axis, loop: p.Loop, out: k.Bufs[k.Stores[0].Buf].Operand})
	}
	if len(c.mem) == 0 || len(c.mem) == len(ch) {
		return c, false
	}
	c.last = ch[len(c.mem)]
	if c.last.Kind != PrimMap || len(c.last.Loops) != 0 || len(c.last.Stores) != 1 {
		return c, false
	}
	for i := range c.mem {
		m := &c.mem[i]
		if f, ok := m.k.fold(); ok && m.loop >= 0 && m.k.Nodes[m.k.Nodes[f].A].Op == OpMax {
			c.mx = m
		}
	}
	if c.mx == nil {
		return c, false
	}
	for i := range c.mem {
		m := &c.mem[i]
		f, isFold := m.k.fold()
		switch {
		case m.loop < 0 && m.k.reads(c.mx.out) && hasNode(m.k, OpExp):
			c.wt = m
		case c.wt != nil && isFold && m.loop >= 0 && m.k.reads(c.wt.out) && c.last.reads(m.out) && m.k.sumFold(f):
			if len(m.k.Space) == len(c.last.Space) {
				c.vl = m
			} else {
				c.sm = m
			}
		}
	}
	c.n = len(c.mem) + 1
	if c.wt == nil || c.sm == nil || c.vl == nil {
		return c, false
	}
	// The normalization reads the chain's own maximum, sum and weighted
	// sum: a map merging another reduction's partial beside them (an
	// attention over two histories) is not this chain's division.
	for _, nd := range c.last.Nodes {
		if nd.Op != OpLoad {
			continue
		}
		if o := c.last.Bufs[nd.Buf].Operand; o.Kind == OperandScratch && o != c.mx.out && o != c.sm.out && o != c.vl.out {
			return c, false
		}
	}
	return c, true
}

// flashSide is a member's reads at a row, a head and a position: the
// position's node, the node it adds the key's coordinate to, and the key's
// coordinate -- the range's axis or the loop's iteration.
type flashSide struct {
	m               *member
	pos, base       int
	inner           int
	subs            map[Operand]int
	row, head, kpos int
}

// keyOf is member m's position node read as its base plus the key's
// coordinate.
func keyOf(m *member) (pos, base int, ok bool) {
	ps := m.k.Positions
	if len(ps.Pos) != 1 {
		return 0, 0, false
	}
	pos = ps.Pos[0]
	nd := m.k.Nodes[pos]
	if nd.Op != OpAdd {
		return 0, 0, false
	}
	isKey := func(i int) bool {
		x := m.k.Nodes[i]
		return m.axis >= 0 && x.Op == OpCoord && x.A == m.axis || m.loop >= 0 && x.Op == OpIter && x.At == m.loop
	}
	switch {
	case isKey(nd.B):
		return pos, nd.A, true
	case isKey(nd.A):
		return pos, nd.B, true
	}
	return 0, 0, false
}

// at copies node i of side s's member into m at the side's row, head and
// position: coordinate 0 the row, 1 the head, the key's coordinate the
// position less the base the row's descriptor gives, and inner the other
// coordinate or iteration, where the member has one; a load of an operand
// subs names is the node it names.
func (s *flashSide) at(m *Kernel, i int) int {
	k := s.m.k
	var rel int
	plain := func(_ int, nd Node) (int, bool) {
		switch {
		case nd.Op == OpCoord && nd.A == 0:
			return s.row, true
		case nd.Op == OpCoord && nd.A == 1:
			return s.head, true
		}
		return 0, false
	}
	leaf := func(j int, nd Node) (int, bool) {
		if v, ok := plain(j, nd); ok {
			return v, true
		}
		switch {
		case j == s.pos:
			return s.kpos, true
		case s.m.axis >= 0 && nd.Op == OpCoord && nd.A == s.m.axis, s.m.loop >= 0 && nd.Op == OpIter && nd.At == s.m.loop:
			if rel == 0 {
				rel = m.bin(OpSub, ir.U32, s.kpos, copyInto(m, k, s.base, plain)) + 1
			}
			return rel - 1, true
		case nd.Op == OpCoord || nd.Op == OpIter:
			return s.inner, true
		case nd.Op == OpLoad:
			if v, ok := s.subs[k.Bufs[nd.Buf].Operand]; ok {
				return v, true
			}
		}
		return 0, false
	}
	return copyInto(m, k, i, leaf)
}

// products is the two factors of member m's sum of products, its fold's
// start zero.
func products(m *member) (a, b int, ok bool) {
	k := m.k
	f, ok := k.fold()
	if !ok {
		return 0, 0, false
	}
	fd := k.Nodes[f]
	if fd.Type != ir.F32 || k.Nodes[fd.B].Op != OpConst || k.Nodes[fd.B].Imm != 0 {
		return 0, 0, false
	}
	st := k.Nodes[fd.A]
	switch {
	case st.Op == OpFma && st.C == f:
		return st.A, st.B, true
	case st.Op == OpAdd && st.A == f && k.Nodes[st.B].Op == OpMul:
		return k.Nodes[st.B].A, k.Nodes[st.B].B, true
	}
	return 0, 0, false
}

// flashGeom is a workgroup's tile: TR rows, KB positions a block, and its
// workgroup memory's regions in words -- the first the row factor's halves
// before the blocks, then each block's dots and then its weighted sums --
// and the words in all; plOff is the exponentials' remainders past their
// halves.
type flashGeom struct {
	TR, KB, S                                  int
	sq, sv, sp                                 int
	aOff, kOff, vOff, pOff, plOff, sOff, total int
	// ss is a row's stride in the dots' region. L, past 0, is the scalar
	// form's threads a row (tilesLayout), its rows' factor at qOff.
	ss, L, qOff int
	// vt stages the second factor a column a row at stride sv, unless it
	// is the first's rows.
	vt bool
}

// flashLayout is the tile of TR rows, KB positions a block and S warps a
// warp's rows; vik stages the second factor with the first (its rows), vt
// a column a row.
func flashLayout(TR, KB, Dk, Dv, S int, vik, vt, held bool) flashGeom {
	g := flashGeom{TR: TR, KB: KB, S: S, sq: Dk + 4, sv: Dv + 4, sp: KB + 4, ss: KB}
	up := func(n int) int { return (n + 3) / 4 * 4 }
	sums := TR * Dv
	if held {
		sums = 0
	}
	g.kOff = up(max(TR*g.sq/2, S*TR*KB, sums))
	g.vOff = g.kOff + up(KB*g.sq/2)
	g.pOff = g.vOff + up(KB*g.sv/2)
	if vt && !vik {
		g.vt, g.sv = true, KB+4
		g.pOff = g.vOff + up(Dv*g.sv/2)
	}
	if vik {
		g.vOff, g.sv = g.kOff, g.sq
		g.pOff = g.kOff + up(KB*g.sq/2)
	}
	g.plOff = g.pOff + up((TR+1)*g.sp/2)
	g.sOff = g.plOff + up((TR+1)*g.sp/2)
	if held {
		g.sOff = max(g.sOff, up(TR*Dv))
	}
	g.total = g.sOff + 3*(TR+1)
	return g
}

// tilesLayout is the scalar form's tile of TR rows, L threads a row, and
// KB positions a block, Dk and Dv wide, in words of float32: the rows'
// factor (and past the loop their weighted sums), the block's dots, each
// row's exponentials written over its own, the block's position factors
// and second factor (the first's rows where vik), then each row's running
// maximum, sum and factor. Odd strides keep a warp's reads of distinct rows
// on distinct banks.
func tilesLayout(TR, L, KB, Dk, Dv int, vik bool) flashGeom {
	g := flashGeom{TR: TR, KB: KB, S: 1, L: L, sq: Dk + 1, sv: Dv, ss: KB + 1}
	g.aOff = max(TR*g.sq, TR*Dv)
	g.kOff = g.aOff + TR*g.ss
	g.vOff = g.kOff + KB*g.sq
	if vik {
		g.vOff, g.sv = g.kOff, g.sq
	}
	g.pOff = g.aOff
	g.sOff = g.vOff + KB*g.sv
	if vik {
		g.sOff = g.kOff + KB*g.sq
	}
	g.total = g.sOff + 3*(TR+1)
	return g
}

// tilesGroups is the threads a block's dots take a row's positions in (the
// scalar form's micro-tiles stride positions over them), and its weighted
// sums a row's columns.
const tilesGroups = 8

// tilesGeom is the scalar form's layout of R rows of H heads, in groups of
// the heads sharing one of Hk key heads (flashGroup), on d: the most rows
// a workgroup, then the most positions a block, whose workgroup memory
// fits; the threads a row as few as keep a thread's weighted sums within
// 64 registers. A TR of 0 where none fits.
func (p Flash) tilesGeom(R, H, Hk, Dk, Dv int, vik bool, d Device) (flashGeom, int) {
	limit, gs := p.Shared, d.groupShared()
	if gs > 0 {
		limit = min(limit, gs)
	}
	L := 2
	for Dv > 64*L && L < tilesGroups {
		L *= 2
	}
	cg := tilesGroups
	if Dv%cg != 0 {
		cg = 4
	}
	if Dv > 64*L || cg < L || Dv%cg != 0 {
		return flashGeom{}, 0
	}
	G := flashGroup(H, Hk)
	top := 64
	for top > 16 && top/2 >= R*G {
		top /= 2
	}
	for TR := top; TR >= 16; TR /= 2 {
		if TR*L > d.groupMost() || TR%G != 0 {
			continue
		}
		for KB := p.Keys; KB >= max(tilesGroups, 2*L) && KB%4 == 0; KB /= 2 {
			if g := tilesLayout(TR, L, KB, Dk, Dv, vik); 4*g.total <= limit {
				return g, G
			}
		}
	}
	return flashGeom{}, 0
}

func (p Flash) form(c expChain, d Device) ([]*Kernel, bool) {
	tm, tn, tk := d.Matrix[0], d.Matrix[1], d.Matrix[2]
	h := c.mx.k.Heads
	if h == nil || h.Seqs != 1 || len(c.mem) != 6 {
		return nil, false
	}
	var dt, sc *member
	for i := range c.mem {
		if m := &c.mem[i]; m != c.mx && m.loop < 0 && c.mx.k.reads(m.out) {
			sc = m
		}
	}
	if sc == nil {
		return nil, false
	}
	for i := range c.mem {
		if m := &c.mem[i]; m != sc && m.loop < 0 && m.k.Kind == PrimContract && sc.k.reads(m.out) {
			dt = m
		}
	}
	if dt == nil || len(dt.k.Loops) != 1 || len(c.vl.k.Space) != 3 || len(c.last.Space) != 3 {
		return nil, false
	}
	for _, m := range []*member{dt, sc, c.wt, c.vl} {
		if _, _, ok := keyOf(m); !ok {
			return nil, false
		}
	}
	windowed := false
	for _, m := range c.mem {
		for _, b := range m.k.Bufs {
			windowed = windowed || b.Operand == TableWindows.op()
		}
	}
	if dt.k.Nodes[dt.k.Positions.First].Op != OpLoad || windowed && dt.k.Nodes[dt.k.Positions.End].Op != OpLoad {
		return nil, false
	}
	qx, kx, ok := products(dt)
	if !ok {
		return nil, false
	}
	keyed := dt.k.dependsOn(func(nd Node) bool { return nd.Op == OpCoord && nd.A == dt.axis })
	if keyed[qx] {
		qx, kx = kx, qx
	}
	if keyed[qx] || !keyed[kx] {
		return nil, false
	}
	wx, vx, ok := products(c.vl)
	if !ok {
		return nil, false
	}
	weighted := c.vl.k.dependsOn(func(nd Node) bool { return nd.Op == OpLoad && c.vl.k.Bufs[nd.Buf].Operand == c.wt.out })
	if weighted[vx] {
		wx, vx = vx, wx
	}
	if weighted[vx] || !weighted[wx] {
		return nil, false
	}
	for _, m := range []*member{c.mx, c.sm} {
		f, _ := m.k.fold()
		st := m.k.Nodes[m.k.Nodes[f].A]
		term := st.B
		if term == f {
			term = st.A
		}
		if t := m.k.Nodes[term]; t.Op != OpLoad || len(t.Ax) == 0 {
			return nil, false
		}
	}
	R, H, Dk, Dv := h.Rows, h.Query, dt.k.Loops[0].Trip, h.Dim
	if Dk%4 != 0 || Dv%4 != 0 || R < 16 {
		return nil, false
	}
	vik := sameLoad(dt.k, kx, c.vl.k, vx)
	keysAdjacent := lastAxis(dt.k, kx, keyed)
	// A warp takes tm rows, so a row is two threads of the workgroup
	// (rowsPhase) where tm is sixteen.
	var g flashGeom
	G, Kp, Vp := 0, Dk, Dv
	if p.Half && tm == 16 {
		Kp, Vp = flashWidths(Dk, Dv, tk, tn)
		if !vik || Vp <= Kp {
			g, G = p.geom(R, H, h.Key, Dk, Dv, vik, d)
		}
	}
	if g.TR == 0 {
		if !p.Scalar {
			return nil, false
		}
		Kp, Vp = Dk, Dv
		if g, G = p.tilesGeom(R, H, h.Key, Dk, Dv, vik, d); g.TR == 0 {
			return nil, false
		}
	}
	b := flashBuild{c: c, dt: dt, sc: sc, g: g, G: G, Dk: Dk, Dv: Dv, Kp: Kp, Vp: Vp, R: R, H: H, tm: tm, tn: tn, tk: tk, qx: qx, kx: kx, vx: vx,
		tq: map[int]int{}, tr: map[int]int{}, scale: d.ScaleRows, scaleAdd: d.ScaleAdd && !d.ScaleRows, rest: p.Remainders, windowed: windowed, keysAdjacent: keysAdjacent, NC: 1}
	var k *Kernel
	nc, past := p.Split, 0
	if p.Folded {
		// One partition, whatever the split: the whole tile in the kernel,
		// its maximum, sum and weighted values left in a partial that the
		// chain's last reads through the merge.
		nc, past = 1, 0
	} else {
		k = b.kernel()
		if nc == 0 {
			nc = flashSplit(k, d)
			if nc > 1 {
				past = p.crossing(k, g, nc, R*H*Dv, Kp+Vp, d)
			}
		}
		if nc <= 1 || windowed || past < 0 {
			return []*Kernel{k}, true
		}
	}
	whole := k
	b.m, b.tq, b.tr, b.sums = nil, map[int]int{}, map[int]int{}, nil
	b.NC = nc
	no := c.last.Bufs[c.last.Stores[0].Buf].Operand
	b.part = Operand{Kind: OperandScratch, Name: no.Name + ".flashpart", Of: no.Of}
	if g.L > 0 {
		b.part.Name = no.Name + ".tilespart"
	}
	b.stride = flashParts().stride(Dv)
	k = b.kernel()
	hm := *h
	hm.Rows, hm.Query, hm.Dim = R, H, Dv
	mg := SplitRange{Work: flashParts()}.merge(c.last, hm, R, b.NC, b.stride, b.part, c.vl.out, c.sm.out, c.mx.out, nil)
	mg.Of, mg.Capacity = c.last.Of, c.last.Capacity
	if past == 0 {
		return []*Kernel{k, mg}, true
	}
	whole.Keys = Band{Upto: past}
	k.Keys, mg.Keys = Band{Past: past}, Band{Past: past}
	return []*Kernel{whole, k, mg}, true
}

// crossing is the history positions past which the model prices whole's
// blocks dealt over nc workgroups a tile, with the merge of out outputs,
// less than whole's: -1 where it prices the split no less at any history.
// width is a position's products a row, both heads'.
func (p Flash) crossing(whole *Kernel, g flashGeom, nc, out, width int, d Device) int {
	slots, W := flashSlots(whole, d), whole.groups()
	if slots == 0 {
		return -1
	}
	per := slots / d.Units
	// A wave of n workgroups: its count, and the products a unit runs a
	// block of it.
	waves := func(n int) int { return (n + slots - 1) / slots }
	trip := func(n int) int { return min(per, (n+d.Units-1)/d.Units) * g.TR * g.KB * width }
	merge := p.Launch + p.Plane*(2*nc+1)*out/d.Units
	// Each price grows by its waves' products a block, so past the blocks
	// where the split's grows the slower it stays the less.
	a, b := waves(W)*trip(W), waves(W*nc)*trip(W*nc)
	if b >= a*nc {
		return -1
	}
	for blocks := 1; blocks <= 1<<20; blocks++ {
		if b*((blocks+nc-1)/nc)+merge < a*blocks {
			return (blocks - 1) * g.KB
		}
	}
	return -1
}

// flashSplit is the workgroups a tile's blocks are dealt over where the
// form states none: the fewest whose grid fills 95% of the slots its waves
// span, at the workgroups of k a unit holds (their threads, their workgroup
// memory, the most registers a thread of the device addresses). None where
// the launch holds every workgroup at once already (resident) or the
// unsplit grid fills its waves. On a V100 at a 12800-position chunk of 512
// rows: 3 for Llama's 128-wide heads (5121 us to 4475 with the merge; 5
// reads 5040) and 256-wide (6178 to 5415), none for 64-wide, whose unsplit
// grid is one wave of two a unit (2550 against 3138 split).
func flashSplit(k *Kernel, d Device) int {
	if d.Units <= 0 || d.Slots <= 0 || k.Group <= 0 || resident(k, d) > 0 {
		return 1
	}
	slots, W := flashSlots(k, d), k.groups()
	if slots == 0 {
		return 1
	}
	for nc := 1; nc <= 8; nc++ {
		w := W * nc
		if 20*w >= 19*((w+slots-1)/slots*slots) {
			return nc
		}
	}
	return 1
}

// flashSlots is the workgroups of k the device holds at once: those a unit
// holds by their threads, their workgroup memory and their registers, on
// every unit; 0 where a unit holds none. A flash thread takes the most
// registers the device lets one address (ThreadRegs): its grid sets no
// bound. A device stating its registers but not that limit holds an unknown
// number, and none is priced.
func flashSlots(k *Kernel, d Device) int {
	if d.Regs > 0 && d.ThreadRegs <= 0 {
		return 0
	}
	per := d.Slots / d.Units / k.Group
	if sb := sharedBytes(k); d.Shared > 0 && sb > 0 {
		per = min(per, d.Shared/sb)
	}
	if d.Regs > 0 && d.ThreadRegs > 0 {
		per = min(per, d.Regs*(d.Slots/d.Units)/(d.ThreadRegs*k.Group))
	}
	return max(per, 0) * d.Units
}

// flashParts is a split flash's partial: a row and head's weighted sums,
// then its maximum and its sum, a slot each workgroup of the tile.
func flashParts() Workgroups { return Workgroups{Pad: 1, Copies: 1} }

// geom is the layout of a form over R rows of H heads, in groups of the
// heads sharing one of Hk key heads, Dk and Dv wide (vik: the values the
// keys' rows) on d, and the heads a workgroup takes together: a TR of 0
// where none fits the device's workgroup memory.
func (p Flash) geom(R, H, Hk, Dk, Dv int, vik bool, d Device) (flashGeom, int) {
	tm, tn, tk := d.Matrix[0], d.Matrix[1], d.Matrix[2]
	if tk <= 0 || tn <= 0 {
		return flashGeom{}, 0
	}
	Dk, Dv = flashWidths(Dk, Dv, tk, tn)
	limit, gs := p.Shared, d.groupShared()
	if gs > 0 {
		limit = min(limit, gs)
	}
	S := flashSlices(Dk/tk, Dv/tn)
	if p.Slices > 0 {
		if (Dk/tk)%p.Slices != 0 || (Dv/tn)%p.Slices != 0 {
			return flashGeom{}, 0
		}
		S = p.Slices
	}
	G := flashGroup(H, Hk)
	held := d.ScaleRows || d.ScaleAdd
	g := p.layout(R*G, Dk, Dv, limit, tm, tn, tk, S, vik, held)
	if g.TR < p.Rows/2 && gs > limit {
		if w := p.layout(R*G, Dk, Dv, gs, tm, tn, tk, S, vik, held); w.TR > g.TR {
			g = w
		}
	}
	if g.TR%G != 0 {
		g = flashGeom{}
	}
	return g, G
}

// flashWidths is a head's widths dk and dv as the form stages them: rounded
// up to the unit's tile of k and of n.
func flashWidths(dk, dv, tk, tn int) (int, int) {
	return (dk + tk - 1) / tk * tk, (dv + tn - 1) / tn * tn
}

// layout is the flash form of the most rows a workgroup, then the most
// positions a block, whose workgroup memory is at most limit bytes: no more
// rows than R take, at least a tile's, and no more threads than a
// workgroup holds. At those rows and positions the second factor is staged
// a column a row where that fits, its sums held past the loop (held) in the
// regions the loop leaves. Its TR is 0 where none fits.
func (p Flash) layout(R, Dk, Dv, limit, tm, tn, tk, S int, vik, held bool) flashGeom {
	top := p.Rows
	for top/2 >= tm && top/2 >= R {
		top /= 2
	}
	for TR := top; TR >= tm; TR /= 2 {
		if 32*TR*S/tm > 1024 {
			continue
		}
		for KB := p.Keys; KB >= max(tn, tk) && KB%2 == 0; KB /= 2 {
			if TR%tm != 0 || KB%tn != 0 || KB%tk != 0 || KB%(4*S) != 0 {
				continue
			}
			if g := flashLayout(TR, KB, Dk, Dv, S, vik, false, false); 4*g.total > limit {
				continue
			}
			if g := flashLayout(TR, KB, Dk, Dv, S, vik, true, held); 4*g.total <= limit {
				return g
			}
			return flashLayout(TR, KB, Dk, Dv, S, vik, false, false)
		}
	}
	return flashGeom{}
}

// flashRegs is the registers a warp's share of the row factor's tiles
// (four a tile of k) and of its weighted sums' (eight a tile) may take
// before the head is sliced (flashSlices). It is validated, not derived:
// on sm_70's thread of 255 registers BenchmarkComposedFlashArms' slices
// arms find an unsliced share of 96 the fastest and unspilled and one of
// 120 spilling, and no head whose keys and values are one width and can be
// sliced has a share between them, so any bound there picks alike. Fitted at 128- and 256-wide heads,
// checked at 64, 96, 160, 192 and the 576-wide latent.
const flashRegs = 104

// flashSlices is the warps a warp's rows are sliced over at steps tiles of
// k and jv of the weighted sums: the fewest, a power of two dividing both,
// whose share fits flashRegs, else the most that divide both.
func flashSlices(steps, jv int) int {
	S := 1
	for 4*steps/S+8*jv/S > flashRegs && S < 8 && steps%(2*S) == 0 && jv%(2*S) == 0 {
		S *= 2
	}
	return S
}

// sameLoad reports whether node i of a and node j of b read the same
// operand: each a load, or what a load is widened or cut to.
func sameLoad(a *Kernel, i int, b *Kernel, j int) bool {
	oa, ok := loadOperand(a, i)
	if !ok {
		return false
	}
	ob, ok := loadOperand(b, j)
	return ok && oa == ob
}

// lastAxis reports whether the load node i of k reads, through the ops
// loadOperand passes, varies its last coordinate with keyed: true where it
// reads at a flat index.
func lastAxis(k *Kernel, i int, keyed []bool) bool {
	for range 8 {
		nd := k.Nodes[i]
		switch nd.Op {
		case OpLoad:
			return len(nd.Ax) == 0 || keyed[nd.Ax[len(nd.Ax)-1]]
		case OpWidenHalf, OpBitcast, OpAnd, OpShr, OpCvtF32:
			i = nd.A
		default:
			return true
		}
	}
	return true
}

func loadOperand(k *Kernel, i int) (Operand, bool) {
	for range 8 {
		nd := k.Nodes[i]
		switch nd.Op {
		case OpLoad:
			return k.Bufs[nd.Buf].Operand, true
		case OpWidenHalf, OpBitcast, OpAnd, OpShr, OpCvtF32:
			i = nd.A
		default:
			return Operand{}, false
		}
	}
	return Operand{}, false
}

// flashBuild is a Flash kernel as it is built.
type flashBuild struct {
	c            expChain
	dt, sc       *member
	g            flashGeom
	Dk, Dv, R, H int
	// Kp and Vp are the widths staged (flashWidths): the columns from Dk
	// and Dv on hold zeros.
	Kp, Vp int
	// G is the query heads a tile's rows take of one position, sharing a
	// kv head (flashGroup): tile row r is position r/G's head r%G of the
	// workgroup's G.
	G               int
	tm, tn, tk      int
	qx, kx, vx      int
	m               *Kernel
	st, t, hd, last int
	r0, rl, P, k0   int
	first, warpRow  int
	minus, zero     int
	tq, tr          map[int]int
	// slice is the warp's slice of its rows' head (flashGeom.S), -1 where
	// the head is not sliced.
	slice int
	// scale keeps the weighted sums in accumulators (Device.ScaleRows), and
	// scaleAdd keeps them in tiles each block's products are added to
	// (Device.ScaleAdd).
	scale    bool
	scaleAdd bool
	// rest stages the exponentials' remainders, a second product a block
	// (Flash.Remainders).
	rest     bool
	sums     []int
	windowed bool
	// keysAdjacent stages the keys a thread a position, adjacent threads
	// adjacent positions, where the history holds a dimension's positions
	// adjacent (a pool by dimension); otherwise adjacent threads take a
	// position's adjacent words.
	keysAdjacent bool
	own0         int
	// NC is the workgroups a tile's blocks are dealt over (Flash.Split),
	// part their partial, stride a slot's words, and empty, where NC is past
	// 1, whether the workgroup's share holds no block.
	NC, stride int
	part       Operand
	empty      int
}

func (b *flashBuild) side(m *member, row, kpos, inner int, subs map[Operand]int) *flashSide {
	return b.sideAt(m, row, b.head0(), kpos, inner, subs)
}

func (b *flashBuild) sideAt(m *member, row, head, kpos, inner int, subs map[Operand]int) *flashSide {
	pos, base, _ := keyOf(m)
	return &flashSide{m: m, pos: pos, base: base, row: row, head: head, kpos: kpos, inner: inner, subs: subs}
}

// head0 is the workgroup's first query head: every head of its G reads the
// same kv head and the same positions.
func (b *flashBuild) head0() int {
	if b.G == 1 {
		return b.hd
	}
	return b.m.bin(OpMul, ir.U32, b.hd, b.m.u32(b.G))
}

// rowOf is tile row rloc's row of the call, clamped to the last.
func (b *flashBuild) rowOf(rloc int) int {
	U, m := ir.U32, b.m
	if b.G > 1 {
		rloc = m.bin(OpShr, U, rloc, m.u32(log2(b.G)))
	}
	return m.bin(OpMin, U, m.bin(OpAdd, U, b.r0, rloc), b.last)
}

// headOf is tile row rloc's query head.
func (b *flashBuild) headOf(rloc int) int {
	if b.G == 1 {
		return b.hd
	}
	U, m := ir.U32, b.m
	return m.bin(OpAdd, U, b.head0(), m.bin(OpAnd, U, rloc, m.u32(b.G-1)))
}

// flashGroup is the query heads a tile takes of each position: the most,
// a power of two up to eight, that divide the heads sharing a kv head.
func flashGroup(heads, kv int) int {
	if kv <= 0 || heads%kv != 0 {
		return 1
	}
	G := 1
	for (heads/kv)%(2*G) == 0 && 2*G <= 8 {
		G *= 2
	}
	return G
}

// word is two float32 values as the binary16 pair of their roundings.
func (b *flashBuild) word(x0, x1 int) int {
	U, m := ir.U32, b.m
	return m.bin(OpOr, U, m.un(OpHalf, U, x0), m.bin(OpShl, U, m.un(OpHalf, U, x1), m.u32(16)))
}

// remainders is two float32 values' remainders past their binary16 roundings, as
// the binary16 pair of theirs: a value's word and rest sum to it within some
// 22 bits, where its word alone holds 11.
func (b *flashBuild) remainders(x0, x1 int) int {
	U, F, m := ir.U32, ir.F32, b.m
	r := func(x int) int { return m.bin(OpSub, F, x, m.un(OpWidenHalf, F, m.un(OpHalf, U, x))) }
	return b.word(r(x0), r(x1))
}

// store writes v at word ix of the workgroup memory, in loop at.
func (b *flashBuild) store(ix, v, at int) {
	b.m.Stores = append(b.m.Stores, Store{Buf: b.st, Ix: ix, Val: v, At: at})
}

// within is pair dp of a head w wide, staged staged wide, as the pair the
// history is read at, clamped to the head's last, and the predicate that it
// lies past the head (-1 where the staged width is the head's, and no pair
// does).
func (b *flashBuild) within(dp, w, staged int) (int, int) {
	U, m := ir.U32, b.m
	if staged == w {
		return dp, -1
	}
	pad := m.add(Node{Op: OpLess, Type: ir.Pred, A: m.u32(w/2 - 1), B: dp})
	return m.bin(OpMin, U, dp, m.u32(w/2-1)), pad
}

// padded is word w, zero where pad holds: a staged column past the head's.
func (b *flashBuild) padded(pad, w int) int {
	if pad < 0 {
		return w
	}
	return b.m.add(Node{Op: OpSelect, Type: ir.U32, A: pad, B: b.m.u32(0), C: w})
}

// load is the workgroup memory's word ix as type t, read in loop at.
func (b *flashBuild) load(t ir.Type, ix, at int) int {
	return b.m.add(Node{Op: OpLoad, Type: t, Buf: b.st, A: ix, At: at + 1})
}

// split is the thread's u-th of n elements dealt over the workgroup, a
// surplus thread's the last, as its quotient and remainder by d. Where the
// workgroup's width is a multiple of d, or d of it, they are the thread's
// own quotient and remainder, made once, or the thread itself, beside
// constants: what a trip reads is not a pair of registers an element.
func (b *flashBuild) split(u, n, d int) (q, r int) {
	U, m, G := ir.U32, b.m, b.m.Group
	switch {
	case n%G == 0 && G%d == 0:
		if b.tq[d] == 0 {
			b.tq[d], b.tr[d] = m.bin(OpDiv, U, b.t, m.u32(d))+1, m.bin(OpRem, U, b.t, m.u32(d))+1
		}
		return m.bin(OpAdd, U, b.tq[d]-1, m.u32(u*G/d)), b.tr[d] - 1
	case n%G == 0 && d%G == 0:
		return m.u32(u * G / d), m.bin(OpAdd, U, b.t, m.u32(u*G%d))
	}
	w := m.bin(OpAdd, U, b.t, m.u32(u*G))
	if n%G != 0 {
		w = m.bin(OpMin, U, w, m.u32(n-1))
	}
	return m.bin(OpDiv, U, w, m.u32(d)), m.bin(OpRem, U, w, m.u32(d))
}

// sliced is the warp's slice times n, -1 where the head is not sliced.
func (b *flashBuild) sliced(n int) int {
	if b.slice < 0 {
		return -1
	}
	return b.m.bin(OpMul, ir.U32, b.slice, b.m.u32(n))
}

// plus is x plus node y, x itself where y is -1.
func (b *flashBuild) plus(x, y int) int {
	if y < 0 {
		return x
	}
	return b.m.bin(OpAdd, ir.U32, x, y)
}

func log2(n int) int {
	l := 0
	for n > 1 {
		n, l = n/2, l+1
	}
	return l
}

func (b *flashBuild) tile(t ir.TileType, off, stride int, col bool, at int) int {
	imm := int64(2)
	if col {
		imm |= 1
	}
	return b.m.add(Node{Op: OpTileLoad, Type: ir.Void, Buf: b.st, A: off, B: b.m.u32(stride), Imm: imm, At: at + 1, Tile: &t})
}

func (b *flashBuild) kernel() *Kernel {
	U := ir.U32
	g, c := b.g, b.c
	last := c.last
	space := []int{(b.R + g.TR/b.G - 1) / (g.TR / b.G), b.H / b.G}
	if b.NC > 1 {
		space = append(space, b.NC)
	}
	m := &Kernel{Name: "flash", Kind: PrimMatrix, Work: true, Space: space,
		Part: last.Part, Of: last.Of, Apart: last.Apart, Capacity: last.Capacity, RowsHeld: last.Capacity > 0}
	if g.L > 0 {
		m.Name, m.Group = "tiles", g.TR*g.L
	} else {
		m.Group = 32 * g.TR * g.S / b.tm
	}
	b.m = m
	b.st = m.buf(Buf{Kind: BufShared, Elem: U, Size: g.total, Operand: Operand{Kind: OperandScratch, Name: c.vl.out.Name + "." + m.Name}})
	b.t = m.add(Node{Op: OpThread, Type: U})
	b.hd = m.add(Node{Op: OpCoord, A: 1, Type: U})
	b.last = m.u32(b.R - 1)
	if last.Capacity > 0 {
		b.last = m.bin(OpSub, U, m.liveRows(last.Capacity), m.u32(1))
	}
	b.r0 = m.bin(OpMul, U, m.add(Node{Op: OpCoord, A: 0, Type: U}), m.u32(g.TR/b.G))
	b.rl = m.bin(OpMin, U, m.bin(OpAdd, U, b.r0, m.u32(g.TR/b.G-1)), b.last)
	b.minus = m.f32(math.Float32bits(math.Float32frombits(0xff7fffff)))
	b.slice = -1
	if g.S > 1 {
		w := m.bin(OpShr, U, b.t, m.u32(5))
		b.slice = m.bin(OpAnd, U, w, m.u32(g.S-1))
		b.warpRow = m.bin(OpMul, U, m.bin(OpShr, U, w, m.u32(log2(g.S))), m.u32(b.tm))
	} else if g.L == 0 {
		b.warpRow = m.bin(OpMul, U, m.bin(OpShr, U, b.t, m.u32(5)), m.u32(b.tm))
	}

	// The row factor's halves, staged once.
	half := b.Kp / 2
	n := g.TR * half
	if g.L > 0 {
		b.stageRows()
		n = 0
	}
	for u := 0; u < (n+m.Group-1)/m.Group; u++ {
		rloc, dp := b.split(u, n, half)
		s := b.sideAt(b.dt, b.rowOf(rloc), b.headOf(rloc), 0, 0, nil)
		in, pad := b.within(dp, b.Dk, b.Kp)
		q := func(e int) int {
			s.inner = m.bin(OpAdd, U, m.bin(OpMul, U, in, m.u32(2)), m.u32(e))
			return s.at(m, b.qx)
		}
		ix := m.bin(OpAdd, U, m.bin(OpMul, U, rloc, m.u32(g.sq/2)), dp)
		b.store(m.bin(OpAdd, U, ix, m.u32(g.aOff)), b.padded(pad, b.word(q(0), q(1))), -1)
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: -1})

	// The blocks: from the tile's first row's first position to its last
	// row's end.
	ps := b.dt.k.Positions
	first := b.side(b.dt, m.bin(OpMin, ir.U32, b.r0, b.last), 0, 0, nil).at(m, ps.First)
	end := b.side(b.dt, b.rl, 0, 0, nil).at(m, ps.End)
	if b.windowed {
		// The first row's own position, its descriptor's write word.
		r := m.bin(OpMin, ir.U32, b.r0, b.last)
		own := m.Nodes[b.side(b.dt, r, 0, 0, nil).at(m, ps.End)]
		own.A = m.bin(OpAdd, U, m.bin(OpMul, U, r, m.u32(rowWords)), m.u32(rowWrite))
		b.own0 = m.add(own)
	}
	span := m.add(Node{Op: OpSelect, Type: U, A: m.add(Node{Op: OpLess, Type: ir.Pred, A: first, B: end}), B: m.bin(OpSub, U, end, first), C: m.u32(0)})
	blocks := m.bin(OpMax, U, m.bin(OpDiv, U, m.bin(OpAdd, U, span, m.u32(g.KB-1)), m.u32(g.KB)), m.u32(1))
	// A split's workgroup runs its share of the blocks; one whose share is
	// empty runs the tile's last block, and leaves an empty partial.
	trips, from := blocks, m.u32(0)
	if b.NC > 1 {
		c := m.add(Node{Op: OpCoord, A: 2, Type: U})
		per := m.bin(OpDiv, U, m.bin(OpAdd, U, blocks, m.u32(b.NC-1)), m.u32(b.NC))
		lo := m.bin(OpMul, U, c, per)
		b.empty = m.add(Node{Op: OpLess, Type: ir.Pred, A: m.bin(OpSub, U, blocks, m.u32(1)), B: lo})
		trips = m.add(Node{Op: OpSelect, Type: U, A: b.empty, B: m.u32(1), C: m.bin(OpMin, U, per, m.bin(OpSub, U, blocks, lo))})
		from = m.add(Node{Op: OpSelect, Type: U, A: b.empty, B: m.bin(OpSub, U, blocks, m.u32(1)), C: lo})
	}
	P := m.loop(1, -1)
	m.Loops[P].Count, m.Loops[P].Uniform, m.Loops[P].StepsLast = trips+1, true, true
	b.P = P
	kb := m.add(Node{Op: OpIter, At: P, Type: U})
	b.k0 = m.bin(OpAdd, U, first, m.bin(OpMul, U, m.bin(OpAdd, U, from, kb), m.u32(g.KB)))
	b.first = m.add(Node{Op: OpLess, Type: ir.Pred, A: kb, B: m.u32(1)})
	if g.L > 0 {
		b.stageTiles()
		b.dotsTiles()
		b.rowsPhase()
		b.weightedTiles()
	} else {
		b.stageBlock()
		b.dots()
		b.rowsPhase()
		b.weighted()
	}
	b.output()
	// The copies of one read -- a position's page, a row's first position --
	// made once.
	if m.cse(false) {
		m.compact()
	}
	return m
}

// stageBlock stages a block's position factors: the dots' halves a
// position a row, the weighted sum's a column a row (vt: a tile of them
// loads its positions adjacent, as the dots' does, where a position a row
// takes a load an element), the last row's descriptor addressing the
// history.
func (b *flashBuild) stageBlock() {
	U, m, g := ir.U32, b.m, b.g
	if b.scale || b.scaleAdd {
		// The trip before multiplied its block after its last barrier.
		m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
	}
	half := b.Kp / 2
	n := g.KB * half
	pair, paired := halfWord(b.dt, b.kx)
	for u := 0; u < (n+m.Group-1)/m.Group; u++ {
		dp, key := b.split(u, n, g.KB)
		if !b.keysAdjacent {
			key, dp = b.split(u, n, half)
		}
		kp := m.bin(OpAdd, U, b.k0, key)
		s := b.side(b.dt, b.stageRow(kp), kp, 0, nil)
		in, pad := b.within(dp, b.Dk, b.Kp)
		k := func(e int) int {
			s.inner = m.bin(OpAdd, U, m.bin(OpMul, U, in, m.u32(2)), m.u32(e))
			return s.at(m, b.kx)
		}
		var w int
		if paired {
			s.inner = m.bin(OpMul, U, in, m.u32(2))
			w = s.at(m, pair)
		} else {
			w = b.word(k(0), k(1))
		}
		ix := m.bin(OpAdd, U, m.bin(OpMul, U, key, m.u32(g.sq/2)), dp)
		b.store(m.bin(OpAdd, U, ix, m.u32(g.kOff)), b.padded(pad, w), b.P)
	}
	vhalf := b.Vp / 2
	n = g.KB * vhalf
	if g.vOff == g.kOff {
		n = 0
	}
	if g.vt {
		n /= 2
	}
	vpair, vpaired := halfWord(b.c.vl, b.vx)
	for u := 0; u < (n+m.Group-1)/m.Group; u++ {
		key, dp := b.split(u, n, vhalf)
		if g.vt {
			key = m.bin(OpMul, U, key, m.u32(2))
		}
		in, pad := b.within(dp, b.Dv, b.Vp)
		v := func(key, e int) int {
			kp := m.bin(OpAdd, U, b.k0, key)
			s := b.side(b.c.vl, b.stageRow(kp), kp, 0, nil)
			s.inner = m.bin(OpAdd, U, m.bin(OpMul, U, in, m.u32(2)), m.u32(e))
			return s.at(m, b.vx)
		}
		// A position's pair of columns as the word the history holds them in.
		pairOf := func(key int) int {
			kp := m.bin(OpAdd, U, b.k0, key)
			s := b.side(b.c.vl, b.stageRow(kp), kp, 0, nil)
			s.inner = m.bin(OpMul, U, in, m.u32(2))
			return s.at(m, vpair)
		}
		if !g.vt {
			w := 0
			if vpaired {
				w = pairOf(key)
			} else {
				w = b.word(v(key, 0), v(key, 1))
			}
			ix := m.bin(OpAdd, U, m.bin(OpMul, U, key, m.u32(g.sv/2)), dp)
			b.store(m.bin(OpAdd, U, ix, m.u32(g.vOff)), b.padded(pad, w), b.P)
			continue
		}
		key1 := m.bin(OpAdd, U, key, m.u32(1))
		var cols [2]int
		if vpaired {
			// Column 2dp is the two positions' low halves, 2dp+1 their high.
			w0, w1 := pairOf(key), pairOf(key1)
			cols[0] = m.bin(OpOr, U, m.bin(OpAnd, U, w0, m.u32(0xffff)), m.bin(OpShl, U, w1, m.u32(16)))
			cols[1] = m.bin(OpOr, U, m.bin(OpShr, U, w0, m.u32(16)), m.bin(OpAnd, U, w1, m.u32(0xffff0000)))
		} else {
			cols = [2]int{b.word(v(key, 0), v(key1, 0)), b.word(v(key, 1), v(key1, 1))}
		}
		for e := range 2 {
			col := m.bin(OpAdd, U, m.bin(OpMul, U, dp, m.u32(2)), m.u32(e))
			ix := m.bin(OpAdd, U, m.bin(OpMul, U, col, m.u32(g.sv/2)), m.bin(OpShr, U, key, m.u32(1)))
			b.store(m.bin(OpAdd, U, ix, m.u32(g.vOff)), b.padded(pad, cols[e]), b.P)
		}
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
}

// halfWord is the word node x of member mb widens its binary16 element
// from: x the half (d&1)<<4 of the word d>>1 of a row of pairs, d the inner
// coordinate past an even base, read nowhere else. The elements 2i and
// 2i+1 are then the low and high halves of the word at inner 2i, which is
// staged as it is: one load a word and no conversion, where widening each
// half and rounding it back read the word twice.
func halfWord(mb *member, x int) (int, bool) {
	k := mb.k
	is := func(i int, v int64) bool { return k.Nodes[i].Op == OpConst && k.Nodes[i].Imm == v }
	// The inner coordinate as flashSide.at reads it.
	inner := func(i int) bool {
		nd := k.Nodes[i]
		switch {
		case nd.Op == OpCoord && (nd.A == 0 || nd.A == 1 || mb.axis >= 0 && nd.A == mb.axis), nd.Op == OpIter && mb.loop >= 0 && nd.At == mb.loop:
			return false
		}
		return nd.Op == OpCoord || nd.Op == OpIter
	}
	even := func(i int) bool {
		nd := k.Nodes[i]
		switch nd.Op {
		case OpConst:
			return nd.Imm%2 == 0
		case OpMul:
			return k.Nodes[nd.A].Op == OpConst && k.Nodes[nd.A].Imm%2 == 0 || k.Nodes[nd.B].Op == OpConst && k.Nodes[nd.B].Imm%2 == 0
		case OpShl:
			return k.Nodes[nd.B].Op == OpConst && k.Nodes[nd.B].Imm >= 1
		}
		return false
	}
	wh := k.Nodes[x]
	if wh.Op != OpWidenHalf {
		return 0, false
	}
	sh := k.Nodes[wh.A]
	if sh.Op != OpShr || k.Nodes[sh.A].Op != OpLoad || k.Bufs[k.Nodes[sh.A].Buf].Half || k.Bufs[k.Nodes[sh.A].Buf].Elem != ir.U32 {
		return 0, false
	}
	s := k.Nodes[sh.B]
	if s.Op != OpShl || !is(s.B, 4) || k.Nodes[s.A].Op != OpAnd || !is(k.Nodes[s.A].B, 1) {
		return 0, false
	}
	d := k.Nodes[s.A].A
	if dn := k.Nodes[d]; !inner(d) && !(dn.Op == OpAdd && (inner(dn.A) && even(dn.B) || inner(dn.B) && even(dn.A))) {
		return 0, false
	}
	ok := true
	seen := map[int]bool{}
	var walk func(i int)
	walk = func(i int) {
		if seen[i] || !ok {
			return
		}
		seen[i] = true
		nd := k.Nodes[i]
		if inner(i) {
			ok = false
			return
		}
		for _, a := range k.args(i, new([3]int)) {
			if a == d {
				if nd.Op != OpShr || nd.A != d || !is(nd.B, 1) {
					ok = false
				}
				continue
			}
			walk(a)
		}
	}
	walk(sh.A)
	return sh.A, ok
}

// stageRow is the row whose descriptor addresses position kpos: the
// tile's last, or in a windowed chain the row at position kpos, the first
// row for a position before it and the last past it. Not the row whose
// range ends at kpos: a bidirectional run's rows all end at the run's end.
func (b *flashBuild) stageRow(kpos int) int {
	if !b.windowed {
		return b.rl
	}
	U, m := ir.U32, b.m
	own := b.own0
	past := m.add(Node{Op: OpSelect, Type: U, A: m.add(Node{Op: OpLess, Type: ir.Pred, A: own, B: kpos}), B: m.bin(OpSub, U, kpos, own), C: m.u32(0)})
	return m.bin(OpMin, U, m.bin(OpAdd, U, b.r0, m.bin(OpMin, U, past, m.u32(b.g.TR/b.G-1))), b.last)
}

// dots is a warp's rows' dots with the block's positions, on the matrix
// unit, into the first region.
func (b *flashBuild) dots() {
	U, m, g := ir.U32, b.m, b.g
	aT := ir.TileType{Rows: b.tm, Cols: b.tk, Elem: ir.TileF16, Use: ir.TileA}
	bT := ir.TileType{Rows: b.tk, Cols: b.tn, Elem: ir.TileF16, Use: ir.TileB}
	cT := ir.TileType{Rows: b.tm, Cols: b.tn, Elem: ir.TileF32, Use: ir.TileAcc}
	b.zero = m.add(Node{Op: OpTileSplat, Type: ir.Void, A: m.f32(0), Tile: &cT})
	at := func(base, scale, off int) int {
		return m.bin(OpAdd, U, m.bin(OpMul, U, base, m.u32(scale)), m.u32(off))
	}
	steps := b.Kp / b.tk / g.S
	ks := b.sliced(steps * b.tk)
	qh := make([]int, steps)
	for s := range steps {
		qh[s] = b.tile(aT, b.plus(at(b.warpRow, g.sq, 2*g.aOff+s*b.tk), ks), g.sq, false, -1)
	}
	part := b.sliced(g.TR * g.KB)
	for j := 0; j < g.KB/b.tn; j++ {
		acc := b.zero
		for s := range steps {
			off := 2*g.kOff + j*b.tn*g.sq + s*b.tk
			kh := b.tile(bT, b.plus(m.u32(off), ks), g.sq, true, b.P)
			acc = m.add(Node{Op: OpTileMMA, Type: ir.Void, A: qh[s], B: kh, C: acc, Tile: &cT})
		}
		m.Stores = append(m.Stores, Store{Buf: b.st, Ix: b.plus(at(b.warpRow, g.KB, g.aOff+j*b.tn), part), Val: acc, At: b.P, Tile: true, Stride: m.u32(g.KB)})
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
}

// rowsPhase is two threads a row of the tile, adjacent lanes, each half
// the block's positions: the row's scores, the running maximum, the
// exponentials -- their binary16 roundings staged for the weighted sums --
// the running sum, and the factor the weighted sums so far are rescaled
// by, the pair's halves combined by a shuffle. The even lane writes the
// row's running values, the odd one a slot of its own.
func (b *flashBuild) rowsPhase() {
	U, F, m, g := ir.U32, ir.F32, b.m, b.g
	L := m.Group / g.TR
	half := m.bin(OpAnd, U, b.t, m.u32(L-1))
	tr := m.bin(OpShr, U, b.t, m.u32(log2(L)))
	slot := m.add(Node{Op: OpSelect, Type: U, A: m.add(Node{Op: OpLess, Type: ir.Pred, A: half, B: m.u32(1)}), B: tr, C: m.u32(g.TR)})
	row, head := b.rowOf(tr), b.headOf(tr)
	mOff, lOff, aOff := g.sOff, g.sOff+g.TR+1, g.sOff+2*(g.TR+1)
	at := func(x, off int) int { return m.bin(OpAdd, U, x, m.u32(off)) }
	mOld := m.add(Node{Op: OpSelect, Type: F, A: b.first, B: b.minus, C: b.load(F, at(tr, mOff), b.P)})
	lOld := m.add(Node{Op: OpSelect, Type: F, A: b.first, B: m.f32(0), C: b.load(F, at(tr, lOff), b.P)})
	n := g.KB / L
	j0 := m.bin(OpMul, U, half, m.u32(n))
	scores, kpos, ixs := make([]int, n), make([]int, n), make([]int, n)
	mx := b.minus
	for i := range n {
		j := at(j0, i)
		kpos[i] = m.bin(OpAdd, U, b.k0, j)
		ix := m.bin(OpAdd, U, m.bin(OpMul, U, tr, m.u32(g.ss)), at(j, g.aOff))
		ixs[i] = ix
		sv := b.load(F, ix, b.P)
		for p := 1; p < g.S; p++ {
			sv = m.bin(OpAdd, F, sv, b.load(F, at(ix, p*g.TR*g.KB), b.P))
		}
		scores[i] = b.sideAt(b.sc, row, head, kpos[i], 0, map[Operand]int{b.dt.out: sv}).at(m, b.sc.k.Stores[0].Val)
		mx = m.bin(OpMax, F, mx, scores[i])
	}
	for x := 1; x < L; x *= 2 {
		mx = m.bin(OpMax, F, mx, m.add(Node{Op: OpShuffle, Type: F, A: mx, Imm: int64(x)}))
	}
	mNew := m.bin(OpMax, F, mOld, mx)
	sum := m.f32(0)
	pw := m.bin(OpAdd, U, m.bin(OpMul, U, tr, m.u32(g.sp/2)), m.bin(OpMul, U, half, m.u32(n/2)))
	for i := 0; i < n; i += 2 {
		var pe [2]int
		for e := range pe {
			pe[e] = b.sideAt(b.c.wt, row, head, kpos[i+e], 0, map[Operand]int{b.sc.out: scores[i+e], b.c.mx.out: mNew}).at(m, b.c.wt.k.Stores[0].Val)
			w := pe[e]
			if !b.rest && g.L == 0 {
				// The row's sum is of the weights the products take, so the
				// normalized weights sum to one.
				w = m.un(OpWidenHalf, F, m.un(OpHalf, U, w))
			}
			sum = m.bin(OpAdd, F, sum, w)
		}
		if g.L > 0 {
			// Over the row's own dots: each thread reads only its own.
			b.store(ixs[i], pe[0], b.P)
			b.store(ixs[i+1], pe[1], b.P)
			continue
		}
		b.store(at(pw, g.pOff+i/2), b.word(pe[0], pe[1]), b.P)
		if b.rest {
			b.store(at(pw, g.plOff+i/2), b.remainders(pe[0], pe[1]), b.P)
		}
	}
	for x := 1; x < L; x *= 2 {
		sum = m.bin(OpAdd, F, sum, m.add(Node{Op: OpShuffle, Type: F, A: sum, Imm: int64(x)}))
	}
	alpha := m.un(OpExp, F, m.bin(OpSub, F, mOld, mNew))
	b.store(at(slot, mOff), mNew, b.P)
	b.store(at(slot, lOff), m.add(Node{Op: OpFma, Type: F, A: lOld, B: alpha, C: sum}), b.P)
	b.store(at(slot, aOff), alpha, b.P)
	m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
}

// weighted is a warp's rows' exponentials times the block's second
// factor, on the matrix unit, into the first region, and each thread's
// share of the tile's weighted sums carried in registers: rescaled, and
// the block's added.
func (b *flashBuild) weighted() {
	U, F, m, g := ir.U32, ir.F32, b.m, b.g
	aT := ir.TileType{Rows: b.tm, Cols: b.tk, Elem: ir.TileF16, Use: ir.TileA}
	bT := ir.TileType{Rows: b.tk, Cols: b.tn, Elem: ir.TileF16, Use: ir.TileB}
	cT := ir.TileType{Rows: b.tm, Cols: b.tn, Elem: ir.TileF32, Use: ir.TileAcc}
	at := func(base, scale, off int) int {
		return m.bin(OpAdd, U, m.bin(OpMul, U, base, m.u32(scale)), m.u32(off))
	}
	steps := g.KB / b.tk
	ph, pl := make([]int, steps), make([]int, steps)
	for s := range steps {
		ph[s] = b.tile(aT, at(b.warpRow, g.sp, 2*g.pOff+s*b.tk), g.sp, false, b.P)
		if b.rest {
			pl[s] = b.tile(aT, at(b.warpRow, g.sp, 2*g.plOff+s*b.tk), g.sp, false, b.P)
		}
	}
	// A block's products: the exponentials' halves by the second factor,
	// then, with the remainders, their remainders' halves by it.
	js := b.sliced(b.Vp / g.S)
	jt := b.sliced(b.Vp / g.S * g.sv)
	jv := b.Vp / b.tn / g.S
	products := func(acc, s, j int) int {
		var v int
		if g.vt {
			v = b.tile(bT, b.plus(m.u32(2*g.vOff+j*b.tn*g.sv+s*b.tk), jt), g.sv, true, b.P)
		} else {
			v = b.tile(bT, b.plus(m.u32(2*g.vOff+s*b.tk*g.sv+j*b.tn), js), g.sv, false, b.P)
		}
		acc = m.add(Node{Op: OpTileMMA, Type: ir.Void, A: ph[s], B: v, C: acc, Tile: &cT})
		if !b.rest {
			return acc
		}
		return m.add(Node{Op: OpTileMMA, Type: ir.Void, A: pl[s], B: v, C: acc, Tile: &cT})
	}
	if b.scale || b.scaleAdd {
		alpha := m.bin(OpAdd, U, b.warpRow, m.u32(g.sOff+2*(g.TR+1)))
		var sums []int
		for j := 0; j < jv; j++ {
			f := m.add(Node{Op: OpFold, Type: ir.Void, At: b.P, B: b.zero, Tile: &cT})
			var acc int
			if b.scale {
				acc = m.add(Node{Op: OpTileScale, Type: ir.Void, A: f, B: alpha, Buf: b.st, Tile: &cT})
				for s := range steps {
					acc = products(acc, s, j)
				}
			} else {
				blk := b.zero
				for s := range steps {
					blk = products(blk, s, j)
				}
				acc = m.add(Node{Op: OpTileScaleAdd, Type: ir.Void, A: f, B: alpha, C: blk, Buf: b.st, Tile: &cT})
			}
			m.Nodes[f].A = acc
			sums = append(sums, f)
		}
		m.Stores = append(m.Stores, Store{Barrier: true, At: -1})
		for j, f := range sums {
			m.Stores = append(m.Stores, Store{Buf: b.st, Ix: b.plus(at(b.warpRow, b.Vp, g.aOff+j*b.tn), js), Val: f, At: -1, Tile: true, Stride: m.u32(b.Vp)})
		}
		m.Stores = append(m.Stores, Store{Barrier: true, At: -1})
		b.heldSums(g.aOff, b.Vp)
		return
	}
	for j := 0; j < jv; j++ {
		acc := b.zero
		for s := range steps {
			acc = products(acc, s, j)
		}
		m.Stores = append(m.Stores, Store{Buf: b.st, Ix: b.plus(at(b.warpRow, b.Vp, g.aOff+j*b.tn), js), Val: acc, At: b.P, Tile: true, Stride: m.u32(b.Vp)})
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
	n := g.TR * b.Vp
	for u := 0; u < n/m.Group; u++ {
		f := m.add(Node{Op: OpFold, Type: F, At: b.P, B: m.f32(0)})
		m.Nodes[f].A = b.rescaled(f, u)
		b.sums = append(b.sums, f)
	}
	if b.Vp == b.Dv {
		return
	}
	// The sums are dealt over the staged columns: past the loop they are
	// laid in workgroup memory and dealt again over the head's own.
	m.Stores = append(m.Stores, Store{Barrier: true, At: -1})
	for u, f := range b.sums {
		rloc, dd := b.split(u, n, b.Vp)
		b.store(m.bin(OpAdd, U, m.bin(OpMul, U, rloc, m.u32(b.Vp)), m.bin(OpAdd, U, dd, m.u32(g.aOff))), f, -1)
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: -1})
	b.sums = b.sums[:0]
	b.heldSums(g.aOff, b.Vp)
}

// heldSums deals the tile's weighted sums, laid in workgroup memory from
// word off a row of w, over the head's own columns: TR*Dv of them, a
// surplus thread's the last.
func (b *flashBuild) heldSums(off, w int) {
	U, F, m, g := ir.U32, ir.F32, b.m, b.g
	n := g.TR * b.Dv
	for u := 0; u < (n+m.Group-1)/m.Group; u++ {
		rloc, dd := b.split(u, n, b.Dv)
		b.sums = append(b.sums, b.load(F, m.bin(OpAdd, U, m.bin(OpMul, U, rloc, m.u32(w)), m.bin(OpAdd, U, dd, m.u32(off))), -1))
	}
}

// stageRows stages the scalar form's row factor once, a float32 a word.
func (b *flashBuild) stageRows() {
	U, m, g := ir.U32, b.m, b.g
	n := g.TR * b.Dk
	for u := 0; u < (n+m.Group-1)/m.Group; u++ {
		rloc, e := b.split(u, n, b.Dk)
		s := b.sideAt(b.dt, b.rowOf(rloc), b.headOf(rloc), 0, 0, nil)
		s.inner = e
		ix := m.bin(OpAdd, U, m.bin(OpMul, U, rloc, m.u32(g.sq)), m.bin(OpAdd, U, e, m.u32(g.qOff)))
		b.store(ix, s.at(m, b.qx), -1)
	}
}

// stageTiles stages a block's position factors and second factor for the
// scalar form, a float32 a word, a position a row, once the trip before has
// read the last block's.
func (b *flashBuild) stageTiles() {
	U, m, g := ir.U32, b.m, b.g
	m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
	n := g.KB * b.Dk
	for u := 0; u < (n+m.Group-1)/m.Group; u++ {
		e, key := b.split(u, n, g.KB)
		if !b.keysAdjacent {
			key, e = b.split(u, n, b.Dk)
		}
		kp := m.bin(OpAdd, U, b.k0, key)
		s := b.side(b.dt, b.stageRow(kp), kp, 0, nil)
		s.inner = e
		ix := m.bin(OpAdd, U, m.bin(OpMul, U, key, m.u32(g.sq)), m.bin(OpAdd, U, e, m.u32(g.kOff)))
		b.store(ix, s.at(m, b.kx), b.P)
	}
	if g.vOff != g.kOff {
		n = g.KB * b.Dv
		for u := 0; u < (n+m.Group-1)/m.Group; u++ {
			key, e := b.split(u, n, b.Dv)
			kp := m.bin(OpAdd, U, b.k0, key)
			s := b.side(b.c.vl, b.stageRow(kp), kp, 0, nil)
			s.inner = e
			ix := m.bin(OpAdd, U, m.bin(OpMul, U, key, m.u32(g.sv)), m.bin(OpAdd, U, e, m.u32(g.vOff)))
			b.store(ix, s.at(m, b.vx), b.P)
		}
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
}

// dotsTiles is the scalar form's dots: a thread the rows rg, rg+RG, ... of
// the tile by the positions kg, kg+8, ... of the block, four elements of
// the head a trip of a loop over it, each row's and position's element
// read once a trip for every product it takes.
func (b *flashBuild) dotsTiles() {
	U, F, m, g := ir.U32, ir.F32, b.m, b.g
	KG := tilesGroups
	RG := m.Group / KG
	A, B := g.TR/RG, g.KB/KG
	kg, rg := m.bin(OpAnd, U, b.t, m.u32(KG-1)), m.bin(OpShr, U, b.t, m.u32(log2(KG)))
	W := m.loop(b.Dk/4, b.P)
	m.Loops[W].Uniform = true
	w := m.bin(OpMul, U, m.add(Node{Op: OpIter, At: W, Type: U}), m.u32(4))
	rows, poss := make([]int, A), make([]int, B)
	for i := range rows {
		rows[i] = m.bin(OpAdd, U, rg, m.u32(i*RG))
	}
	for j := range poss {
		poss[j] = m.bin(OpAdd, U, kg, m.u32(j*KG))
	}
	folds := make([]int, A*B)
	acc := make([]int, A*B)
	for x := range folds {
		folds[x] = m.add(Node{Op: OpFold, Type: F, At: W, B: m.f32(0)})
		acc[x] = folds[x]
	}
	for e := range 4 {
		q := make([]int, A)
		for i, r := range rows {
			q[i] = b.load(F, m.bin(OpAdd, U, m.bin(OpMul, U, r, m.u32(g.sq)), m.bin(OpAdd, U, w, m.u32(g.qOff+e))), W)
		}
		for j, p := range poss {
			k := b.load(F, m.bin(OpAdd, U, m.bin(OpMul, U, p, m.u32(g.sq)), m.bin(OpAdd, U, w, m.u32(g.kOff+e))), W)
			for i := range q {
				acc[i*B+j] = m.add(Node{Op: OpFma, Type: F, A: q[i], B: k, C: acc[i*B+j]})
			}
		}
	}
	for x := range folds {
		m.Nodes[folds[x]].A = acc[x]
	}
	for i, r := range rows {
		for j, p := range poss {
			ix := m.bin(OpAdd, U, m.bin(OpMul, U, r, m.u32(g.ss)), m.bin(OpAdd, U, p, m.u32(g.aOff)))
			b.store(ix, folds[i*B+j], b.P)
		}
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: b.P})
}

// weightedTiles is the scalar form's weighted sums, carried in registers
// through the blocks: a thread the rows rg, rg+RG, ... of the tile by the
// columns cg, cg+CG, ..., each rescaled by its row's factor, then the
// block's exponentials times its second factor added, four positions a trip
// of a loop over the block. Past the blocks they are laid over the rows'
// factor and dealt over the head's columns (heldSums).
func (b *flashBuild) weightedTiles() {
	U, F, m, g := ir.U32, ir.F32, b.m, b.g
	CG := tilesGroups
	if b.Dv%CG != 0 {
		CG = 4
	}
	RG := m.Group / CG
	A, C := g.TR/RG, b.Dv/CG
	cg, rg := m.bin(OpRem, U, b.t, m.u32(CG)), m.bin(OpDiv, U, b.t, m.u32(CG))
	rows, cols := make([]int, A), make([]int, C)
	alpha := make([]int, A)
	for i := range rows {
		rows[i] = m.bin(OpAdd, U, rg, m.u32(i*RG))
		alpha[i] = b.load(F, m.bin(OpAdd, U, rows[i], m.u32(g.sOff+2*(g.TR+1))), b.P)
	}
	for x := range cols {
		cols[x] = m.bin(OpAdd, U, cg, m.u32(x*CG))
	}
	J := m.loop(g.KB/4, b.P)
	m.Loops[J].Uniform = true
	j0 := m.bin(OpMul, U, m.add(Node{Op: OpIter, At: J, Type: U}), m.u32(4))
	sums, inner, acc := make([]int, A*C), make([]int, A*C), make([]int, A*C)
	for x := range sums {
		sums[x] = m.add(Node{Op: OpFold, Type: F, At: b.P, B: m.f32(0)})
		inner[x] = m.add(Node{Op: OpFold, Type: F, At: J, B: m.bin(OpMul, F, sums[x], alpha[x/C])})
		acc[x] = inner[x]
	}
	for e := range 4 {
		j := m.bin(OpAdd, U, j0, m.u32(e))
		w := make([]int, A)
		for i, r := range rows {
			w[i] = b.load(F, m.bin(OpAdd, U, m.bin(OpMul, U, r, m.u32(g.ss)), m.bin(OpAdd, U, j, m.u32(g.pOff))), J)
		}
		vrow := m.bin(OpAdd, U, m.bin(OpMul, U, j, m.u32(g.sv)), m.u32(g.vOff))
		for x, col := range cols {
			v := b.load(F, m.bin(OpAdd, U, vrow, col), J)
			for i := range w {
				acc[i*C+x] = m.add(Node{Op: OpFma, Type: F, A: w[i], B: v, C: acc[i*C+x]})
			}
		}
	}
	for x := range sums {
		m.Nodes[inner[x]].A = acc[x]
		m.Nodes[sums[x]].A = inner[x]
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: -1})
	for i, r := range rows {
		for x, col := range cols {
			ix := m.bin(OpAdd, U, m.bin(OpMul, U, r, m.u32(b.Dv)), m.bin(OpAdd, U, col, m.u32(g.qOff)))
			b.store(ix, sums[i*C+x], -1)
		}
	}
	m.Stores = append(m.Stores, Store{Barrier: true, At: -1})
	b.heldSums(g.qOff, b.Dv)
}

// rescaled is the thread's u-th weighted sum, f, rescaled by its row's
// factor and the block's added, both read from workgroup memory after the
// trip's last barrier (the loop's StepsLast).
func (b *flashBuild) rescaled(f, u int) int {
	U, F, m, g := ir.U32, ir.F32, b.m, b.g
	rloc, dd := b.split(u, g.TR*b.Vp, b.Vp)
	e := m.bin(OpAdd, U, m.bin(OpMul, U, rloc, m.u32(b.Vp)), dd)
	alpha := b.load(F, m.bin(OpAdd, U, rloc, m.u32(g.sOff+2*(g.TR+1))), b.P)
	return m.add(Node{Op: OpFma, Type: F, A: f, B: alpha, C: b.load(F, m.bin(OpAdd, U, e, m.u32(g.aOff)), b.P)})
}

// output is the normalization at each of the thread's elements: the
// weighted sum its register's, the sum and the maximum the row's.
func (b *flashBuild) output() {
	U, F, m, g, last := ir.U32, ir.F32, b.m, b.g, b.c.last
	st := last.Stores[0]
	if b.part.Name != "" {
		b.partials()
		return
	}
	for u, f := range b.sums {
		rloc, dd := b.split(u, g.TR*b.Dv, b.Dv)
		row, head := b.rowOf(rloc), b.headOf(rloc)
		subs := map[Operand]int{
			b.c.vl.out: f,
			b.c.sm.out: b.load(F, m.bin(OpAdd, U, rloc, m.u32(g.sOff+g.TR+1)), -1),
			b.c.mx.out: b.load(F, m.bin(OpAdd, U, rloc, m.u32(g.sOff)), -1),
		}
		leaf := func(_ int, nd Node) (int, bool) {
			switch {
			case nd.Op == OpCoord && nd.A == 0:
				return row, true
			case nd.Op == OpCoord && nd.A == 1:
				return head, true
			case nd.Op == OpCoord && nd.A == 2:
				return dd, true
			case nd.Op == OpLoad:
				if v, ok := subs[last.Bufs[nd.Buf].Operand]; ok {
					return v, true
				}
			}
			return 0, false
		}
		ns := Store{Buf: m.bufLike(last.Bufs[st.Buf]), Val: copyInto(m, last, st.Val, leaf), At: -1}
		for _, a := range st.Ax {
			ns.Ax = append(ns.Ax, copyInto(m, last, a, leaf))
		}
		if st.Ax == nil {
			ns.Ix = copyInto(m, last, st.Ix, leaf)
		}
		m.Stores = append(m.Stores, ns)
	}
}

// partials is a split's output: each of the thread's weighted sums into its
// row and head's slot of the workgroup's share, and beside them the row's
// maximum and sum, each element's thread writing the row's same two. An
// empty share's slot holds no weight: its maximum the least, its sums 0.
func (b *flashBuild) partials() {
	U, F, m, g := ir.U32, ir.F32, b.m, b.g
	pb := m.buf(Buf{Kind: BufOut, Elem: F, Operand: b.part, Extent: b.R * b.H * b.NC * b.stride})
	// One partition has no partition coordinate and no empty share: its
	// slot is the row and head's, and it ran the tile's every block.
	c, pick := m.u32(0), func(_, v int) int { return v }
	if b.NC > 1 {
		c = m.add(Node{Op: OpCoord, A: 2, Type: U})
		pick = func(none, v int) int { return m.add(Node{Op: OpSelect, Type: F, A: b.empty, B: none, C: v}) }
	}
	zero := m.f32(0)
	for u, f := range b.sums {
		rloc, dd := b.split(u, g.TR*b.Dv, b.Dv)
		row, head := b.rowOf(rloc), b.headOf(rloc)
		slot := m.bin(OpAdd, U, m.bin(OpMul, U, m.bin(OpAdd, U, m.bin(OpMul, U, row, m.u32(b.H)), head), m.u32(b.NC)), c)
		at := func(off int) int {
			return m.bin(OpAdd, U, m.bin(OpMul, U, slot, m.u32(b.stride)), off)
		}
		mx := b.load(F, m.bin(OpAdd, U, rloc, m.u32(g.sOff)), -1)
		sm := b.load(F, m.bin(OpAdd, U, rloc, m.u32(g.sOff+g.TR+1)), -1)
		m.Stores = append(m.Stores,
			Store{Buf: pb, Ix: at(dd), Val: pick(zero, f), At: -1},
			Store{Buf: pb, Ix: at(m.u32(b.stride - 2)), Val: pick(b.minus, mx), At: -1},
			Store{Buf: pb, Ix: at(m.u32(b.stride - 1)), Val: pick(zero, sm), At: -1})
	}
}
