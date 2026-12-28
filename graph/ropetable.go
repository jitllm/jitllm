package graph

import "math"

// RopeTable is a step's rotary table: NRot/2 pairs a row, the table of the
// model's rotary Index (Attrs.Rotary).
type RopeTable struct {
	NRot  int
	Index int
	// Grid reads each row's position as a cell of the step's grid (the
	// request's first word its width, the step's live rows over it its
	// height) in the grid's nested order -- Merge x Merge merge windows in
	// Window x Window windows of them (OpPatchify's Width and Window) -- a
	// pair turning by the cell's row or its column, as the model's planes
	// name for the pair.
	Grid          bool
	Merge, Window int
	// Lead is the rows before a grid's first cell (a class row's), turned
	// as its first; Origin a cell's position on each axis at the grid's
	// first row and column. A row past the grid's cells (a class row after
	// them) is not turned.
	Lead, Origin int
	// Axes is each pair's position axis (Attrs.Axes): where set, a row has a
	// position on each axis and each pair turns by its axis's.
	Axes []uint8
}

// MaxRotaries is the most rotaries a model states, a bound this code chose:
// an array keeps a call's rotary tables in its frame rather than on the heap
// (RULE 2f), and the blocks' stated rotary ops turn two rotaries at most (the
// model's and the sliding layers'), so four leave room. A front end stating
// more is refused when an instance is made (Instance.initTables), naming the
// count; the bound grows with the array.
const MaxRotaries = 4

// Rotary is one rotary a model turns its heads by, as its rotary ops state
// it: the width turned, the base, whether stored factors divide the
// angles, whether its positions are grid cells (RopeTable.Grid), and the
// position axis each of its pairs turns by (Attrs.Axes).
type Rotary struct {
	NRot          int
	Base          float64
	Freqs         bool
	Grid          bool
	Merge, Window int
	Lead          int
	// Origin is a grid cell's position on each axis at the grid's first
	// row and column (RopeTable.Origin).
	Origin int
	Axes   []uint8
}

// Build is the table's graph: each row's positions on the rotary axes from
// its sequence's marks (OpRopePos), then the table over them; a grid's rows
// read their cells as the step states them.
func (r *RopeTable) Build() *Graph {
	g := &Graph{Block: -1}
	cs := g.value("rope.cs", r.NRot)
	g.Out = []ValueID{cs}
	var in []ValueID
	if !r.Grid {
		pos := g.value("rope.pos", 4)
		g.Values[pos].Elem = ElemU32
		g.op(Op{Kind: OpRopePos, Out: []ValueID{pos}})
		in = []ValueID{pos}
	}
	g.op(Op{Kind: OpRopeTable, In: in, Out: []ValueID{cs}, Attr: Attrs{NRot: r.NRot, Rotary: r.Index, Grid: r.Grid, Axes: r.Axes,
		Width: r.Merge, Window: r.Window, Offset: r.Lead, Origin: r.Origin}})
	return g
}

// A rotary mark's words (OpRopePos), MarkWords a mark; a sequence's marks
// follow its count. A mark covers the cache positions from MarkAt to the
// next mark's. Its row at position p, j = p - MarkAt - MarkSkip, turns on
// each axis a at Base + Pos*p + Mul*(j/Div % Mod) (axis a's words, MarkAxis;
// Div 0 is one, Mod 0 no modulus) where 0 <= j < MarkCount (MarkCount 0:
// every row the mark covers past MarkSkip), and at p on every axis
// otherwise.
const (
	MarkAt = iota
	MarkSkip
	MarkCount
	markAxes
	MarkWords = markAxes + 4*MarkAxisWords
)

// An axis's words of a mark (MarkAxis).
const (
	MarkBase = iota
	MarkPos
	MarkMul
	MarkDiv
	MarkMod
	MarkAxisWords
)

// MarkAxis is the mark word w (MarkBase .. MarkMod) of axis a.
func MarkAxis(a, w int) int { return markAxes + a*MarkAxisWords + w }

// MarkPosition is axis a's position of a row at cache position p that mark m
// covers, as OpRopePos computes it.
func MarkPosition(m []uint32, a int, p uint32) uint32 {
	j := p - m[MarkAt]
	if p < m[MarkAt] || j < m[MarkSkip] || m[MarkCount] != 0 && j-m[MarkSkip] >= m[MarkCount] {
		return p
	}
	j -= m[MarkSkip]
	w := func(k int) uint32 { return m[MarkAxis(a, k)] }
	q := j / max(w(MarkDiv), 1)
	if w(MarkMod) != 0 {
		q %= w(MarkMod)
	}
	return w(MarkBase) + w(MarkPos)*p + w(MarkMul)*q
}

// Rope is a model's rotary configuration: per-model constants that travel
// together, so the pair layout cannot be passed wrong at one call site.
type Rope struct {
	NRot int
	Base float64
	// Neox rotates (i, i+NRot/2) instead of (2i, 2i+1). llama is NORM; gemma,
	// qwen and phi3 are NEOX. See the note on Apply.
	Neox bool
	// Freqs divides theta per pair, as the container states it
	// (rope_freqs.weight or rope_factors_short.weight): a scaling method's
	// divisors times the factors the file ships. nil is no rescaling.
	Freqs []float32
	// Scale multiplies cos and sin -- YaRN's mscale, from
	// rope.scaling.attn_factor. Zero means one.
	Scale float64
	// Runs makes the position multi-axis: run u's pairs are turned by
	// coordinate u.Axis (see ropeaxes.go and TableAt). nil is a plain index.
	// Table ignores it, which is exact for a row whose coordinates agree and
	// whose runs are one frequency sequence (M-RoPE's text rows).
	Runs []RopeRun

	// first and stride select a frequency sequence other than 0, 1, 2, ...
	// for one run's folded planes (runRope); zero values are the plain table.
	first, stride int
}

// TabPlanes is the folded constant block a generated rotary-table kernel reads
// -- the four head planes, the four residual planes and mscale, in that
// order. A multi-axis rotary's pairs fold at
// their runs' frequencies.
//
// It is exported for the device, which uploads the planes once per model like
// a weight, so every tier derives the table from the same fold. Each call
// folds afresh: it runs where a block is placed, never in a step.
func (r Rope) TabPlanes(npairs int) []float32 {
	if npairs <= 0 {
		return nil
	}
	return foldRopeTab(r, npairs)
}

// restartingRuns says runs do not continue one frequency sequence: some run
// starts at an index other than the pairs before it, or strides. Only such
// runs fold differently from the plain table.
func restartingRuns(runs []RopeRun) bool {
	off := 0
	for _, u := range runs {
		if u.Freq != off || u.step() != 1 {
			return true
		}
		off += u.Pairs
	}
	return false
}

// foldRopeTab folds one configuration's frequencies into the kernel's planes.
//
// Each digit's weight is folded progressively and exactly: the next weight is
// this one's times 128, and multiplying by a power of two and taking mod 4 of
// an exact value are exact in float64. The only rounding is the first
// quarter-turn conversion and the split into two float32 words.
//
// The frequency uses the float64 table's own recurrence (f *= step, runFreqs),
// so a comparison between the two is about the kernel, not the frequencies.
func foldRopeTab(r Rope, npairs int) []float32 {
	blk := make([]float32, RopeBlock(npairs))
	freqs := runFreqs(r, npairs)
	// Restarting runs fold each pair at its own run's frequency, as the
	// multi-axis table turns it (tableAt).
	if restartingRuns(r.Runs) {
		off := 0
		for _, u := range r.Runs {
			if off >= npairs {
				break
			}
			n := min(u.Pairs, npairs-off)
			copy(freqs[off:off+n], runFreqs(r.runRope(u), n))
			off += n
		}
	}
	for p := 0; p < npairs; p++ {
		w := math.Mod(freqs[p]*(2/math.Pi), 4)
		for d := 0; d < RopeDigits; d++ {
			if d > 0 {
				w = math.Mod(w*(1<<RopeDigitBits), 4)
			}
			h, l := RopeHeadSplit(w)
			blk[RopePlaneOff(d, npairs)+p] = h
			blk[RopePlaneOff(RopeDigits+d, npairs)+p] = l
		}
	}
	// The pad past npairs is never read -- the ragged tail re-runs the LAST
	// whole vector rather than a padded one -- but a zero there is one less
	// claim to re-derive, and make has already put one there.
	mscale := r.Scale
	if mscale == 0 {
		mscale = 1
	}
	blk[RopeScaleOff(npairs)] = float32(mscale)
	return blk
}
