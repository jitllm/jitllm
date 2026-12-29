package composer

import (
	"fmt"
	"reflect"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
)

// Band is the live rows of a call a code runs at: Upto, where set, at most
// Upto rows; Past, where set, more than Past rows, or a call stating none
// where Upto is not set.
type Band struct{ Upto, Past int }

// Runs reports whether a call of rows rows launches a code of b: a call of
// 0 rows runs the form's capacity.
func (b Band) Runs(rows int) bool {
	if b.Upto > 0 && (rows <= 0 || rows > b.Upto) {
		return false
	}
	return b.Past == 0 || rows <= 0 || rows > b.Past
}

// Partitions is a split's partitions a launch takes by the positions of the
// call's history: Count[i] from From[i] positions on, ascending, the last
// the form's. A workgroup of the split's takes its partition coordinate
// slowest, so a launch's first Of(keys) partitions are whole.
type Partitions struct {
	From, Count []int
}

// Of is the partitions a call reading keys positions of history takes: the
// form's where keys is 0 (unstated).
func (p Partitions) Of(keys int) int {
	n := len(p.Count)
	if n == 0 {
		return 1
	}
	if keys <= 0 {
		return p.Count[n-1]
	}
	s := p.Count[0]
	for i, f := range p.From {
		if keys >= f {
			s = p.Count[i]
		}
	}
	return s
}

// Launch is the workgroups a launch of groups at the form's partitions
// takes at a call reading keys positions of history.
func (p Partitions) Launch(groups, keys int) int {
	n := len(p.Count)
	if n == 0 || p.Count[n-1] < 2 {
		return groups
	}
	return groups / p.Count[n-1] * p.Of(keys)
}

// Cut is a matrix form's k cut at launch by the call's rows: at most Most
// segments over Units row tiles of Tile rows at a capacity of Live rows.
// Sums marks the combine, which a call cut in one segment does not run.
type Cut struct {
	Most, Units, Live, Tile int
	Sums                    bool
}

// Of is the segments a call of rows rows is cut in: the most, as a power
// of two, whose tiles fit the form's, one at the capacity.
func (c Cut) Of(rows int) int {
	if c.Most < 2 || rows <= 0 || rows >= c.Live {
		return 1
	}
	q := c.Units / liveUnits(rows, c.Units, c.Live, c.Tile)
	s := 1
	for s*2 <= c.Most && s*2 <= q {
		s *= 2
	}
	return s
}

// Runs reports whether a call of rows rows reading keys positions of
// history launches c: its bands take the rows and the keys, and a cut's
// combine runs only where the call is cut (0 rows or keys is the form's
// capacity).
func (c *Code) Runs(rows, keys int) bool {
	return c.RunsAtSome(rows) && c.Keys.Runs(keys)
}

// RunsAtSome reports whether a call of rows rows launches c at some
// history: Runs at every key band.
func (c *Code) RunsAtSome(rows int) bool {
	return c.Band.Runs(rows) && !(c.Cut.Sums && c.Cut.Of(rows) == 1)
}

// alternated reports whether req forms both ways (alternatives): a step of
// rows the device's matrix unit takes a projection over.
func alternated(req Request) bool {
	d := req.Device
	return d.Kind == DeviceGPU && d.Matrix[0] > 0 && d.Units > 0 && req.Step.Rows >= d.Matrix[0]
}

// matrixPrice is what the model prices a matrix kernel by: its form, the
// elements of k a trip stages, the segments k is cut in at capacity, and
// its weight's role, which its vector form's counts are found by.
type matrixPrice struct {
	p            Matrix
	depth, split int
	role         jlm.Role
}

// band is a form a call's projections run at when its live rows are more
// than the band below's and at most upto: the vector form at a tile of vec
// rows by out outputs, or, where vec is 0, the matrix unit at tile.
type band struct {
	vec, out int
	tile     MatrixTile
	upto     int
}

// bands is how req's projections run by the live rows of a call, where ks
// are its kernels formed with the matrix unit at its capacity: each band in
// order, and past the last the form ks are. At each call's rows the model
// takes the least costly of the vector form at each tile of rows by outputs
// whose sums and terms RowTiles' registers hold (vectorCost), ks' form and
// the profile's matrix tiles (Matrix.cost), a projection RowTiles does not
// tile priced in the vector form by its read.
func (r *Registry) bands(ks []*Kernel, req Request) ([]band, error) {
	d, R := req.Device, req.Step.Rows
	var ms []*Kernel
	for _, k := range ks {
		if k.price.p.Rows > 0 {
			ms = append(ms, k)
		}
	}
	most := 0
	var tiles []MatrixTile
	var splits []Split
	for _, p := range r.profiles[d.Kind].Passes {
		switch p := p.(type) {
		case RowTiles:
			most = p.most(d)
		case Matrix:
			tiles = p.Forms(d)
		case Split:
			splits = append(splits, p)
		}
	}
	if len(ms) == 0 {
		return nil, nil
	}
	own := func(rows int) int {
		c := 0
		for _, k := range ms {
			s := k.price.split
			if k.Cut.Most > 1 {
				s = k.Cut.Of(rows)
			}
			c += k.price.p.cost(rows, k.Matrix[0], k.Matrix[1], s, k.price.depth, d)
		}
		return c
	}
	at := func(tile MatrixTile, rows int) int {
		c := 0
		for _, k := range ms {
			q := k.price.p.with(tile)
			n, kk := k.Matrix[0], k.Matrix[1]
			least := q.cost(rows, n, kk, 1, k.price.depth, d)
			for s := 2; s <= R/tile.Rows && kk%(s*k.price.depth) == 0 && kk/s >= 2*k.price.depth; s *= 2 {
				least = min(least, q.cost(rows, n, kk, s, k.price.depth, d))
			}
			c += least
		}
		return c
	}
	var opts []band
	var counts map[jlm.Role]vectorOps
	if most >= 2 {
		var err error
		if counts, err = r.vectorCounts(req); err != nil {
			return nil, err
		}
	}
	vectors := false
	for _, k := range ms {
		_, ok := counts[k.price.role]
		vectors = vectors || ok
	}
	for t := 2; vectors && t <= most; t *= 2 {
		for u := 1; t*u <= most; u *= 2 {
			fit := true
			for _, k := range ms {
				if _, ok := counts[k.price.role]; ok {
					fit = fit && (u == 1 || outputsFit(k.Matrix[0], u, tileLanes(d)))
				}
			}
			if fit {
				opts = append(opts, band{vec: t, out: u})
			}
		}
	}
	for _, tile := range tiles {
		if tile.Rows < R {
			opts = append(opts, band{tile: tile})
		}
	}
	price := func(o band, rows int) int {
		if o.vec == 0 {
			return at(o.tile, rows)
		}
		c := 0
		for _, k := range ms {
			x := vectorTile{rows: rows, t: o.vec, u: o.out, n: k.Matrix[0], k: k.Matrix[1], bits: weightBits(k), lanes: tileLanes(d), segments: 1}
			v, ok := counts[k.price.role]
			if !ok {
				// RowTiles does not tile it: priced by its read a pass.
				c += (rows + x.t - 1) / x.t * k.price.p.vectorRead(x, d)
				continue
			}
			for _, s := range splits {
				if s.tiles(v.kind) {
					x.segments = s.tileSegments(x.elements(), v.trips, o.vec*o.out, max(o.out, 1), x.bits >= 256, d)
					break
				}
			}
			c += k.price.p.vectorCost(x, v, d)
		}
		return c
	}
	padded := func(o band) bool {
		return o.vec == 0 && slices.ContainsFunc(ms, func(k *Kernel) bool { return k.Matrix[0] < o.tile.Cols })
	}
	return walkBands(opts, R, own, price, padded), nil
}

// bandForm is one form the bands take: the rows from the band below its
// first band up to its last band's, and that first band's place.
type bandForm struct {
	band
	past, at int
}

// formsOf is the forms of bs, each once. A form taken again is sized for the
// most rows any of its bands runs (Device.SplitRows).
func formsOf(bs []band) []bandForm {
	var out []bandForm
	past := 0
	for i, b := range bs {
		if j := formIndex(out, b); j >= 0 {
			out[j].upto = b.upto
		} else {
			out = append(out, bandForm{band: b, past: past, at: i})
		}
		past = b.upto
	}
	return out
}

// formIndex is b's form among fs, -1 where it is none of them.
func formIndex(fs []bandForm, b band) int {
	return slices.IndexFunc(fs, func(f bandForm) bool { return f.vec == b.vec && f.out == b.out && f.tile == b.tile })
}

// walkBands is bands' walk of the live rows 1 to R: each row's least costly
// of opts under price, one band a run of rows of one form, and past the last
// band own. The first row own is the least costly at ends them. A form that
// is least costly again after another starts a band of its own, and from that
// band on the walk takes only forms it has taken: the bands past a return
// cost no form of their own to compose. A return to a padded form, a matrix
// tile wider than a projection's outputs, ends the bands instead: measured
// on a V100, such a band past the first run is slower than own, which price
// does not show.
func walkBands(opts []band, R int, own func(rows int) int, price func(o band, rows int) int, padded func(o band) bool) []band {
	var out []band
	cur, returned := -1, false
	taken := make([]bool, len(opts))
	for rows := 1; rows <= R; rows++ {
		b, c := -1, own(rows)
		for i, o := range opts {
			if returned && !taken[i] {
				continue
			}
			if x := price(o, rows); x < c {
				b, c = i, x
			}
		}
		if b < 0 {
			break
		}
		if b == cur {
			out[len(out)-1].upto = rows
			continue
		}
		if taken[b] && padded(opts[b]) {
			break
		}
		returned = returned || taken[b]
		cur, taken[b] = b, true
		o := opts[b]
		o.upto = rows
		out = append(out, o)
	}
	if len(out) > 0 && out[len(out)-1].upto >= R {
		out = out[:len(out)-1]
	}
	return out
}

// vectorTile is a call of rows rows of a projection of n outputs over k,
// bits its weightBits, in its vector form at a tile of t rows by u outputs
// a thread, an output copy lanes outputs from the next (tileLanes), its sum
// cut in segments within a workgroup (Split.tileSegments).
type vectorTile struct {
	rows, t, u, n, k, bits, lanes, segments int
}

// elements is the threads one tile of rows takes before its sum is cut.
func (x vectorTile) elements() int {
	if x.u == 1 {
		return x.n
	}
	return (x.n + x.u*x.lanes - 1) / (x.u * x.lanes) * x.lanes
}

// vectorCost is the model's time for x: a pass over the weight each t rows,
// each pass paying the greater of its read (vectorRead) and its issue --
// every thread's trips, the greater of their loads (Vector.Load each) and
// their other ops (Vector.Op each), which separate pipes issue -- spread
// over the device's units; a call launching fewer than Vector.Warps warps a
// unit pays as many times more as it falls short.
func (p Matrix) vectorCost(x vectorTile, v vectorOps, d Device) int {
	threads := x.elements()
	loads, ops := v.at(x.t, x.u)
	issue := threads * v.trips / d.Units * max(p.Vector.Load*loads, p.Vector.Op*ops)
	read := p.vectorRead(x, d)
	passes := (x.rows + x.t - 1) / x.t
	c := passes * max(read, issue)
	launched, want := passes*threads*x.segments, p.Vector.Warps*d.Units*x.lanes
	if launched < want {
		c = c * want / launched
	}
	return c
}

// vectorRead is a pass of x's read of its weight on a unit: Vector.Read a
// sixteen stored bits, or Vector.Row a row of them where that is more.
func (p Matrix) vectorRead(x vectorTile, d Device) int {
	return x.n * x.k / d.Units * x.bits / 256 * max(p.Vector.Read, p.Vector.Row*x.t)
}

// vectorOps is what one trip of a projection's vector form issues a
// thread, untiled, by what each value depends on: its loads and its other
// ops each [neither, the row, the output, both]; trips is its sum's trips.
// A tile of t rows by u outputs issues the row's t times, the output's u
// times, both's t*u times and the rest once (RowTiles). An op only an
// address reads is left out: it folds into the loads' offsets (Affine).
type vectorOps struct {
	loads, ops [4]int
	trips      int
	kind       PrimKind
}

// at is the loads and the other ops a trip of a tile of t rows by u outputs
// issues.
func (v vectorOps) at(t, u int) (loads, ops int) {
	w := [4]int{1, t, u, t * u}
	for c := range w {
		loads += w[c] * v.loads[c]
		ops += w[c] * v.ops[c]
	}
	return loads, ops
}

// countVector is k's vectorOps, false where RowTiles does not take k.
func countVector(k *Kernel) (vectorOps, bool) {
	if !tileable(k) || len(k.Space) != 2 {
		return vectorOps{}, false
	}
	row, out := k.coordDependent(0), k.coordDependent(1)
	live := k.Live()
	// addr marks the nodes whose every reader takes them as an address.
	addr := make([]bool, len(k.Nodes))
	read := make([]bool, len(k.Nodes))
	var buf [3]int
	for i := range k.Nodes {
		for _, a := range k.args(i, &buf) {
			read[a] = true
		}
	}
	for i := range addr {
		addr[i] = read[i]
	}
	for _, s := range k.Stores {
		if !s.Barrier && !s.Run {
			addr[s.Val] = false
		}
	}
	for changed := true; changed; {
		changed = false
		for i, nd := range k.Nodes {
			if !live[i] {
				continue
			}
			for _, a := range k.args(i, &buf) {
				if addr[a] && nd.Op != OpLoad && !addr[i] {
					addr[a], changed = false, true
				}
			}
		}
	}
	v := vectorOps{trips: k.Loops[0].Trip, kind: k.Kind}
	for i, nd := range k.Nodes {
		switch {
		case !live[i] || addr[i] || !k.Varies(i, 0):
			continue
		case nd.Op == OpConst || nd.Op == OpCoord || nd.Op == OpIter || nd.Op == OpThread || nd.Op == OpFold:
			continue
		}
		c := 0
		if row[i] {
			c++
		}
		if out[i] {
			c += 2
		}
		if nd.Op == OpLoad {
			v.loads[c]++
		} else {
			v.ops[c]++
		}
	}
	return v, true
}

// vectorCounts is the vectorOps of each projection req forms in its vector
// form, by its weight's role: req formed through the device's passes before
// RowTiles, with no matrix unit, its addresses simplified as the device's
// Affine does. A role two projections of different counts read has none,
// and bands prices it as a projection RowTiles does not tile.
func (r *Registry) vectorCounts(req Request) (map[jlm.Role]vectorOps, error) {
	req.Device.Matrix, req.Device.Tile, req.Device.RowTile, req.Device.OutTile = [3]int{}, MatrixTile{}, 0, 0
	prof := r.profiles[req.Device.Kind].on(req.Device)
	var affine []Pass
	for _, p := range prof.Passes {
		if a, ok := p.(Affine); ok {
			affine = append(affine, a)
		}
	}
	for i, p := range prof.Passes {
		if _, ok := p.(RowTiles); ok {
			prof.Passes = append(prof.Passes[:i:i], affine...)
			break
		}
	}
	ks, err := r.formWith(req, prof, nil)
	if err != nil {
		return nil, fmt.Errorf("composer: the vector form's counts: %w", err)
	}
	out := map[jlm.Role]vectorOps{}
	twice := map[jlm.Role]bool{}
	for _, k := range ks {
		v, ok := countVector(k)
		w, read := weightOf(k)
		if !ok || !read || twice[w] {
			continue
		}
		if u, seen := out[w]; seen && u != v {
			delete(out, w)
			twice[w] = true
			continue
		}
		out[w] = v
	}
	return out, nil
}

// weightOf is the role of the weight matrix k reads.
func weightOf(k *Kernel) (jlm.Role, bool) {
	for _, b := range k.Bufs {
		if b.Kind == BufIn && b.Operand.Kind == OperandWeight {
			return b.Operand.Role, true
		}
	}
	return 0, false
}

// weightBits is sixteen times the bits k's weight stores an element in, its
// codes' planes and their scales' bytes (72 for 4.5 bits); a weight it does
// not state is priced as f32's.
func weightBits(k *Kernel) int {
	for _, b := range k.Bufs {
		o := b.Operand
		if o.Kind != OperandWeight || o.Region != 0 {
			continue
		}
		if l, ok := jlm.Layout(o.Format); ok {
			scales, bits := 1, 8
			if l.HasMin {
				scales = 2
			}
			if l.ScaleBits > 0 {
				bits = l.ScaleBits
			}
			return 16*(l.Planes[0]+l.Planes[1]) + 16*bits*scales/l.Sub
		}
		switch o.Format {
		case jlm.TypeF16, jlm.TypeBF16:
			return 256
		case jlm.TypeF32:
			return 512
		}
	}
	return 512
}

// appendRunning is out and c, where some call runs c: a code a narrower
// band holds at fewer rows than its other band starts at runs at none.
func appendRunning(out []PartCode, c PartCode) []PartCode {
	if c.Band.Upto > 0 && c.Band.Upto <= c.Band.Past {
		return out
	}
	return append(out, c)
}

// alternatives is one form of a request formed two ways at one capacity:
// vec (the vector form, or a narrower band's tile) and mat. The codes the
// two share, in order, run at every call; between them, vec's run at calls
// of at most r rows and mat's at the rest, within the band each already
// had.
func alternatives(vec, mat []PartCode, r int) []PartCode {
	n, m := len(vec), len(mat)
	lcs := make([][]int, n+1)
	for i := range lcs {
		lcs[i] = make([]int, m+1)
	}
	for i := n - 1; i >= 0; i-- {
		for j := m - 1; j >= 0; j-- {
			switch {
			case reflect.DeepEqual(vec[i], mat[j]):
				lcs[i][j] = lcs[i+1][j+1] + 1
			case lcs[i+1][j] >= lcs[i][j+1]:
				lcs[i][j] = lcs[i+1][j]
			default:
				lcs[i][j] = lcs[i][j+1]
			}
		}
	}
	var out []PartCode
	var gv, gm []PartCode
	flush := func() {
		for _, c := range gv {
			if c.Band.Upto == 0 || c.Band.Upto > r {
				c.Band.Upto = r
			}
			out = appendRunning(out, c)
		}
		for _, c := range gm {
			c.Band.Past = max(c.Band.Past, r)
			out = appendRunning(out, c)
		}
		gv, gm = gv[:0], gm[:0]
	}
	i, j := 0, 0
	for i < n || j < m {
		switch {
		case i < n && j < m && reflect.DeepEqual(vec[i], mat[j]):
			flush()
			out = append(out, vec[i])
			i, j = i+1, j+1
		case j == m || i < n && lcs[i+1][j] >= lcs[i][j+1]:
			gv = append(gv, vec[i])
			i++
		default:
			gm = append(gm, mat[j])
			j++
		}
	}
	flush()
	return out
}
