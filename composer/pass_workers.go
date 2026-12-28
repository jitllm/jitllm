package composer

import "github.com/jitllm/jitllm/composer/ir"

// Workers deals the rows of a kernel over a weight's rows on a device
// whose code runs a call at a time on each of its workers (Device.Slots),
// the kernels whose work is the weight's bytes: the last axis of
// the element space is cut into calls, a new leading axis of the calls'
// space, each call a run of consecutive rows. The cut divides the rows
// exactly, each call a whole number of Rows rows, and is the one that
// leaves the busiest worker the fewest rows, the fewest calls among equals.
//
// A kernel held to a call's rows (RowCalls) is cut into tiles of at most
// Tile of the weight's rows instead, a calls' axis after the step's rows,
// whatever the workers: the caller runs a tile's calls for every row of the
// step before the next tile's (Code.TileMajor), so a tile of the weight is
// read from memory once for all the step's rows.
//
// A map or reduction reading no weight whose work (its elements times its
// loops' trips) gives each worker at least Least is dealt over them too: the
// outermost axis holding a worker's share cut into calls, so each call
// covers a contiguous run of the element space; a map's last axis, the one
// its lanes take, is never cut. A recurrent state's update is such a
// kernel: its work the state, not a weight.
type Workers struct {
	Rows, Tile int
	Least      int
}

func (Workers) Name() string { return "workers" }

func (p Workers) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p Workers) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	rows := k.RowsHeld && k.Calls == 1 && k.Heads == nil && len(k.Space) >= 2
	free := p.free(k, d)
	if k.Work || k.Group > 0 || k.Heads != nil || k.Calls > 0 && !rows || len(k.Space) == 0 || !free && (len(k.Loops) == 0 || !k.readsWeight() && k.Kind != PrimScan) {
		return nil, false, nil
	}
	a := len(k.Space) - 1
	var parts int
	switch {
	case free:
		a, parts = p.freeCut(k, d.Slots)
	case rows:
		parts = tileParts(k.Space[a], max(p.Rows, 1), p.Tile)
		if d.Slots > 1 && k.sheetPerRow() {
			// The step's rows read sheets of their own, so a tile is read
			// once a row whatever the tiles: the tiles are cut for the
			// workers, since a step of a unit of rows is its tiles' calls.
			parts = max(parts, workerParts(k.Space[a], d.Slots, max(p.Rows, 1)))
		}
	case k.Kind == PrimScan:
		// A scan's state row a call: its rows' steps are the call's
		// loops, with no loop over state rows around them.
		parts = k.Space[a]
	case d.Slots > 1:
		parts = workerParts(k.Space[a], d.Slots, max(p.Rows, 1))
	}
	chunk, share := 0, 0
	if d.Slots > 1 && !rows && !free && k.Kind != PrimScan {
		if c, n := shareParts(k.Space[a], d.Slots, max(p.Rows, 1)); n > 1 && c <= workerCost(k.Space[a], parts, d.Slots) {
			chunk, parts, share = c, n, k.Space[a]
		}
	}
	if parts <= 1 {
		return nil, false, nil
	}
	at := k.Calls
	m := k.clone()
	if chunk == 0 {
		chunk = m.Space[a] / parts
	}
	m.Share, m.ShareUnit = share, max(p.Rows, 1)
	var cut []int
	for i := range m.Nodes {
		if nd := &m.Nodes[i]; nd.Op == OpCoord && nd.A >= at {
			if nd.A == a {
				cut = append(cut, i)
			}
			nd.A++
		}
	}
	step := chunk
	if share > 0 {
		step = m.ShareUnit
	}
	call := m.add(Node{Op: OpCoord, A: at, Type: ir.U32})
	base := m.bin(OpMul, ir.U32, call, m.u32(step))
	if m.Rows != 0 {
		base = m.dealRows(call, base, a, parts, share)
	}
	for _, i := range cut {
		inner := m.add(Node{Op: OpCoord, A: a + 1, Type: ir.U32})
		m.Nodes[i] = Node{Op: OpAdd, Type: ir.U32, A: inner, B: base}
	}
	if pos := m.Positions; pos != nil && pos.Axis >= at {
		q := *pos
		q.Axis++
		m.Positions = &q
	}
	calls := parts
	if share > 0 {
		calls = share / m.ShareUnit
	}
	m.Space = append(append(append([]int(nil), m.Space[:at]...), calls), m.Space[at:]...)
	m.Space[a+1] = chunk
	m.Calls = at + 1
	m.TileMajor = rows
	return []*Kernel{m}, true, nil
}

// free reports whether k is a map or reduction reading no weight whose
// work gives each of d's workers at least Least: one whose calls no pass
// has set and whose picks are its whole space's, its positions, where it
// has them, its own loop's alone, each element storing apart from every
// other where it has them or live rows (Kernel.Rows). A loop of positions
// counts at its trip, the most it runs.
func (p Workers) free(k *Kernel, d Device) bool {
	if p.Least <= 0 || d.Slots <= 1 || k.Kind != PrimMap && k.Kind != PrimReduce || k.Calls > 0 || k.readsWeight() {
		return false
	}
	if k.Positions != nil && k.Positions.Axis >= 0 || k.Pick != nil || k.Quarter != nil || k.Spans > 0 || k.Capacity > 0 || k.RowsHeld || k.Share > 0 {
		return false
	}
	if (k.Positions != nil || k.Rows != 0) && !k.storesApart() {
		return false
	}
	work := k.Elements()
	for _, l := range k.Loops {
		if l.Count > 0 || l.Range || l.Trip <= 0 {
			return false
		}
		work *= l.Trip
	}
	return work >= p.Least*d.Slots
}

// freeCut is the axis of a free kernel's space cut into calls over slots
// workers and the calls it is cut into: the outermost axis that holds a
// call a worker, or failing one the widest, each cut into the divisor of
// at most callsAWorker calls a worker that leaves the busiest worker the
// fewest elements, the fewest calls among equals. A reduction's last axis
// is cut in whole units of Rows; a map's last axis is not cut. 1 call
// where no cut does better.
func (p Workers) freeCut(k *Kernel, slots int) (int, int) {
	last := len(k.Space) - 1
	if len(k.Loops) == 0 {
		last--
	}
	best := -1
	for a := 0; a <= last; a++ {
		if best < 0 && k.Space[a] > 1 || best >= 0 && k.Space[best] < slots && k.Space[a] > k.Space[best] {
			best = a
		}
		if best >= 0 && k.Space[best] >= slots {
			break
		}
	}
	if best < 0 {
		return 0, 1
	}
	unit := 1
	if best == len(k.Space)-1 {
		unit = max(p.Rows, 1)
	}
	n := k.Space[best]
	parts, cost := 1, n
	for c := 2; c*unit <= n && c <= callsAWorker*slots; c++ {
		if n%c != 0 || (n/c)%unit != 0 {
			continue
		}
		if w := workerCost(n, c, slots); w < cost {
			parts, cost = c, w
		}
	}
	return best, parts
}

// tileParts is the tiles rows rows are cut into for a kernel held to a
// call's rows: the fewest dividing rows that leave each a multiple of unit
// rows and at most tile; 1 where tile is unset or no cut does.
func tileParts(rows, unit, tile int) int {
	if tile <= 0 {
		return 1
	}
	for parts := 2; parts*unit <= rows; parts++ {
		if rows%parts == 0 && (rows/parts)%unit == 0 && rows/parts <= tile {
			return parts
		}
	}
	return 1
}

// workerParts is the calls rows rows are cut into over workers: a divisor
// of rows leaving each call a multiple of unit rows, the one whose busiest
// worker holds the fewest rows; among equals the most, up to callsAWorker a
// worker, so the workers the pool finds free take up the calls of one the
// OS holds off its core. 1 where none does better than one call.
func workerParts(rows, workers, unit int) int {
	best, cost := 1, rows
	for parts := 2; parts*unit <= rows; parts++ {
		if rows%parts != 0 || (rows/parts)%unit != 0 {
			continue
		}
		c := (parts + workers - 1) / workers * (rows / parts)
		if c < cost || c == cost && parts <= callsAWorker*workers {
			best, cost = parts, c
		}
	}
	return best
}

// workerCost is the rows the busiest worker holds with rows cut into parts
// equal calls.
func workerCost(rows, parts, workers int) int {
	if parts <= 1 {
		return rows
	}
	return (parts + workers - 1) / workers * (rows / parts)
}

// shareParts is a worker's whole share of rows as one call: the call's rows,
// a multiple of unit, and the calls, the last holding what is left.
func shareParts(rows, workers, unit int) (int, int) {
	c := ((rows+workers-1)/workers + unit - 1) / unit * unit
	if rows%unit != 0 || c >= rows {
		return 0, 1
	}
	return c, (rows + c - 1) / c
}

// callsAWorker is the most calls a worker's share of a weight is cut into
// where the cut costs the busiest worker no rows.
const callsAWorker = 4

// readsWeight reports whether the kernel reads a matrix weight.
// sheetPerRow reports whether a weight k reads is addressed by the step's
// row: each row reads a sheet picked for it, so the rows share no weight.
func (k *Kernel) sheetPerRow() bool {
	row := k.dependsOn(func(nd Node) bool { return nd.Op == OpCoord && nd.A == 0 })
	for i, nd := range k.Nodes {
		if nd.Op.readsBuf() && row[i] && k.Bufs[nd.Buf].Operand.Kind == OperandWeight {
			return true
		}
	}
	return false
}

func (k *Kernel) readsWeight() bool {
	for _, b := range k.Bufs {
		if b.Operand.Kind == OperandWeight {
			return true
		}
	}
	return false
}

// dealRows deals a kernel's live rows (Kernel.Rows) over the parts calls
// Workers cut its axis a into, and is the first row of call node call:
// where the cut is of the leading axis into equal calls, each call holds
// an equal share of the live rows, the last what is left, and Rows becomes
// the live rows of the call's share; elsewhere base, every row live.
func (k *Kernel) dealRows(call, base, a, parts, share int) int {
	if a != 0 || share > 0 {
		k.Rows = 0
		return base
	}
	U := ir.U32
	live := k.Rows - 1
	per := k.bin(OpDiv, U, k.bin(OpAdd, U, live, k.u32(parts-1)), k.u32(parts))
	first := k.bin(OpMul, U, call, per)
	k.Rows = k.bin(OpMin, U, k.bin(OpSub, U, k.bin(OpMax, U, live, first), first), per) + 1
	return first
}

// storesApart reports whether no two elements of k store at one place:
// each store at its element's own place, or at a flat index no two
// elements share.
func (k *Kernel) storesApart() bool {
	for _, s := range k.Stores {
		switch {
		case s.Barrier || s.Run:
			return false
		case s.Ax == nil && s.At < 0:
			if !k.injective(s.Ix) {
				return false
			}
		case !k.storesOwn(s):
			return false
		}
	}
	return true
}
