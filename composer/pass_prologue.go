package composer

import (
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
)

// Prologue runs a producer whose outputs only the kernels right after it read
// -- a row's norm and int8 form, an activation's int8 form -- inside each of
// their workgroups, its outputs in workgroup memory: its launch and its trip
// through memory go, every workgroup making the vector it reads.
//
// A producer of one workgroup runs as it is: its spread loops are dealt over
// the consumer's threads, a group's reductions are the consumer's group's. A
// producer of threads runs as one spread loop over its elements, a surplus
// thread clamped to the last element (a pure function of what it reads,
// RULE 13). Where the elements come in whole warps, a surplus thread stores
// nothing, and a combine by shuffles within a warp stays among the warp's
// own elements. An exchange through workgroup slots holds only where its
// loop takes one trip in the consumer, a unit's slot its thread's. Words
// caps the workgroup memory of each kernel it forms, its own arrays and the
// producer's together (the 48 KiB every backend gives a workgroup statically).
type Prologue struct {
	Words int
	// Lead is how many of each thread's weight words a kernel it forms asks
	// the cache for before the producer runs, its first trips' words.
	Lead int
	// Trips caps the trips a thread of the kernel takes of a producer's
	// loop where the producer reduces over its workgroup: its latency is
	// paid before any weight word is summed.
	Trips int
	// Skew makes each workgroup of a slice (rowSlice) the rows of the
	// slice after its own: a gate's violation. It reads past the last
	// slice, so what it corrupts is not finite.
	Skew bool
	// FirstRows makes every workgroup of a slice the FIRST slice's rows:
	// a gate's violation, and a finite wrong answer rather than a
	// non-finite one, so a gate comparing against the oracle can see it.
	FirstRows bool
	// Reach is how many kernels that read nothing a producer writes may be
	// passed over to find its readers: one that writes nothing the producer
	// reads stays where it is. 0 takes the run of readers right after it.
	Reach int
	// Redundant is the most workgroups of a kernel that may each run a
	// producer of threads whole where each reads only a slice of what it
	// makes: the producer's work repeats per workgroup, paid for by the
	// launch it saves (pays).
	Redundant int
}

func (Prologue) Name() string { return "prologue" }

func (p Prologue) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	made := map[Operand]bool{}
	for _, k := range ks {
		for _, b := range k.Bufs {
			if b.Kind == BufOut {
				made[b.Operand] = true
			}
		}
	}
	out := append([]*Kernel(nil), ks...)
	for i := 0; i+1 < len(out); i++ {
		at, ts := p.readers(out, i, d)
		if len(at) == 0 {
			continue
		}
		cs := make([]*Kernel, len(at))
		for x, j := range at {
			cs[x] = out[j]
		}
		if joinsTheEdge(out[i], cs, made) {
			continue
		}
		for x, j := range at {
			k := p.merge(out[i], out[j], d, ts[x])
			k.compact()
			out[j] = k
		}
		out = append(out[:i], out[i+1:]...)
	}
	return out, nil
}

// joinsTheEdge reports whether running pr in cs would put a read of the
// part's input into a kernel that reads no weight and writes a value the
// part hands back, where none was: the tier writes an output over its input
// only where every read of the input launches before the output's first
// write (atTheEdge). Only a producer of one workgroup is kept apart: Phases
// runs it in one launch with its readers, a barrier between them, so the
// order costs no launch. A producer of many workgroups takes the prologue,
// as does a weight's reader: its workgroups each read the producer's
// elements, which one launch before it would store and they reload.
func joinsTheEdge(pr *Kernel, cs []*Kernel, made map[Operand]bool) bool {
	if r, _ := atTheEdge(pr, made); !r || pr.groups() != 1 {
		return false
	}
	for _, c := range cs {
		if r, w := atTheEdge(c, made); w && !r && !c.readsWeight() {
			return true
		}
	}
	return false
}

// readers is the kernels after producer i that read what it writes, past at
// most Reach that do not, each one it runs in -- every reader of its outputs
// among them, nothing between it and them writing what it reads -- by the rows of a form's
// capacity each one's workgroups make of it (rowSlice, 0 for all of it);
// none where they do not.
func (p Prologue) readers(ks []*Kernel, i int, d Device) (at, ts []int) {
	pr := ks[i]
	last, passed := i, 0
	for j := i + 1; j < len(ks); j++ {
		reads := false
		for _, b := range pr.Bufs {
			reads = reads || b.Kind == BufOut && readsOperand(ks[j], b.Operand)
		}
		if !reads {
			if passed == p.Reach || writesInto(ks[j], pr) {
				break
			}
			passed++
			continue
		}
		t, ok := p.fits(pr, ks[j], d)
		if !ok || writesInto(ks[j], pr) {
			return nil, nil
		}
		at, ts = append(at, j), append(ts, t)
		last = j
	}
	n := len(ts)
	cs := make([]*Kernel, n)
	for x, j := range at {
		cs[x] = ks[j]
	}
	if n == 0 || !pays(pr, cs, ts, d) {
		return nil, nil
	}
	// No kernel past them reads or writes what the producer writes, and none
	// before it writes part of it: its readers' workgroup copy holds what the
	// producer writes alone.
	for _, b := range pr.Bufs {
		if b.Kind != BufOut {
			continue
		}
		for _, k := range ks[last+1:] {
			for _, x := range k.Bufs {
				if x.Operand == b.Operand {
					return nil, nil
				}
			}
		}
		for _, k := range ks[:i] {
			if k.writes(b.Operand) {
				return nil, nil
			}
		}
	}
	return at, ts
}

// pays says running pr in each workgroup of cs moves no more words than a
// launch of pr holds d for: every workgroup reads pr's inputs whole before
// its own first load -- what it then reads of pr's outputs streamed beside
// its weights apart, so saves it no wait -- and pr's own reads and writes go.
// A workgroup making ts[i] rows of a form's capacity (rowSlice) reads those
// rows of pr's values and the whole of its weights, and a call launches the
// workgroups of the most rows its band runs (liveTiles).
func pays(pr *Kernel, cs []*Kernel, ts []int, d Device) bool {
	if d.Launch <= 0 {
		return true
	}
	words := func(b Buf) int64 { return (b.bytes() + 3) / 4 }
	var in, rows, out int64
	for _, b := range pr.Bufs {
		switch {
		case b.Kind == BufIn && b.Operand.Kind != OperandWeight && b.Operand.Kind != OperandVector:
			rows += words(b)
			in += words(b)
		case b.Kind == BufIn:
			in += words(b)
		case b.Kind == BufOut:
			out += words(b)
		}
	}
	extra := -in - out
	if R := int64(pr.Capacity); R > 0 && d.SplitRows > 0 && int64(d.SplitRows) < R && slices.Max(ts) > 0 {
		// The band's calls run pr's rows alone.
		extra = -(in - rows) - (rows+out)*int64(d.SplitRows)/R
	}
	for i, c := range cs {
		if t := ts[i]; t > 0 {
			R := int64(c.Capacity)
			extra += int64(c.Elements()/c.Space[0]*liveTiles(c, t, d)) * (in - rows + rows*int64(t)/R)
			continue
		}
		extra += int64(c.Elements()) * in
	}
	return extra <= int64(d.Launch)
}

// fits says producer pr runs in kernel c's workgroups: a producer with no
// facts about its space, the kernel the two make within Words. Where both
// are of a form's capacity, a workgroup of c makes the rows it reads
// (rowSlice): a workgroup producer once a row, a producer of threads over
// the rows' elements. t is those rows, 0 for the whole of pr.
func (p Prologue) fits(pr, c *Kernel, d Device) (t int, ok bool) {
	if !c.Work || c.Group <= 0 || c.Kind == PrimMatrix || pr.Positions != nil || pr.Heads != nil || pr.Quarter != nil || pr.Rows != 0 || pr.Clamp != 0 ||
		pr.Seq != nil || len(pr.Args) > 0 || len(pr.Ptrs) > 0 || pr.Part != c.Part || pr.Of != c.Of {
		return 0, false
	}
	t = rowSlice(pr, c)
	copies := 1
	shuffles, exchanges, whole := false, false, false
	for _, nd := range pr.Nodes {
		switch nd.Op {
		case OpFlat, OpThread:
			return 0, false
		case OpGroupSum, OpGroupMax:
			whole = true
		case OpShuffle:
			shuffles = true
		case OpExchange:
			exchanges = true
		}
	}
	// A combine by lanes needs the consumer's warps whole.
	if shuffles && (d.warp() == 0 || c.Group%d.warp() != 0) {
		return 0, false
	}
	if pr.Work {
		switch {
		case t > 0:
			copies = t
		case pr.Elements() != 1:
			return 0, false
		}
		for li, l := range pr.Loops {
			switch {
			case l.Parent < 0 && l.Spread:
				if exchanges && l.Trip > c.Group {
					return 0, false
				}
			case l.Parent >= 0 && pr.Loops[l.Parent].Parent < 0 && pr.Loops[l.Parent].Spread && l.Kept && l.Count > 0 && len(pr.foldsOf(li)) == 0:
			default:
				return 0, false
			}
		}
		for _, st := range pr.Stores {
			if st.Run {
				return 0, false
			}
		}
	} else {
		n := pr.Elements()
		if t > 0 {
			n = n / c.Capacity * t
		}
		if len(pr.Loops) > 0 || exchanges && n > c.Group || shuffles && n%d.warp() != 0 {
			return 0, false
		}
	}
	// A value stored at a computed index -- a scatter -- has no shape for
	// the consumer's reads at coordinates to lay its workgroup array out by.
	for _, st := range pr.Stores {
		if st.Ax == nil && readsShaped(c, pr.Bufs[st.Buf].Operand) {
			return 0, false
		}
	}
	words, read := 0, false
	for _, b := range c.Bufs {
		if b.Kind == BufShared {
			words += (b.Size*ElemBytes(b) + 3) / 4
		}
	}
	// The lowering gives each group sum, maximum and exchange an array of
	// the workgroup's width (lowergpu): they share the workgroup's memory,
	// each copy of a producer made a row at a time its own.
	for i, k := range []*Kernel{c, pr} {
		for _, nd := range k.Nodes {
			if nd.Op == OpGroupSum || nd.Op == OpGroupMax || nd.Op == OpExchange {
				words += c.Group * max(1, i*copies)
			}
		}
	}
	for _, b := range pr.Bufs {
		switch {
		case b.Kind == BufShared:
			words += copies * ((b.Size*ElemBytes(b) + 3) / 4)
		case b.Kind == BufOut && b.Operand.Kind == OperandTable:
			// A table it stores -- a history's pool -- is state the
			// consumer reads beyond what the producer writes: other
			// positions' rows, which a workgroup copy would not hold.
			return 0, false
		case b.Kind != BufOut:
		case readsOperand(pr, b.Operand):
			// An output the producer reads back stays where it reads it.
			return 0, false
		case readsOperand(c, b.Operand):
			n := b.bytes()
			if n == 0 || !sameShapeRead(c, b) {
				return 0, false
			}
			if t > 0 {
				n = n / int64(c.Capacity) * int64(t)
			}
			words += int((n + 3) / 4)
			read = true
		}
	}
	// The device's workgroup memory bounds it as the lowering does: Metal's
	// is 32 KiB, under the profile's words.
	gs := d.groupShared()
	fits := words <= p.Words && (gs <= 0 || 4*words <= gs)
	if !read || !fits {
		return 0, false
	}
	if t > 0 {
		ok = slicedRows(pr, c, t)
	} else {
		ok = !readsASlice(pr, c) || !pr.Work && p.Redundant >= c.groups()
	}
	groups := c.groups()
	if t > 0 {
		groups = groups / c.Space[0] * liveTiles(c, t, d)
	}
	return t, ok && (!whole || oneWave(groups, c.Group, 4*words, d) && p.short(pr, c))
}

// readsASlice says a workgroup of c reads only part of what pr writes: a
// load of it whose index differs between c's first and last workgroups,
// each thread at its first trip, so every workgroup making the whole of it
// repeats the producer's work for parts it never reads.
func readsASlice(pr, c *Kernel) bool {
	last := map[int]uint32{}
	for a, x := range c.Space {
		last[a] = uint32(x - 1)
	}
	for _, nd := range c.Nodes {
		if nd.Op != OpLoad || nd.Ax != nil {
			continue
		}
		for _, x := range pr.Bufs {
			if x.Kind != BufOut || x.Operand != c.Bufs[nd.Buf].Operand {
				continue
			}
			lo, ok0 := c.intAt(nd.A, nil)
			hi, ok1 := c.intAt(nd.A, last)
			if ok0 && ok1 && lo != hi {
				return true
			}
		}
	}
	return false
}

// intAt is node i's u32 value at the coordinates coord gives (zero where
// absent), every thread and trip at zero; false where it reads anything
// else.
func (k *Kernel) intAt(i int, coord map[int]uint32) (uint32, bool) {
	nd := k.Nodes[i]
	switch nd.Op {
	case OpConst:
		return uint32(nd.Imm), true
	case OpCoord:
		return coord[nd.A], true
	case OpThread, OpIter:
		return 0, true
	}
	a, ok := k.intAt(nd.A, coord)
	if !ok {
		return 0, false
	}
	b, ok := k.intAt(nd.B, coord)
	if !ok {
		return 0, false
	}
	switch nd.Op {
	case OpAdd:
		return a + b, true
	case OpSub:
		return a - b, true
	case OpMul:
		return a * b, true
	case OpDiv:
		if b == 0 {
			return 0, false
		}
		return a / b, true
	case OpRem:
		if b == 0 {
			return 0, false
		}
		return a % b, true
	case OpMin:
		return min(a, b), true
	case OpMax:
		return max(a, b), true
	case OpShl:
		return a << (b & 31), true
	case OpShr:
		return a >> (b & 31), true
	case OpAnd:
		return a & b, true
	case OpOr:
		return a | b, true
	case OpXor:
		return a ^ b, true
	}
	return 0, false
}

// short says each of pr's spread loops takes at most Trips trips a thread
// of c.
func (p Prologue) short(pr, c *Kernel) bool {
	for _, l := range pr.Loops {
		if l.Parent < 0 && l.Spread && (l.Trip+c.Group-1)/c.Group > p.Trips {
			return false
		}
	}
	return true
}

// oneWave says the device holds g workgroups of group threads at once,
// each taking shared bytes, with registers past those of a full unit's threads for the
// producer's values: a reduction over the workgroup run in each of them is
// paid once, not once a wave.
func oneWave(g, group, shared int, d Device) bool {
	if d.Units <= 0 || d.Slots <= 0 || group <= 0 {
		return false
	}
	per := (g + d.Units - 1) / d.Units
	return per*group < d.Slots/d.Units && (d.Shared <= 0 || per*shared <= d.Shared)
}

// readsOperand says k reads operand o.
func readsOperand(k *Kernel, o Operand) bool {
	for _, b := range k.Bufs {
		if b.Kind == BufIn && b.Operand == o {
			return true
		}
	}
	return false
}

// sameShapeRead says every load of k of producer buffer b's operand reads
// b's elements, and every one at coordinates is at b's shape: the workgroup
// array is laid out by b's. A view of its words as halves is not.
func sameShapeRead(k *Kernel, b Buf) bool {
	for _, nd := range k.Nodes {
		x := k.Bufs[nd.Buf]
		if nd.Op != OpLoad || x.Operand != b.Operand {
			continue
		}
		if x.Half != b.Half || x.BF16 != b.BF16 || x.Byte != b.Byte || nd.Ax != nil && !slices.Equal(x.Shape, b.Shape) {
			return false
		}
	}
	return true
}

// readsShaped says k loads operand o at coordinates of its shape.
func readsShaped(k *Kernel, o Operand) bool {
	for _, nd := range k.Nodes {
		if nd.Op == OpLoad && nd.Ax != nil && k.Bufs[nd.Buf].Operand == o {
			return true
		}
	}
	return false
}

// merge is c with pr run first in each of its workgroups: the whole of it
// where t is 0, else the t rows of a form's capacity c's leading coordinate
// holds (rowSlice), its workgroup arrays those rows alone.
func (p Prologue) merge(pr, c *Kernel, d Device, t int) *Kernel {
	k := c.clone()
	lead := k.lead(p.Lead)
	k.Passes = append(append([]string(nil), c.Passes...), p.Name())
	R := c.Capacity
	base, made := -1, -1
	if t > 0 {
		base, made = k.sliceBase(t), k.sliceBase(t)
		switch {
		case p.Skew:
			made = k.bin(OpAdd, ir.U32, made, k.u32(t))
		case p.FirstRows:
			made = k.u32(0)
		}
	}
	// What c reads of pr is workgroup memory: its buffer, and pr's stores
	// to it, one slot of k. A slice's holds its rows, each element at its
	// place less the slice's first row's.
	shared := map[Operand]int{}
	from, fromMade := map[int]int{}, map[int]int{}
	for bi, b := range k.Bufs {
		if _, ok := shared[b.Operand]; ok || b.Kind != BufIn {
			continue
		}
		for _, x := range pr.Bufs {
			if x.Kind == BufOut && x.Operand == b.Operand {
				b.Kind, b.Size = BufShared, int(x.bytes()/int64(ElemBytes(x)))
				b.Shape, b.Extent = x.Shape, x.Extent
				if t > 0 {
					b.Size = b.Size / R * t
					if b.Shape != nil {
						b.Shape = slices.Clone(b.Shape)
						b.Shape[0] = t
					}
					if b.Extent > 0 {
						b.Extent = b.Extent / R * t
					}
					from[bi] = k.bin(OpMul, ir.U32, base, k.u32(rowStride(x, R)))
					fromMade[bi] = k.bin(OpMul, ir.U32, made, k.u32(rowStride(x, R)))
				}
				k.Bufs[bi] = b
				shared[b.Operand] = bi
			}
		}
	}
	// One array an output: c's other buffers of it -- a gather's flat
	// reads beside reads at coordinates -- read the array the producer fills.
	for i, nd := range k.Nodes {
		if nd.Op != OpLoad || k.Bufs[nd.Buf].Kind != BufIn {
			continue
		}
		if at, ok := shared[k.Bufs[nd.Buf].Operand]; ok {
			k.Nodes[i].Buf = at
		}
	}
	if t > 0 {
		k.slicedLoads(from, base)
	}
	// A value the graph hands back is stored whole as well: every workgroup
	// makes the same words, and the caller reads them past every kernel.
	bufOf, heldOf := make([]int, len(pr.Bufs)), make([]int, len(pr.Bufs))
	for i, b := range pr.Bufs {
		heldOf[i] = -1
		if b.Kind == BufOut && b.Operand.Out {
			heldOf[i] = k.bufLike(b)
		}
		switch {
		case b.Kind == BufOut:
			if at, ok := shared[b.Operand]; ok {
				bufOf[i] = at
			} else {
				bufOf[i] = heldOf[i]
			}
		case b.Kind == BufShared && pr.Work && t > 0:
			bufOf[i] = -1
		case b.Kind == BufShared:
			bufOf[i] = k.buf(b)
		default:
			bufOf[i] = k.bufLike(b)
		}
	}
	var first []Store
	if pr.Work && t > 0 {
		// A workgroup a row: a copy a row of the slice, each with arrays of
		// its own.
		for j := range t {
			own := slices.Clone(bufOf)
			for i, b := range pr.Bufs {
				if b.Kind == BufShared {
					own[i] = k.buf(b)
				}
			}
			row := k.bin(OpAdd, ir.U32, made, k.u32(j))
			first = append(first, p.copyInto(k, pr, d, []int{row}, own, heldOf, -1, -1, fromMade, made)...)
		}
	} else {
		first = p.copyInto(k, pr, d, nil, bufOf, heldOf, t, R, fromMade, made)
	}
	// What the producer wrote is seen by every thread before the kernel's
	// own body reads it.
	first = append(first, Store{Barrier: true, At: -1})
	k.Stores = append(append(lead, first...), k.Stores...)
	return k
}

// slicedLoads reads each load of a slice's array (from, its buffers'
// first-row offsets) at its place less the slice's first row's: at
// coordinates the row less base, flat the index less its offset.
func (k *Kernel) slicedLoads(from map[int]int, base int) {
	for i := range k.Nodes {
		nd := k.Nodes[i]
		off, ok := from[nd.Buf]
		if nd.Op != OpLoad || !ok {
			continue
		}
		if nd.Ax != nil {
			ax := slices.Clone(nd.Ax)
			ax[0] = k.bin(OpSub, ir.U32, ax[0], base)
			k.Nodes[i].Ax = ax
			continue
		}
		k.Nodes[i].A = k.bin(OpSub, ir.U32, nd.A, off)
	}
}

// copyInto adds producer pr's loops, nodes and stores to k, its buffers at
// bufOf (heldOf for an output also stored whole), and is the stores. coord,
// where set, is its coordinates' nodes: a workgroup producer's. Else a
// workgroup producer of one element runs at coordinate 0, and a producer of
// threads as a spread loop over its elements -- where t is set, the t rows
// of a capacity of R rows from row base. A store to a slice's array (from)
// is at its place less the slice's first row's.
func (p Prologue) copyInto(k, pr *Kernel, d Device, coord, bufOf, heldOf []int, t, R int, from map[int]int, base int) []Store {
	// A producer of threads is a spread loop over its elements, its stores
	// in a guard of the real ones where they come in whole warps. There the
	// element is the guard's iteration, so a warp past the last element
	// skips the work -- unless it exchanges through workgroup slots, which
	// every thread meets, a surplus one at the last element.
	wrap, guard, raw := -1, -1, -1
	switch {
	case coord != nil:
	case pr.Work:
		coord = make([]int, len(pr.Space))
		for a := range coord {
			coord[a] = k.u32(0)
		}
	default:
		coord = make([]int, len(pr.Space))
		n := pr.Elements()
		if t > 0 {
			n = n / R * t
		}
		wrap = k.loop(n, -1)
		k.Loops[wrap].Spread = true
		raw = k.add(Node{Op: OpIter, At: wrap, Type: ir.U32})
		rest := -1
		if w := d.warp(); w > 0 && n%w == 0 && k.Group%w == 0 {
			guard = k.loop(1, wrap)
			in := k.add(Node{Op: OpLess, Type: ir.Pred, A: raw, B: k.u32(n)})
			count := k.add(Node{Op: OpSelect, Type: ir.U32, A: in, B: k.u32(1), C: k.u32(0)})
			k.Loops[guard].Count, k.Loops[guard].Kept = count+1, true
			exchanges := false
			for _, nd := range pr.Nodes {
				exchanges = exchanges || nd.Op == OpExchange
			}
			if !exchanges {
				rest = k.bin(OpAdd, ir.U32, raw, k.add(Node{Op: OpIter, At: guard, Type: ir.U32}))
			}
		}
		if rest < 0 {
			rest = k.bin(OpMin, ir.U32, raw, k.u32(n-1))
		}
		if t > 0 {
			rest = k.bin(OpAdd, ir.U32, rest, k.bin(OpMul, ir.U32, base, k.u32(pr.Elements()/R)))
		}
		for a := len(pr.Space) - 1; a >= 0; a-- {
			switch ext := pr.Space[a]; {
			case ext == 1:
				coord[a] = k.u32(0)
			case a == 0:
				coord[a] = rest
			default:
				coord[a] = k.bin(OpRem, ir.U32, rest, k.u32(ext))
				rest = k.bin(OpDiv, ir.U32, rest, k.u32(ext))
			}
		}
	}
	loopOf := make([]int, len(pr.Loops))
	for i, l := range pr.Loops {
		if l.Parent >= 0 {
			l.Parent = loopOf[l.Parent]
		}
		if l.Of > 0 {
			l.Of = loopOf[l.Of-1] + 1
		}
		cs := make([]Cursor, len(l.Cursors))
		for j, cu := range l.Cursors {
			cu.Buf = bufOf[cu.Buf]
			cs[j] = cu
		}
		l.Cursors = cs
		loopOf[i] = len(k.Loops)
		k.Loops = append(k.Loops, l)
	}
	nodeOf := make([]int, len(pr.Nodes))
	for i := range nodeOf {
		nodeOf[i] = -1
	}
	var walk func(i int) int
	walk = func(i int) int {
		if nodeOf[i] >= 0 {
			return nodeOf[i]
		}
		nd := pr.Nodes[i]
		if nd.Op == OpCoord {
			nodeOf[i] = coord[nd.A]
			return nodeOf[i]
		}
		if nd.Op == OpIter || nd.Op == OpFold {
			nd.At = loopOf[nd.At]
		}
		if nd.Op.readsBuf() {
			nd.Buf = bufOf[nd.Buf]
		}
		nodeOf[i] = k.add(Node{})
		k.mapOperands(&nd, walk)
		k.Nodes[nodeOf[i]] = nd
		return nodeOf[i]
	}
	ref := func(v int) int {
		if v > 0 {
			return walk(v-1) + 1
		}
		return v
	}
	for i, l := range pr.Loops {
		at := &k.Loops[loopOf[i]]
		at.Count, at.Span, at.End, at.Elem = ref(l.Count), ref(l.Span), ref(l.End), ref(l.Elem)
	}
	var first []Store
	for si, st := range pr.Stores {
		if !st.Barrier && bufOf[st.Buf] < 0 {
			continue
		}
		held := !st.Barrier && heldOf[st.Buf] >= 0 && heldOf[st.Buf] != bufOf[st.Buf]
		// The producer's own last barrier is the one the pass puts after it.
		if st.Barrier && st.At == -1 && si == len(pr.Stores)-1 {
			continue
		}
		ns := Store{Barrier: st.Barrier, At: st.At, Narrow: st.Narrow}
		switch {
		case st.At >= 0:
			ns.At = loopOf[st.At]
		case guard >= 0:
			ns.At = guard
		case wrap >= 0:
			ns.At = wrap
		}
		if !st.Barrier {
			ns.Buf, ns.Val = bufOf[st.Buf], walk(st.Val)
			// The flat index is read even beside coordinates: it is the
			// kernel's node, not a stranger's.
			ns.Ix = walk(st.Ix)
			for _, a := range st.Ax {
				ns.Ax = append(ns.Ax, walk(a))
			}
			if off, ok := from[ns.Buf]; ok {
				if ns.Ax != nil {
					ns.Ax[0] = k.bin(OpSub, ir.U32, ns.Ax[0], base)
				} else {
					ns.Ix = k.bin(OpSub, ir.U32, ns.Ix, off)
				}
			}
		}
		first = append(first, ns)
		if held {
			whole := ns
			whole.Buf, whole.Ax = heldOf[st.Buf], slices.Clone(ns.Ax)
			first = append(first, whole)
		}
	}
	return first
}

// lead is up to n touches of the weight words each of k's threads reads
// first: each weight load whose index is arithmetic of the thread, the
// workgroup and the trip of one loop of fixed trips, at that loop's trips
// in order. A loop in a guard -- a sibling's, run by its own workgroups --
// takes its touches in a guard of the same count.
func (k *Kernel) lead(n int) []Store {
	if n <= 0 {
		return nil
	}
	guardOf := func(l Loop) (int, bool) {
		if l.Parent < 0 {
			return -1, true
		}
		g := k.Loops[l.Parent]
		return l.Parent, g.Parent < 0 && g.Kept && g.Trip == 1 && g.Count > 0 && !g.Spread && !g.Range
	}
	type site struct{ load, loop, guard int }
	var sites []site
	for i, nd := range k.Nodes {
		if nd.Op != OpLoad || nd.Ax != nil || k.Bufs[nd.Buf].Operand.Kind != OperandWeight {
			continue
		}
		loop, ok := -1, true
		var walk func(v int)
		walk = func(v int) {
			x := k.Nodes[v]
			switch x.Op {
			case OpConst, OpCoord, OpThread:
				return
			case OpIter:
				l := k.Loops[x.At]
				_, guarded := guardOf(l)
				if loop >= 0 && loop != x.At || !guarded || l.Count != 0 || l.Spread || l.Range || l.Lanes != 0 || l.Copies != 0 || l.Wide != 0 || len(l.Cursors) > 0 {
					ok = false
				}
				loop = x.At
				return
			case OpAdd, OpSub, OpMul, OpDiv, OpRem, OpMin, OpMax, OpShl, OpShr, OpAnd, OpOr, OpXor:
			default:
				ok = false
				return
			}
			for a := range k.Reads(&x) {
				walk(a)
			}
		}
		walk(nd.A)
		if !ok {
			continue
		}
		g := -1
		if loop >= 0 {
			g, _ = guardOf(k.Loops[loop])
		}
		sites = append(sites, site{i, loop, g})
	}
	var out []Store
	type word struct {
		buf, ix int
		imm     int64
		trip    int
	}
	guards := map[int]int{}
	taken := map[int]int{}
	seen := map[word]bool{}
	for t := 0; ; t++ {
		more := false
		for _, s := range sites {
			if taken[s.guard] == n || s.loop < 0 && t > 0 || s.loop >= 0 && t >= k.Loops[s.loop].Trip {
				continue
			}
			more = true
			nd := k.Nodes[s.load]
			if w := (word{nd.Buf, nd.A, nd.Imm, t}); seen[w] {
				continue
			} else {
				seen[w] = true
			}
			memo := map[int]int{}
			var at func(v int) int
			at = func(v int) int {
				if r, ok := memo[v]; ok {
					return r
				}
				x := k.Nodes[v]
				r := v
				switch {
				case x.Op == OpIter:
					r = k.u32(t)
				case x.Op != OpConst && x.Op != OpCoord && x.Op != OpThread && s.loop >= 0 && k.Varies(v, s.loop):
					k.mapOperands(&x, at)
					r = k.add(x)
				}
				memo[v] = r
				return r
			}
			ix := at(nd.A)
			if nd.Imm != 0 {
				ix = k.bin(OpAdd, ir.U32, ix, k.u32(int(nd.Imm)))
			}
			st := Store{Buf: nd.Buf, Ix: ix, Val: ix, At: -1, Touch: true}
			if s.guard >= 0 {
				g, ok := guards[s.guard]
				if !ok {
					g = k.loop(1, -1)
					k.Loops[g].Kept, k.Loops[g].Count = true, k.Loops[s.guard].Count
					guards[s.guard] = g
				}
				st.At = g
			}
			out = append(out, st)
			taken[s.guard]++
		}
		if !more {
			break
		}
	}
	return out
}
