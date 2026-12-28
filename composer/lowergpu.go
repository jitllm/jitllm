package composer

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/jitllm/jitllm/composer/ir"
)

// gpuLowering lowers a kernel to the GPU IR. Poison writes NaN into every
// workgroup array before the kernel's first use of it (RULE 13): workgroup
// memory holds whatever earlier work left there, so a read of a slot no
// thread wrote is reproducible only poisoned.
//
// Label names each entry point for the graph values it reads and writes
// (kernelLabel), so a profile by kernel name reads as operations; the name
// then differs between kernels whose code is the same.
type gpuLowering struct {
	Poison bool
	Label  bool
}

func (gpuLowering) lowersAlone() {}

func (g gpuLowering) Lower(n *Kernel, d Device) (Lowered, error) {
	if n.Group <= 0 {
		return Lowered{}, fmt.Errorf("no workgroup: the profile binds none")
	}
	if s, g := sharedBytes(n), d.groupShared(); s > 0 && g <= 0 {
		return Lowered{}, fmt.Errorf("%s holds %d bytes of workgroup memory, and the device states none a workgroup may declare (Device.GroupShared; %s)", n.Name, s, sharedParts(n))
	} else if s > g {
		return Lowered{}, fmt.Errorf("%s holds %d bytes of workgroup memory, past the device's %d (%s; passes %v)", n.Name, s, g, sharedParts(n), n.Passes)
	}
	name := n.Name
	if g.Label {
		name = kernelLabel(n)
	}
	e := &lowerer{n: n, b: ir.New(entryName(name), [3]int{n.Group, 1, 1}), poison: g.Poison, lanes: d.Lanes, fragment: d.Fragment}
	if d.VectorLoads {
		e.vectorGroups()
	}
	k, err := e.run()
	if err == nil {
		// At least one: the bound holds a thread's registers to what the
		// workgroup it launches at can have.
		k.Resident = max(resident(n, d), 1)
		if n.Resident > 0 {
			k.Resident = n.Resident
		}
	}
	if err == nil {
		// Held to the IR's invariants where it is formed, not first where a
		// backend compiles it.
		err = k.Validate()
	}
	return Lowered{GPU: k}, err
}

// resident is how many of n's workgroups each of the device's units must
// hold at once for a launch to run in one wave, where its workgroups
// outnumber the units and that many fit one -- their threads in its slots
// and, where the device states it, their workgroup memory in its own; 0
// where one wave needs no bound or cannot have one.
func resident(n *Kernel, d Device) int {
	g := n.groups()
	if d.Units <= 0 || d.Slots <= 0 || n.Group <= 0 || g <= d.Units {
		return 0
	}
	per := (g + d.Units - 1) / d.Units
	if per*n.Group > d.Slots/d.Units || d.Shared > 0 && per*sharedBytes(n) > d.Shared {
		return 0
	}
	return per
}

// sharedBytes is the workgroup memory a workgroup of n holds: the arrays
// it declares -- those an access names (bufsNamed: a plane Stage moved its
// accesses off is declared nowhere) -- and a slot a thread for each combine
// over the workgroup. sharedParts names what sharedBytes counts: each
// array's bytes, then the group reductions' rows.
func sharedParts(n *Kernel) string {
	var parts []string
	named := n.bufsNamed()
	for i, bf := range n.Bufs {
		if bf.Kind == BufShared && named[i] {
			parts = append(parts, strings.TrimSpace(fmt.Sprintf("%s %d", bf.Operand.Name, 4*bf.Size)))
		}
	}
	for _, nd := range n.Nodes {
		if nd.Op == OpGroupSum || nd.Op == OpGroupMax || nd.Op == OpExchange {
			parts = append(parts, fmt.Sprintf("a group %s's %d", nd.Op, 4*n.Group))
		}
	}
	return strings.Join(parts, ", ")
}

func sharedBytes(n *Kernel) int {
	b := 0
	named := n.bufsNamed()
	for i, bf := range n.Bufs {
		if bf.Kind == BufShared && named[i] {
			b += 4 * bf.Size
		}
	}
	for _, nd := range n.Nodes {
		if nd.Op == OpGroupSum || nd.Op == OpGroupMax || nd.Op == OpExchange {
			b += 4 * n.Group
		}
	}
	return b
}

// kernelLabel is n's name followed by the weights it reads and the values it
// stores, each by its graph name, a block's index dropped so every block's
// kernels of one operation share a label, then its workgroups, their width
// and the passes that formed it.
func kernelLabel(n *Kernel) string {
	var in, out []string
	seen := map[string]bool{}
	blockIndex := regexp.MustCompile(`(blk|layers?|blocks?)[._]\d+[._]?`)
	for _, b := range n.Bufs {
		o := b.Operand
		if o.Name == "" || seen[o.Name+fmt.Sprint(b.Kind)] {
			continue
		}
		seen[o.Name+fmt.Sprint(b.Kind)] = true
		nm := blockIndex.ReplaceAllString(o.Name, "")
		switch {
		case b.Kind == BufOut:
			out = append(out, nm)
		case o.Kind == OperandWeight || o.Kind == OperandVector:
			in = append(in, nm)
		}
	}
	return fmt.Sprintf("%s@%s>%s#%dx%d:%s", n.Name, strings.Join(in, ","), strings.Join(out, ","), n.groups(), n.Group, strings.Join(n.Passes, "."))
}

// entryName is a kernel's name as a backend's entry point can carry it:
// letters, digits and underscores, every other character an underscore,
// and not led by a digit.
func entryName(name string) string {
	out := strings.Map(func(r rune) rune {
		if r == '_' || 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z' || '0' <= r && r <= '9' {
			return r
		}
		return '_'
	}, name)
	if out == "" || '0' <= out[0] && out[0] <= '9' {
		out = "k" + out
	}
	return out
}

type lowerer struct {
	n      *Kernel
	b      *ir.Builder
	poison bool
	// lanes is the subgroup the device guarantees (Device.Lanes).
	lanes int
	// vec is the loads read four words an access (vectorGroups).
	vec map[int]vecLoad
	// vecStore is each 16-byte store's first store and its run.
	vecStore map[int][4]int
	// mma is each OpMMA's result.
	mma      map[int][]ir.Value
	fragment ir.MMAShape
	params   []ir.Value
	val      []ir.Value
	home     []int
	coords   []ir.Value
	flat     ir.Value
	shared   map[int]ir.Value
	open     []int
	iter     map[int]ir.Value
	phi      map[int]ir.Value
	done     []bool
	// stamp marks the nodes the walk numbered cur has been to (body), kept
	// across the lowering's walks so none builds a set.
	stamp []int32
	cur   int32
	// stored marks each store emitted: one no loop reached is a kernel
	// the lowering cannot place, never a store left out.
	stored []bool
	err    error
}

func (e *lowerer) run() (*ir.Kernel, error) {
	n, b := e.n, e.b
	e.val = make([]ir.Value, len(n.Nodes))
	e.done = make([]bool, len(n.Loops))
	e.stored = make([]bool, len(n.Stores))
	e.iter, e.phi, e.shared = map[int]ir.Value{}, map[int]ir.Value{}, map[int]ir.Value{}
	e.homes()
	named, reached := n.bufsNamed(), n.BufsReached()
	for i, bf := range n.Bufs {
		if bf.Kind == BufShared {
			// A plane no access names any more (Stage moves its accesses to
			// its own) is declared nowhere: its memory is the occupancy's.
			var v ir.Value
			if named[i] {
				v = b.Shared(fmt.Sprintf("s%d", i), bf.Elem, bf.Size)
			}
			e.params = append(e.params, v)
			continue
		}
		if !reached[i] {
			e.params = append(e.params, 0)
			continue
		}
		e.params = append(e.params, b.Param(fmt.Sprintf("p%d", i), bf.Elem))
	}
	// A group a subgroup's shuffles reduce whole reads no workgroup array.
	butterflies := e.lanes >= ir.SubgroupLanes && n.Group <= ir.SubgroupLanes
	for i, nd := range n.Nodes {
		if nd.Op == OpExchange || (nd.Op == OpGroupSum || nd.Op == OpGroupMax) && !butterflies {
			e.shared[i] = b.Shared(fmt.Sprintf("r%d", i), ir.F32, n.Group)
		}
	}
	if e.poison {
		e.poisonShared()
	}
	var flat ir.Value
	if n.Work && len(n.Space) > 1 {
		e.coords = e.workCoords()
	} else if n.Work && n.Clamp > 0 {
		flat = b.Min(ir.U32, b.CTAID(), b.Sub(ir.U32, e.get(n.Clamp-1), b.Const(ir.U32, 1)))
	} else if n.Work {
		flat = b.Min(ir.U32, b.CTAID(), b.Const(ir.U32, int64(n.Elements()-1)))
	} else {
		flat = b.Add(ir.U32, b.Mul(ir.U32, b.CTAID(), b.NTID()), b.TID())
		e.flat = flat
		switch {
		case n.Clamp > 0 && n.Spans > 1:
			e.fail("a launch held to a run-time count sums runs of %d", n.Spans)
		case n.Clamp > 0:
			flat = b.Min(ir.U32, flat, b.Sub(ir.U32, e.get(n.Clamp-1), b.Const(ir.U32, 1)))
		case n.Spans > 1:
			// A surplus thread takes its own place in the last run, so the
			// runs it sums with are that run's threads and their duplicates.
			last := b.Add(ir.U32, b.Const(ir.U32, int64(n.Elements()-n.Spans)), b.And(ir.U32, flat, b.Const(ir.U32, int64(n.Spans-1))))
			flat = b.Min(ir.U32, flat, last)
		default:
			flat = b.Min(ir.U32, flat, b.Const(ir.U32, int64(n.Elements()-1)))
		}
	}
	if e.coords == nil {
		e.coords = make([]ir.Value, len(n.Space))
		rest := flat
		lead := make([]int, len(n.Space)+1)
		lead[0] = 1
		for d, x := range n.Space {
			lead[d+1] = lead[d] * x
		}
		for d := len(n.Space) - 1; d > 0; d-- {
			if n.Space[d] == 1 {
				e.coords[d] = b.Const(ir.U32, 0)
				continue
			}
			if lead[d] == 1 {
				e.coords[d] = rest
				rest = b.Const(ir.U32, 0)
				continue
			}
			ext := b.Const(ir.U32, int64(n.Space[d]))
			e.coords[d] = b.Rem(ir.U32, rest, ext)
			rest = b.Div(ir.U32, rest, ext)
		}
		if len(n.Space) > 0 {
			e.coords[0] = rest
			if n.Space[0] == 1 {
				e.coords[0] = b.Const(ir.U32, 0)
			}
		}
	}
	for si, st := range n.Stores {
		switch {
		case st.At >= 0:
			// A store in a nested loop is its outermost loop's.
			if c := e.childOf(st.At, -1); !e.done[c] {
				e.lowerLoop(c)
			}
		case st.Barrier:
			b.Barrier()
		case st.Gate:
			b.Gate(e.params[st.Buf], e.params[st.Bell], e.get(st.Val), st.Flag, st.Bound)
			e.stored[si] = true
		default:
			e.store(si, st)
		}
	}
	for si, st := range n.Stores {
		if !st.Barrier && !st.Run && !e.stored[si] {
			e.fail("store %d (at loop %d) was never emitted", si, st.At)
		}
	}
	if e.err != nil {
		return nil, e.err
	}
	return b.Done()
}

// workCoords is a workgroup's coordinates from its index: an axis of one
// extent zero, the outermost other axis held to its extent, the rest its
// remainders.
//
// A split's workgroups whose partitions a launch takes by the call's
// history (Kernel.Parts) number the partition slowest, its rows and heads
// the call's (Clamp) or every one: a launch of a call's first partitions
// is whole, and a surplus workgroup takes the last partition.
func (e *lowerer) workCoords() []ir.Value {
	n, b := e.n, e.b
	space := n.Space
	c := make([]ir.Value, len(space))
	rest := b.CTAID()
	if last := len(space) - 1; len(n.Parts.Count) > 0 && last > 0 {
		inner := 1
		for _, x := range space[:last] {
			inner *= x
		}
		per := b.Const(ir.U32, int64(inner))
		if n.Clamp > 0 {
			per = e.get(n.Clamp - 1)
		}
		c[last] = b.Min(ir.U32, b.Div(ir.U32, rest, per), b.Const(ir.U32, int64(space[last]-1)))
		rest = b.Rem(ir.U32, rest, per)
		space = space[:last]
	}
	outer := 0
	for outer < len(space)-1 && space[outer] == 1 {
		outer++
	}
	for d := len(space) - 1; d >= 0; d-- {
		ext := int64(space[d])
		switch {
		case ext == 1:
			c[d] = b.Const(ir.U32, 0)
		case d == outer:
			c[d] = b.Min(ir.U32, rest, b.Const(ir.U32, ext-1))
		default:
			c[d] = b.Rem(ir.U32, rest, b.Const(ir.U32, ext))
			rest = b.Div(ir.U32, rest, b.Const(ir.U32, ext))
		}
	}
	return c
}

func (e *lowerer) fail(format string, args ...any) {
	if e.err == nil {
		e.err = fmt.Errorf(format, args...)
	}
}

// homes is each node's loop: the deepest loop whose trips both reach it
// and change it. Everything else runs outside, after a loop where it reads
// the loop's folds.
func (e *lowerer) homes() {
	n := e.n
	e.home = make([]int, len(n.Nodes))
	depth := make([]int, len(n.Loops))
	for c := range n.Loops {
		for h := c; h >= 0; h = n.Loops[h].Parent {
			depth[c]++
		}
	}
	for i := range e.home {
		e.home[i] = -1
	}
	for i, nd := range n.Nodes {
		if nd.Op == OpIter || nd.Op == OpFold {
			e.home[i] = nd.At
		}
	}
	for c := range n.Loops {
		for _, i := range e.body(c) {
			if n.Nodes[i].Op == OpFold && n.Nodes[i].At == c || !n.Varies(i, c) {
				continue
			}
			if h := e.home[i]; h < 0 || depth[c] > depth[h] {
				e.home[i] = c
			}
		}
	}
}

func (e *lowerer) isOpen(c int) bool {
	for _, o := range e.open {
		if o == c {
			return true
		}
	}
	return false
}

// get is node i's value where the lowerer stands, its loop emitted first
// where it is a fold read after the loop.
func (e *lowerer) get(i int) ir.Value {
	nd := e.n.Nodes[i]
	if h := e.home[i]; h >= 0 && !e.isOpen(h) {
		p := e.n.Loops[h].Parent
		switch {
		case nd.Op == OpFold && e.done[h] && (p < 0 || e.isOpen(p)):
		case nd.Op == OpFold && p == e.innermost():
			e.lowerLoop(h)
		default:
			e.fail("node %d read outside its loop %d", i, h)
			return 0
		}
		return e.phi[i]
	}
	if e.val[i] != 0 {
		return e.val[i]
	}
	b := e.b
	var v ir.Value
	switch nd.Op {
	case OpConst:
		v = b.Const(nd.Type, nd.Imm)
	case OpCoord:
		v = e.coords[nd.A]
	case OpThread:
		v = e.thread()
	case OpFlat:
		v = e.flat
	case OpIter:
		v = e.iter[nd.At]
	case OpFold:
		v = e.phi[i]
	case OpLoad:
		ix := nd.A
		if vl, ok := e.vec[i]; ok {
			v = e.loadVector(i, vl)
			break
		}
		if nd.Ax != nil {
			v = b.Load(nd.Type, e.params[nd.Buf], e.flatten(nd.Buf, nd.Ax), nd.Imm)
			break
		}
		v = b.Load(nd.Type, e.params[nd.Buf], e.get(ix), nd.Imm)
	case OpBitcast:
		v = b.Bitcast(nd.Type, e.get(nd.A))
	case OpBroadcast:
		// A thread is one lane: its word is every lane's.
		v = e.get(nd.A)
	case OpSqrt:
		v = b.Sqrt(e.get(nd.A))
	case OpExp:
		v = b.Exp(e.get(nd.A))
	case OpCvtF32:
		v = b.CvtF32(e.get(nd.A))
	case OpCvtI32:
		v = b.CvtI32(e.get(nd.A))
	case OpFma:
		x, y, z := e.get(nd.A), e.get(nd.B), e.get(nd.C)
		v = b.Fma(x, y, z)
	case OpDot4:
		v = b.Dot4(e.get(nd.A), e.get(nd.B), e.get(nd.C))
	case OpDot4U:
		e.fail("node %d: a byte dot of unsigned bytes, which no device profile here asks of a GPU", i)
	case OpWidenHalf:
		v = b.CvtF16H(e.get(nd.A))
	case OpHalf:
		v = b.PackF16(e.get(nd.A), b.Const(ir.F32, 0))
	case OpLess:
		x, y := e.get(nd.A), e.get(nd.B)
		v = b.Lt(e.n.Nodes[nd.A].Type, x, y)
	case OpSelect:
		x, y, z := e.get(nd.A), e.get(nd.B), e.get(nd.C)
		v = b.Select(nd.Type, x, y, z)
	case OpGroupSum, OpGroupMax:
		v = e.groupReduce(i, e.get(nd.A), nd.Op == OpGroupMax)
	case OpExchange:
		v = e.exchange(i)
	case OpShuffle:
		v = b.ShuffleXor(nd.Type, e.get(nd.A), nd.Imm)
	case OpLocal:
		x := e.get(nd.A)
		if e.n.Work {
			v = b.Sub(ir.U32, x, b.Const(ir.U32, 0))
		} else {
			v = b.Sub(ir.U32, x, b.Mul(ir.U32, b.CTAID(), b.NTID()))
		}
	case OpAdd, OpSub, OpMul, OpDiv, OpRem, OpMin, OpMax, OpShl, OpShr, OpAnd, OpXor, OpOr:
		x, y := e.get(nd.A), e.get(nd.B)
		v = binary(b, nd.Op, nd.Type, x, y)
	case OpTileLoad:
		if nd.Imm&8 != 0 {
			v = b.TileLoadCollective(*nd.Tile, e.params[nd.Buf], e.get(nd.A), e.get(nd.B), nd.Imm&1 != 0)
		} else if nd.Imm&4 != 0 {
			v = b.TileLoadAligned8(*nd.Tile, e.params[nd.Buf], e.get(nd.A), e.get(nd.B), nd.Imm&1 != 0)
		} else if nd.Imm&2 != 0 {
			v = b.TileLoadAligned(*nd.Tile, e.params[nd.Buf], e.get(nd.A), e.get(nd.B), nd.Imm&1 != 0)
		} else {
			v = b.TileLoad(*nd.Tile, e.params[nd.Buf], e.get(nd.A), e.get(nd.B), nd.Imm&1 != 0)
		}
	case OpTileSplat:
		v = b.TileSplat(*nd.Tile, e.get(nd.A))
	case OpTileMMA:
		x, y, z := e.get(nd.A), e.get(nd.B), e.get(nd.C)
		v = b.TileMMA(x, y, z)
	case OpTileScale:
		v = b.TileScaleRows(e.get(nd.A), e.params[nd.Buf], e.get(nd.B))
	case OpTileScaleAdd:
		v = b.TileScaleRowsAdd(e.get(nd.A), e.params[nd.Buf], e.get(nd.B), e.get(nd.C))
	case OpMMA:
		vs := make([]ir.Value, len(nd.Ax))
		for j, a := range nd.Ax {
			vs[j] = e.get(a)
		}
		na, nb, _ := e.fragment.Frags()
		if e.mma == nil {
			e.mma = map[int][]ir.Value{}
		}
		e.mma[i] = b.MMA(e.fragment, vs[:na], vs[na:na+nb], vs[na+nb:])
		v = e.mma[i][0]
	case OpMMAGet:
		e.get(nd.A)
		v = e.mma[nd.A][nd.Imm]
	case OpSubF16x2:
		v = b.SubF16x2(e.get(nd.A), e.get(nd.B))
	case OpFmaF16x2:
		v = b.FmaF16x2(e.get(nd.A), e.get(nd.B), e.get(nd.C))
	case OpPackHalves:
		v = b.PackHalves(e.get(nd.A), e.get(nd.B), nd.Imm == 1)
	case OpBytes:
		v = e.bytes(i)
	default:
		e.fail("node %d: op %d", i, nd.Op)
		return 0
	}
	if nd.Op != OpIter && nd.Op != OpFold {
		e.val[i] = v
	}
	return v
}

// flatten is coordinates ax of buffer bf's shape as its flat index.
func (e *lowerer) flatten(bf int, ax []int) ir.Value {
	b, sh := e.b, e.n.Bufs[bf].Shape
	if len(ax) > len(sh) {
		e.fail("%s: %s read at %d coordinates of a shape of %d", e.n.Name, e.n.Bufs[bf].Operand.Name, len(ax), len(sh))
		return b.Const(ir.U32, 0)
	}
	ix := e.get(ax[0])
	for d := 1; d < len(ax); d++ {
		ix = b.Add(ir.U32, b.Mul(ir.U32, ix, b.Const(ir.U32, int64(sh[d]))), e.get(ax[d]))
	}
	return ix
}

// store is store si where the lowerer stands: a value at its index, or a
// collective tile at its view.
func (e *lowerer) store(si int, st Store) {
	b := e.b
	if e.stored[si] {
		return
	}
	if run, ok := e.vecStore[si]; ok {
		vs := make([]ir.Value, 4)
		for j, r := range run {
			vs[j] = e.get(e.n.Stores[r].Val)
			e.stored[r] = true
		}
		b.StoreV(e.params[st.Buf], e.get(st.Ix), 0, vs...)
		return
	}
	switch {
	case st.Touch:
		b.Prefetch(e.params[st.Buf], e.storeIndex(st))
	case st.Tile:
		b.TileStore(e.params[st.Buf], e.get(st.Ix), e.get(st.Stride), e.get(st.Val), st.Col)
	default:
		ix, v := e.storeIndex(st), e.get(st.Val)
		b.Store(e.params[st.Buf], ix, v, 0)
	}
	e.stored[si] = true
}

func (e *lowerer) storeIndex(st Store) ir.Value {
	if st.Ax != nil {
		return e.flatten(st.Buf, st.Ax)
	}
	return e.get(st.Ix)
}

// thread is the thread's index in its workgroup, read where it is used: a
// copy kept from the first use would be one a scope made, which the threads
// that skip the scope never set.
func (e *lowerer) thread() ir.Value { return e.b.TID() }

// groupReduce is x combined over the workgroup: a butterfly in each
// subgroup, each subgroup's result to its slot, and a butterfly over the
// slots. A device that does not guarantee the IR's subgroup combines with
// no shuffle: each thread's value to its slot, every slot read by each.
func (e *lowerer) groupReduce(i int, x ir.Value, max bool) ir.Value {
	b := e.b
	comb := func(p, q ir.Value) ir.Value {
		if max {
			return b.Max(ir.F32, p, q)
		}
		return b.Add(ir.F32, p, q)
	}
	// Inside a loop the next trip writes the slots again: every thread must
	// have read them first.
	reread := func(v ir.Value) ir.Value {
		if len(e.open) > 0 {
			b.Barrier()
		}
		return v
	}
	if e.lanes < ir.SubgroupLanes {
		sh := e.shared[i]
		b.Store(sh, e.thread(), x, 0)
		b.Barrier()
		acc := b.Load(ir.F32, sh, b.Const(ir.U32, 0), 0)
		if e.n.Group == 1 {
			return acc
		}
		one := b.Const(ir.U32, 1)
		b.Loop(int64(e.n.Group - 1))
		j := b.Phi(ir.U32, one)
		acc = b.Phi(ir.F32, acc)
		b.SetPhi(acc, comb(acc, b.Load(ir.F32, sh, j, 0)))
		b.SetPhi(j, b.Add(ir.U32, j, one))
		b.EndLoop()
		return reread(acc)
	}
	butterfly := func(v ir.Value) ir.Value {
		for m := ir.SubgroupLanes / 2; m >= 1; m /= 2 {
			v = comb(v, b.ShuffleXor(ir.F32, v, int64(m)))
		}
		return v
	}
	if e.n.Group <= ir.SubgroupLanes {
		return butterfly(x)
	}
	sh, tid := e.shared[i], e.thread()
	b.Store(sh, b.Shr(ir.U32, tid, b.Const(ir.U32, 5)), butterfly(x), 0)
	b.Barrier()
	lane := b.And(ir.U32, tid, b.Const(ir.U32, ir.SubgroupLanes-1))
	warps := (e.n.Group + ir.SubgroupLanes - 1) / ir.SubgroupLanes
	if warps >= ir.SubgroupLanes {
		return reread(butterfly(b.Load(ir.F32, sh, lane, 0)))
	}
	// Only the workgroup's warps wrote a slot: a lane past them reads the
	// last one written (a maximum's identity) or adds nothing.
	v := b.Load(ir.F32, sh, b.Min(ir.U32, lane, b.Const(ir.U32, int64(warps-1))), 0)
	if !max {
		v = b.Select(ir.F32, b.Lt(ir.U32, lane, b.Const(ir.U32, int64(warps))), v, b.Const(ir.F32, 0))
	}
	return reread(butterfly(v))
}

// poisonShared has every thread write NaN to its slots of each workgroup
// array, then waits for the workgroup.
// bufsNamed is the buffers a node, a store or a loop's cursor of n names.
func (n *Kernel) bufsNamed() map[int]bool {
	named := map[int]bool{}
	for _, nd := range n.Nodes {
		named[nd.Buf] = true
	}
	for _, s := range n.Stores {
		named[s.Buf] = true
	}
	for _, l := range n.Loops {
		for _, c := range l.Cursors {
			named[c.Buf] = true
		}
	}
	return named
}

// BufsReached is which of n's buffers its GPU code reaches: those a load,
// a tile's load or scale, a store, a cursor or a call argument names -- a
// barrier names none, its Buf only the zero value. A
// buffer it does not reach is no parameter of the code and no binding of
// it: a fused chain's intermediate values, one a parameter each, passed
// CUDA's 4 KiB of parameters at a thousand.
func (n *Kernel) BufsReached() []bool {
	r := make([]bool, len(n.Bufs))
	for _, nd := range n.Nodes {
		switch nd.Op {
		case OpLoad, OpTileLoad, OpTileScale, OpTileScaleAdd:
			r[nd.Buf] = true
		}
	}
	for _, s := range n.Stores {
		if !s.Barrier {
			r[s.Buf] = true
		}
		if s.Gate {
			r[s.Bell] = true
		}
	}
	for _, a := range n.Args {
		if a.Buf >= 0 {
			r[a.Buf] = true
		}
	}
	for _, l := range n.Loops {
		for _, c := range l.Cursors {
			r[c.Buf] = true
		}
	}
	return r
}

func (e *lowerer) poisonShared() {
	b, n := e.b, e.n
	fill := func(sh ir.Value, elem ir.Type, size int) {
		for j := 0; j < size; j += n.Group {
			at := b.Min(ir.U32, b.Add(ir.U32, b.TID(), b.Const(ir.U32, int64(j))), b.Const(ir.U32, int64(size-1)))
			b.Store(sh, at, b.Bitcast(elem, b.Const(ir.U32, 0x7fc00000)), 0)
		}
	}
	poisoned := false
	for i, bf := range n.Bufs {
		if bf.Kind == BufShared && e.params[i] != 0 {
			fill(e.params[i], bf.Elem, bf.Size)
			poisoned = true
		}
	}
	for i := range n.Nodes {
		if sh, ok := e.shared[i]; ok {
			fill(sh, ir.F32, n.Group)
			poisoned = true
		}
	}
	if poisoned {
		b.Barrier()
	}
}

// exchange is a thread's value through its workgroup slot, combined over
// its group's slots.
func (e *lowerer) exchange(i int) ir.Value {
	b, nd := e.b, e.n.Nodes[i]
	x := e.get(nd.A)
	sh := e.shared[i]
	b.Store(sh, e.thread(), x, 0)
	b.Barrier()
	base := e.get(nd.B)
	var acc ir.Value
	if nd.C >= 0 {
		acc = e.get(nd.C)
	}
	for s := 0; s < int(nd.Imm); s++ {
		v := b.Load(ir.F32, sh, base, int64(s))
		if acc == 0 {
			acc = v
			continue
		}
		acc = binary(b, Op(nd.At), ir.F32, acc, v)
	}
	return acc
}

func binary(b *ir.Builder, op Op, t ir.Type, x, y ir.Value) ir.Value {
	switch op {
	case OpAdd:
		return b.Add(t, x, y)
	case OpSub:
		return b.Sub(t, x, y)
	case OpMul:
		return b.Mul(t, x, y)
	case OpDiv:
		return b.Div(t, x, y)
	case OpRem:
		return b.Rem(t, x, y)
	case OpMin:
		return b.Min(t, x, y)
	case OpShl:
		return b.Shl(t, x, y)
	case OpShr:
		return b.Shr(t, x, y)
	case OpAnd:
		return b.And(t, x, y)
	case OpXor:
		return b.Xor(t, x, y)
	case OpOr:
		return b.Or(t, x, y)
	}
	return b.Max(t, x, y)
}

func (e *lowerer) innermost() int {
	if len(e.open) == 0 {
		return -1
	}
	return e.open[len(e.open)-1]
}

// lowerLoop is loop c: what its trips read that does not change from trip to
// trip first, then the loop with its folds as phis and its stores. A
// run-once loop every thread of the workgroup takes or skips together -- a
// share's guard -- is a scope instead: what its body reads is made inside it
// where the body first asks, and forgotten when it closes, so nothing it
// reads lives across the loops beside it, and a value of the thread's or the
// workgroup's index alone stays one the device can make again where it uses
// it.
func (e *lowerer) lowerLoop(c int) {
	n, b := e.n, e.b
	folds := n.foldsOf(c)
	l := n.Loops[c]
	scope := l.Uniform && l.Kept && l.Trip == 1 && len(folds) == 0
	for _, i := range e.body(c) {
		if h := e.home[i]; !e.inside(h, c) && !scope {
			e.get(i)
		}
	}
	inits := make([]ir.Value, len(folds))
	for j, f := range folds {
		inits[j] = e.get(n.Nodes[f].B)
	}
	var count ir.Value
	if l.Count > 0 {
		count = e.get(l.Count - 1)
	}
	start, step := b.Const(ir.U32, 0), b.Const(ir.U32, 1)
	if l.Count > 0 {
		b.LoopN(count)
	} else if l.Spread {
		start, step = e.thread(), b.Const(ir.U32, int64(n.Group))
		b.Loop(int64((l.Trip + n.Group - 1) / n.Group))
	} else {
		b.Loop(int64(l.Trip))
	}
	it := b.Phi(ir.U32, start)
	e.iter[c] = it
	for j, f := range folds {
		if n.Nodes[f].Tile != nil {
			e.phi[f] = b.TilePhi(inits[j])
			continue
		}
		e.phi[f] = b.Phi(n.Nodes[f].Type, inits[j])
	}
	e.open = append(e.open, c)
	saved := append([]ir.Value(nil), e.val...)
	// The steps of values first, then of tiles: a load carried a trip
	// ahead is in flight while the trip's tiles multiply.
	steps := make([]ir.Value, len(folds))
	makeSteps := func() {
		// Fragment products in the order formed, so fragments die early.
		for i, nd := range n.Nodes {
			if nd.Op == OpMMA && e.home[i] == c {
				e.get(i)
			}
		}
		for _, tiles := range []bool{false, true} {
			for j, f := range folds {
				if (n.Nodes[f].Tile != nil) == tiles {
					steps[j] = e.get(n.Nodes[f].A)
				}
			}
		}
	}
	if !l.StepsLast {
		makeSteps()
	}
	for si, st := range n.Stores {
		switch {
		case st.At != c && st.At >= 0 && n.within(st.At, c):
			// A store in a loop inside c: that loop, where its first
			// store falls in c's trip.
			if d := e.childOf(st.At, c); !e.done[d] {
				e.lowerLoop(d)
			}
		case st.At != c || st.Run:
		case st.Barrier:
			// Only where every thread of the workgroup takes the trip.
			if l.Uniform {
				b.Barrier()
			}
		default:
			e.store(si, st)
		}
	}
	if l.StepsLast {
		makeSteps()
	}
	for j, f := range folds {
		b.SetPhi(e.phi[f], steps[j])
	}
	b.SetPhi(it, b.Add(ir.U32, it, step))
	b.EndLoop()
	e.open = e.open[:len(e.open)-1]
	// What the body made is the body's: a value no loop changes, first
	// asked for inside it, is made again where it is asked for after it.
	for i := range e.val {
		if e.inside(e.home[i], c) || saved[i] == 0 {
			e.val[i] = saved[i]
		}
	}
	e.done[c] = true
}

// childOf is the loop holding loop h that sits directly in c (-1: at the
// top), h itself where it does.
func (e *lowerer) childOf(h, c int) int {
	for e.n.Loops[h].Parent != c {
		h = e.n.Loops[h].Parent
	}
	return h
}

// inside reports whether loop h is c or sits in it.
func (e *lowerer) inside(h, c int) bool { return e.n.within(h, c) }

// body is every node loop c's trips compute: what its folds' steps and its
// stores read, through inner loops' starts and steps.
func (e *lowerer) body(c int) []int {
	n := e.n
	if len(e.stamp) < len(n.Nodes) {
		e.stamp = make([]int32, len(n.Nodes))
		e.cur = 0
	}
	e.cur++
	var out []int
	for _, f := range n.foldsOf(c) {
		out = e.bodyWalk(n.Nodes[f].A, c, out)
	}
	for i := range n.Stores {
		if st := &n.Stores[i]; !st.Barrier && !st.Run && n.within(st.At, c) {
			for p := range n.storeReads(st) {
				out = e.bodyWalk(p, c, out)
			}
		}
	}
	if l := n.Loops[c]; l.Count > 0 {
		out = e.bodyWalk(l.Count-1, c, out)
	}
	return out
}

// bodyWalk appends to out node i and what it reads that body has not been
// to, the reads first.
func (e *lowerer) bodyWalk(i, c int, out []int) []int {
	if e.stamp[i] == e.cur {
		return out
	}
	e.stamp[i] = e.cur
	n := e.n
	nd := &n.Nodes[i]
	if nd.Op == OpFold {
		if nd.At != c && n.within(nd.At, c) {
			out = e.bodyWalk(nd.A, c, out)
			out = e.bodyWalk(nd.B, c, out)
		}
	} else {
		for a := range n.Reads(nd) {
			out = e.bodyWalk(a, c, out)
		}
	}
	return append(out, i)
}

// bytes is lookup i (OpBytes) by two byte selections (ir.OpPerm): each
// code's low three bits pick its entry from the table's first eight bytes
// and from its last eight, and its fourth bit which of the two it takes.
func (e *lowerer) bytes(i int) ir.Value {
	b, nd := e.b, e.n.Nodes[i]
	w := e.n.Bufs[nd.Buf].Words
	if len(w) != 4 {
		e.fail("node %d: a byte table of %d words", i, len(w))
		return 0
	}
	U := ir.U32
	c := func(v uint32) ir.Value { return b.Const(U, int64(v)) }
	q := e.get(nd.A)
	s := b.And(U, q, c(0x07070707))
	s = b.Or(U, s, b.Shr(U, s, c(4)))
	sel := b.Or(U, b.And(U, s, c(0xff)), b.And(U, b.Shr(U, s, c(8)), c(0xff00)))
	lo, hi := b.Perm(c(w[0]), c(w[1]), sel), b.Perm(c(w[2]), c(w[3]), sel)
	m := b.Mul(U, b.And(U, b.Shr(U, q, c(3)), c(0x01010101)), c(0xff))
	return b.Xor(U, lo, b.And(U, b.Xor(U, lo, hi), m))
}
