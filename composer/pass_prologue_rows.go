package composer

import (
	"math/rand"

	"github.com/jitllm/jitllm/composer/ir"
)

// rowSlice is the rows of a form's capacity each workgroup of consumer c
// reads of what producer pr writes, where both are of that capacity: c's
// leading coordinate holds t rows (Kernel.Capacity), pr's leading axis
// whole rows -- a workgroup a row, or its threads in rows -- and every
// output of pr that c reads lies row after row, the same words a row. 0
// where they are not: pr runs whole in each workgroup of c, or apart.
func rowSlice(pr, c *Kernel) int {
	R := c.Capacity
	if R <= 1 || pr.Capacity != R || !c.Work || len(c.Space) < 2 || c.Space[0] <= 0 || R%c.Space[0] != 0 {
		return 0
	}
	if pr.Work {
		if len(pr.Space) != 1 || pr.Space[0] != R {
			return 0
		}
	} else if len(pr.Space) == 0 || pr.Elements()%R != 0 || pr.Space[0]%R != 0 && len(pr.Space) > 1 {
		return 0
	}
	for _, b := range pr.Bufs {
		if b.Kind != BufOut || !readsOperand(c, b.Operand) {
			continue
		}
		if b.Operand.Out || b.bytes()%int64(R) != 0 || b.bytes()/int64(R)%int64(ElemBytes(b)) != 0 || b.Shape != nil && b.Shape[0] != R {
			return 0
		}
	}
	return R / c.Space[0]
}

// liveTiles is the leading coordinates of c a call launches at most: those
// of the most rows its band runs (Device.SplitRows), t rows a coordinate.
func liveTiles(c *Kernel, t int, d Device) int {
	if d.SplitRows <= 0 || d.SplitRows >= c.Capacity {
		return c.Space[0]
	}
	return min((d.SplitRows+t-1)/t, c.Space[0])
}

// rowStride is the elements of buffer b one row of a capacity of R rows
// holds.
func rowStride(b Buf, R int) int { return int(b.bytes() / int64(R) / int64(ElemBytes(b))) }

// sliceEnv is a point of a kernel at which evalU32 reads its nodes: its
// coordinates, its thread, each loop's iteration and the call's rows.
type sliceEnv struct {
	coord  []uint32
	thread uint32
	iter   map[int]uint32
	rows   uint32
}

// evalU32 is node i's u32 value at env; false where it reads anything but
// constants, the coordinates, the thread, loops' iterations, the call's
// rows and arithmetic on them.
func (k *Kernel) evalU32(i int, env *sliceEnv, memo map[int]uint32) (uint32, bool) {
	if v, ok := memo[i]; ok {
		return v, true
	}
	nd := k.Nodes[i]
	var v uint32
	switch nd.Op {
	case OpConst:
		v = uint32(nd.Imm)
	case OpCoord:
		if nd.A >= len(env.coord) {
			return 0, false
		}
		v = env.coord[nd.A]
	case OpThread:
		v = env.thread
	case OpIter:
		v = env.iter[nd.At]
	case OpLoad:
		if k.Bufs[nd.Buf].Operand != TableCall.op() {
			return 0, false
		}
		v = env.rows
	case OpSelect:
		p, ok := k.evalU32(nd.A, env, memo)
		if !ok {
			return 0, false
		}
		at := nd.C
		if p != 0 {
			at = nd.B
		}
		if v, ok = k.evalU32(at, env, memo); !ok {
			return 0, false
		}
	default:
		a, ok := k.evalU32(nd.A, env, memo)
		if !ok {
			return 0, false
		}
		b, ok := k.evalU32(nd.B, env, memo)
		if !ok {
			return 0, false
		}
		switch nd.Op {
		case OpAdd:
			v = a + b
		case OpSub:
			v = a - b
		case OpMul:
			v = a * b
		case OpDiv, OpRem:
			if b == 0 {
				return 0, false
			}
			v = a / b
			if nd.Op == OpRem {
				v = a % b
			}
		case OpMin:
			v = min(a, b)
		case OpMax:
			v = max(a, b)
		case OpShl:
			v = a << (b & 31)
		case OpShr:
			v = a >> (b & 31)
		case OpAnd:
			v = a & b
		case OpOr:
			v = a | b
		case OpXor:
			v = a ^ b
		case OpLess:
			if a < b {
				v = 1
			}
		default:
			return 0, false
		}
	}
	memo[i] = v
	return v, true
}

// sliceSamples is how many points of each kernel slicedRows reads.
const sliceSamples = 1024

// slicedRows reports whether, at every point sampled, each store of pr to
// an output c reads lands in its element's own row, and each load of c of
// one lands in the t rows its leading coordinate holds, whatever rows the
// call states: the workgroup array of t rows holds all c reads.
func slicedRows(pr, c *Kernel, t int) bool {
	R := c.Capacity
	stride := map[Operand]int{}
	for _, b := range pr.Bufs {
		if b.Kind == BufOut && readsOperand(c, b.Operand) {
			stride[b.Operand] = rowStride(b, R)
		}
	}
	// reach is the rows [lo, hi) an access of buffer b at ix (Ax[0]
	// where it reads coordinates) addresses.
	reach := func(k *Kernel, b int, flat bool, ix uint32) (lo, hi uint32) {
		if !flat {
			return ix, ix + 1
		}
		s := uint32(stride[k.Bufs[b].Operand])
		return ix / s, ix/s + 1
	}
	rng := rand.New(rand.NewSource(int64(R*31 + t)))
	point := func(k *Kernel, group int) *sliceEnv {
		env := &sliceEnv{coord: make([]uint32, len(k.Space)), iter: map[int]uint32{}}
		for a, x := range k.Space {
			env.coord[a] = uint32(rng.Intn(x))
		}
		if group > 0 {
			env.thread = uint32(rng.Intn(group))
		}
		// Half the points take each loop at an end of its trip, where a
		// read reaching another row (a window's taps) lands.
		ends := rng.Intn(2) == 0
		for li, l := range k.Loops {
			switch {
			case l.Trip > 0 && ends:
				env.iter[li] = uint32(rng.Intn(2) * (l.Trip - 1))
			case l.Trip > 0:
				env.iter[li] = uint32(rng.Intn(l.Trip))
			}
		}
		return env
	}
	index := func(k *Kernel, b int, A int, imm int64, ax []int, env *sliceEnv) (uint32, bool, bool) {
		memo := map[int]uint32{}
		if ax != nil {
			v, ok := k.evalU32(ax[0], env, memo)
			return v, false, ok
		}
		v, ok := k.evalU32(A, env, memo)
		return v + uint32(imm), true, ok
	}
	for range sliceSamples {
		// The producer: each element's row is its leading coordinate's
		// share of the capacity (a workgroup a row, or the elements of
		// threads in rows).
		env := point(pr, pr.Group)
		row := env.coord[0]
		if !pr.Work {
			e := uint32(rng.Intn(pr.Elements()))
			row = e / uint32(pr.Elements()/R)
			for a := len(pr.Space) - 1; a >= 0; a-- {
				env.coord[a] = e % uint32(pr.Space[a])
				e /= uint32(pr.Space[a])
			}
		}
		env.rows = uint32(R)
		for _, st := range pr.Stores {
			if st.Barrier || st.Run {
				continue
			}
			if _, ok := stride[pr.Bufs[st.Buf].Operand]; !ok {
				continue
			}
			ix, flat, ok := index(pr, st.Buf, st.Ix, 0, st.Ax, env)
			if !ok {
				return false
			}
			if lo, hi := reach(pr, st.Buf, flat, ix); lo != row || hi != row+1 {
				return false
			}
		}
		// The consumer, at the capacity's rows and at a call ending inside
		// the tile.
		env = point(c, c.Group)
		first := env.coord[0] * uint32(t)
		for _, rows := range []uint32{uint32(R), first + 1 + uint32(rng.Intn(t))} {
			env.rows = min(rows, uint32(R))
			for _, nd := range c.Nodes {
				if nd.Op != OpLoad {
					continue
				}
				if _, ok := stride[c.Bufs[nd.Buf].Operand]; !ok {
					continue
				}
				ix, flat, ok := index(c, nd.Buf, nd.A, nd.Imm, nd.Ax, env)
				if !ok {
					return false
				}
				if lo, hi := reach(c, nd.Buf, flat, ix); lo < first || hi > first+uint32(t) {
					return false
				}
			}
		}
	}
	return true
}

// sliceBase is the node of the first row of k's leading coordinate, t rows
// a coordinate.
func (k *Kernel) sliceBase(t int) int {
	return k.bin(OpMul, ir.U32, k.add(Node{Op: OpCoord, Type: ir.U32}), k.u32(t))
}
