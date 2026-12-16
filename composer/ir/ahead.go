package ir

// A persistent kernel's task waits for its producers before it reads, and the
// weights it reads depend on no producer. aheadHulls finds, per part, the
// parameters the part only reads and no part of the run writes, with the
// element range the whole task can touch (an interval analysis over the
// launch's workgroups, threads and loops). The composed kernel has every
// workgroup prefetch its share of the head of each range before the task's
// wait, so the weight fill overlaps the producers' drain. A line one
// workgroup prefetches is read by another: the L2 is the device's, not a
// workgroup's.

const (
	aheadLine = 128 // bytes one prefetch brings in
	// aheadMaxBytes is the bytes of a task's ranges prefetched ahead of its
	// wait, kept under the L2 so the lines are there when the task starts.
	aheadMaxBytes = 2 << 20
)

type hull struct {
	ok     bool
	lo, hi int64
}

type aheadRange struct {
	prm       int
	lo, hi    int64
	elemBytes int64
}

// aheadMaxEval bounds the workgroups hulls evaluates, evenly spread: a hull
// is a hint to a prefetch, so one read off a sample is still a hint.
const aheadMaxEval = 4096

// hulls bounds, per parameter, the elements the workgroups of k touch. It
// evaluates the kernel's integer ops once per workgroup with the workgroup's
// index known and its threads an interval, so a launch whose groups take
// different branches (a fused kernel's segments) or loop counts (zero outside
// a segment) is read as each group runs it. A value that comes from memory is
// unbounded, and so is every index made from it.
func (k *Kernel) hulls(groups int) map[int]hull {
	w := int64(k.Group[0])
	f := make([]hull, len(k.Ops)+1)
	out := map[int]hull{}
	type frame struct {
		trips int64
		ok    bool
		dead  bool
	}
	var loops []frame
	cst := func(v Value) (int64, bool) {
		if v <= 0 || int(v) > len(k.Ops) {
			return 0, false
		}
		x := f[v]
		return x.lo, x.ok && x.lo == x.hi
	}
	note := func(p int, x hull, extra, n int64) {
		if !x.ok {
			out[p] = hull{}
			return
		}
		lo, hi := x.lo+extra, x.hi+extra+n-1
		if s, seen := out[p]; seen {
			if !s.ok {
				return
			}
			lo, hi = min(s.lo, lo), max(s.hi, hi)
		}
		out[p] = hull{true, lo, hi}
	}
	step := max(1, (groups+aheadMaxEval-1)/aheadMaxEval)
	for g := 0; g < groups; g += step {
		if g+step >= groups {
			g = groups - 1
		}
		loops = loops[:0]
		dead := 0
		for i, o := range k.Ops {
			v := Value(i + 1)
			x, y := f[o.Args[0]], f[o.Args[1]]
			both := x.ok && y.ok
			var r hull
			switch o.Kind {
			case OpConst:
				if o.Type != F32 && o.Type != Pred {
					c := int64(int32(uint32(o.Imm)))
					if o.Type == U32 {
						c = int64(uint32(o.Imm))
					}
					r = hull{true, c, c}
				}
			case OpCTAID:
				r = hull{true, int64(g), int64(g)}
			case OpTID:
				r = hull{true, 0, w - 1}
			case OpNTID:
				r = hull{true, w, w}
			case OpLaneID:
				r = hull{true, 0, SubgroupLanes - 1}
			case OpAdd:
				if both {
					r = hull{true, x.lo + y.lo, x.hi + y.hi}
				}
			case OpSub:
				if both {
					r = hull{true, x.lo - y.hi, x.hi - y.lo}
				}
			case OpMul:
				if both && x.lo >= 0 && y.lo >= 0 {
					r = hull{true, x.lo * y.lo, x.hi * y.hi}
				}
			case OpShl:
				if c, ok := cst(o.Args[1]); ok && x.ok && x.lo >= 0 && c >= 0 && c < 32 {
					r = hull{true, x.lo << uint(c), x.hi << uint(c)}
				}
			case OpShr:
				if c, ok := cst(o.Args[1]); ok && x.ok && x.lo >= 0 && c >= 0 && c < 32 {
					r = hull{true, x.lo >> uint(c), x.hi >> uint(c)}
				}
			case OpDiv:
				if c, ok := cst(o.Args[1]); ok && c > 0 && x.ok && x.lo >= 0 {
					r = hull{true, x.lo / c, x.hi / c}
				}
			case OpRem:
				if c, ok := cst(o.Args[1]); ok && c > 0 && x.ok && x.lo >= 0 {
					r = hull{true, 0, min(c-1, x.hi)}
				}
			case OpAnd:
				c, isC := cst(o.Args[1])
				other := x
				if !isC {
					c, isC = cst(o.Args[0])
					other = y
				}
				if isC && c >= 0 && other.ok {
					r = hull{true, 0, c}
					if other.lo >= 0 {
						r.hi = min(c, other.hi)
					}
				}
			case OpMin:
				if both {
					r = hull{true, min(x.lo, y.lo), min(x.hi, y.hi)}
				}
			case OpMax:
				if both {
					r = hull{true, max(x.lo, y.lo), max(x.hi, y.hi)}
				}
			case OpLt:
				if both {
					switch {
					case x.hi < y.lo:
						r = hull{true, 1, 1}
					case x.lo >= y.hi:
						r = hull{true, 0, 0}
					default:
						r = hull{true, 0, 1}
					}
				}
			case OpSelect:
				z := f[o.Args[2]]
				switch {
				case x.ok && x.lo == x.hi && x.lo == 1 && y.ok:
					r = y
				case x.ok && x.lo == x.hi && x.lo == 0 && z.ok:
					r = z
				case y.ok && z.ok:
					r = hull{true, min(y.lo, z.lo), max(y.hi, z.hi)}
				}
			case OpLoop:
				fr := frame{}
				if o.Imm >= 0 {
					fr = frame{trips: o.Imm, ok: true}
				} else if n := x; n.ok && n.lo >= 0 {
					fr = frame{trips: n.hi, ok: true}
				}
				if fr.ok && fr.trips == 0 {
					fr.dead = true
					dead++
				}
				loops = append(loops, fr)
			case OpEndLoop:
				if len(loops) > 0 {
					if loops[len(loops)-1].dead {
						dead--
					}
					loops = loops[:len(loops)-1]
				}
			case OpPhi:
				nx := o.Args[1]
				if len(loops) == 0 || !loops[len(loops)-1].ok || !x.ok || nx <= v || int(nx) > len(k.Ops) {
					break
				}
				n := k.Ops[nx-1]
				if n.Kind != OpAdd {
					break
				}
				other := n.Args[1]
				if n.Args[1] == v {
					other = n.Args[0]
				} else if n.Args[0] != v {
					break
				}
				if other >= v {
					break
				}
				if st, ok := cst(other); ok && st >= 0 {
					r = hull{true, x.lo, x.hi + st*max(loops[len(loops)-1].trips-1, 0)}
				}
			case OpLoad, OpStore:
				if p := k.paramOf(o.Args[0]); p >= 0 && dead == 0 {
					note(p, y, o.Imm, 1)
				}
			case OpLoadV, OpStoreV:
				if p := k.paramOf(o.Args[0]); p >= 0 && dead == 0 {
					off, n := VecOf(o)
					note(p, y, off, int64(n))
				}
			case OpTileLoad, OpTileStore:
				if p := k.paramOf(o.Args[0]); p >= 0 && dead == 0 {
					out[p] = hull{}
				}
			}
			f[v] = r
		}
	}
	return out
}

// aheadHulls is the read-only ranges of each part, in the part's own
// parameters.
func aheadHulls(parts []Part) [][]aheadRange {
	wrote := map[int]bool{}
	for _, p := range parts {
		_, ws := p.K.access()
		for _, x := range ws {
			wrote[p.Bind[x]] = true
		}
	}
	out := make([][]aheadRange, len(parts))
	for i, p := range parts {
		hs := p.K.hulls(p.Groups)
		rs, _ := p.K.access()
		seen := map[int]bool{}
		for _, r := range rs {
			h := hs[r]
			if seen[r] || wrote[p.Bind[r]] || !h.ok || h.lo < 0 {
				continue
			}
			seen[r] = true
			eb := int64(4)
			if p.K.Params[r].IsTile {
				eb = int64(p.K.Params[r].Tile.Bytes())
			}
			out[i] = append(out[i], aheadRange{prm: r, lo: h.lo, hi: h.hi, elemBytes: eb})
		}
	}
	return out
}

// aheadTask prefetches the head of each range of part p, the lines spread
// over the grid's workgroups of w threads.
func (b *Builder) aheadTask(p Part, rs []aheadRange, paramFor func(int, Param) Value, ctaid, tid Value, w, grid int) {
	if len(rs) == 0 {
		return
	}
	c := func(v int64) Value { return b.Const(U32, v) }
	budget := int64(aheadMaxBytes) / int64(len(rs))
	for _, a := range rs {
		bytes := min((a.hi-a.lo+1)*a.elemBytes, budget)
		nl := (bytes + aheadLine - 1) / aheadLine
		per := int64(w) * int64(grid)
		iters := (nl + per - 1) / per
		if iters == 0 {
			continue
		}
		buf := paramFor(p.Bind[a.prm], p.K.Params[a.prm])
		first := a.lo
		if a.elemBytes < 4 {
			first = a.lo / (4 / a.elemBytes)
		}
		zero, trips := c(0), c(iters)
		b.LoopN(trips)
		it := b.Phi(U32, zero)
		line := b.Add(U32, b.Mul(U32, b.Add(U32, b.Mul(U32, it, c(int64(grid))), ctaid), c(int64(w))), tid)
		line = b.Min(U32, line, c(nl-1))
		b.Prefetch(buf, b.Add(U32, c(first), b.Mul(U32, line, c(aheadLine/4))))
		b.SetPhi(it, b.Add(U32, it, c(1)))
		b.EndLoop()
	}
}
