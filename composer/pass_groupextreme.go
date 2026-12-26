package composer

import (
	"math"

	"github.com/jitllm/jitllm/composer/ir"
)

// GroupExtreme runs an argmax whose elements leave the device's threads idle
// as a workgroup an element: thread t takes the loop's terms t, t+G, ...,
// its first largest and the value carried with it, and the workgroup keeps
// the largest of the threads' and, of equal ones, the value of the earliest
// term. G is the fewest threads, a power of two from a subgroup to 1024,
// that take at most Trips terms each. A loop keeping only the largest of its
// terms (a row's largest magnitude) runs the same way: a largest is the same
// whichever thread took a term and however often, so its value is the
// loop's, bit for bit, and a kernel of a form's capacity takes it too, a
// workgroup a row held to the call's rows as any workgroup a row. An
// argmax's part of a form's capacity cut at launch by the call's rows
// (SplitExtreme.callCut) runs a workgroup a segment, G from the terms a
// segment takes at a call of one row: a call of a few rows reads each row's
// terms across workgroups, as one row's decode does, not one thread a
// segment.
type GroupExtreme struct {
	Trips int
	Kinds []PrimKind
}

func (GroupExtreme) Name() string { return "groupextreme" }

func (s GroupExtreme) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(s, ks, d) }

func (s GroupExtreme) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	return s.apply(k, d)
}

func (s GroupExtreme) apply(n *Kernel, d Device) ([]*Kernel, bool, error) {
	if d.Kind != DeviceGPU || n.Work || !covers(s.Kinds, n.Kind) {
		return nil, false, nil
	}
	cut := n.Capacity > 0 && n.Cut.Most > 1
	if n.Capacity > 0 && !cut {
		return s.largest(n, d)
	}
	c, ext, car, vs, cs, ok := extremeIn(n, cut)
	if !ok || n.Nodes[ext].Type != ir.F32 || n.Nodes[n.Nodes[ext].A].Op != OpMax {
		return nil, false, nil
	}
	T, E := n.Loops[c].Trip, n.Elements()
	// A part cut at launch (SplitExtreme.callCut) takes its fewest terms a
	// segment at a call of the fewest rows, which cuts each the most ways,
	// and its workgroup is sized for those: a subgroup at the least.
	least := T
	if cut {
		if n.Spans != 0 || n.Tile != 0 {
			return nil, false, nil
		}
		least = (T + n.Cut.Most - 1) / n.Cut.Most
	}
	if T <= s.Trips || T >= 1<<24 || d.Slots > 0 && E >= d.Slots {
		return nil, false, nil
	}
	G := s.groupOf(least, d)
	term := n.extremeTerm(ext)
	won := n.Nodes[n.Nodes[car].A].A
	it := n.iterOf(c)
	if term < 0 || it < 0 || n.Nodes[won].Op != OpLess {
		return nil, false, nil
	}
	U := ir.U32
	g := n.clone()
	g.Name = n.Name + ".group"
	g.Work, g.Group = true, G
	g.Loops[c].Trip = (T + G - 1) / G
	tid := g.add(Node{Op: OpThread, Type: U})
	step := g.bin(OpMul, U, it, g.u32(G))
	k := g.bin(OpAdd, U, tid, step)
	if cut {
		// The call's terms a segment are the loop's count: a thread past
		// them reads the last again, which wins nothing a thread before it
		// took.
		terms := g.Loops[c].Count - 1
		g.redirect(it, g.bin(OpMin, U, k, g.bin(OpSub, U, terms, g.u32(1))), step)
		g.Loops[c].Count = g.bin(OpDiv, U, g.bin(OpAdd, U, terms, g.u32(G-1)), g.u32(G)) + 1
	} else {
		g.redirect(it, g.bin(OpMin, U, k, g.u32(T-1)), step)
	}
	if !cut && T%G != 0 {
		ninf := g.f32(math.Float32bits(float32(math.Inf(-1))))
		guarded := g.add(Node{Op: OpSelect, Type: ir.F32, A: g.bin(OpLess, ir.Pred, k, g.u32(T)), B: term, C: ninf})
		g.redirect(term, guarded, guarded)
	}
	pos := g.add(Node{Op: OpFold, At: c, Type: U, B: g.u32(0)})
	g.Nodes[pos].A = g.add(Node{Op: OpSelect, Type: U, A: won, B: k, C: pos})

	best := g.un(OpGroupMax, ir.F32, ext)
	ninf := g.f32(math.Float32bits(float32(math.Inf(-1))))
	negPos := g.bin(OpSub, ir.F32, g.f32(0), g.un(OpCvtF32, ir.F32, pos))
	key := g.add(Node{Op: OpSelect, Type: ir.F32, A: g.bin(OpLess, ir.Pred, ext, best), B: ninf, C: negPos})
	first := g.un(OpCvtI32, ir.I32, g.bin(OpSub, ir.F32, g.f32(0), g.un(OpGroupMax, ir.F32, key)))
	from := g.bin(OpRem, U, g.un(OpBitcast, U, first), g.u32(G))
	ct := n.Nodes[car].Type
	bits := car
	if ct != ir.F32 {
		bits = g.un(OpBitcast, ir.F32, car)
	}
	got := g.add(Node{Op: OpExchange, Type: ir.F32, A: bits, B: from, C: -1, Imm: 1, At: int(OpMax)})
	if ct != ir.F32 {
		got = g.un(OpBitcast, ct, got)
	}
	g.Stores[cs].Val = got
	if vs >= 0 {
		g.Stores[vs].Val = best
	}
	return []*Kernel{g}, true, nil
}

// groupOf is the fewest threads, a power of two from a subgroup to the most a
// workgroup takes, that take at most s.Trips of t terms each.
func (s GroupExtreme) groupOf(t int, d Device) int {
	G := ir.SubgroupLanes
	for G < d.groupMost() && G*s.Trips < t {
		G *= 2
	}
	return G
}

// largest is n, one loop keeping the largest of its terms in one fold and
// storing what it makes of it, as a workgroup an element: each thread folds
// the terms t, t+G, ... (a thread past the last re-reading it), and the
// workgroup's largest stands for the fold wherever it is read.
func (s GroupExtreme) largest(n *Kernel, d Device) ([]*Kernel, bool, error) {
	if len(n.Loops) != 1 || len(n.Stores) == 0 || n.Spans != 0 || n.Tile != 0 || n.Running != nil || n.Seq != nil {
		return nil, false, nil
	}
	fs := n.foldsOf(0)
	if len(fs) != 1 || n.Loops[0].Parent != -1 || n.Loops[0].Count != 0 {
		return nil, false, nil
	}
	f := fs[0]
	step := n.Nodes[f].A
	term := n.extremeTerm(f)
	if term < 0 || n.Nodes[f].Type != ir.F32 || n.Nodes[step].Op != OpMax || n.reaches(term)[f] {
		return nil, false, nil
	}
	for _, st := range n.Stores {
		if st.At != -1 || st.Barrier || st.Run || !n.storesOwn(st) {
			return nil, false, nil
		}
	}
	T, E := n.Loops[0].Trip, n.Elements()
	if T <= s.Trips || T >= 1<<24 || d.Slots > 0 && E >= d.Slots {
		return nil, false, nil
	}
	it := n.iterOf(0)
	if it < 0 {
		return nil, false, nil
	}
	G := s.groupOf(T, d)
	U := ir.U32
	g := n.clone()
	g.Name = n.Name + ".group"
	g.Work, g.Group = true, G
	g.Loops[0].Trip = (T + G - 1) / G
	tid := g.add(Node{Op: OpThread, Type: U})
	at := g.bin(OpMul, U, it, g.u32(G))
	g.redirect(it, g.bin(OpMin, U, g.bin(OpAdd, U, tid, at), g.u32(T-1)), at)
	best := g.un(OpGroupMax, ir.F32, f)
	g.redirect(f, best, best)
	g.mapOperands(&g.Nodes[step], func(x int) int {
		if x == best {
			return f
		}
		return x
	})
	return []*Kernel{g}, true, nil
}
