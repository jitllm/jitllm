package composer

import (
	"maps"

	"github.com/jitllm/jitllm/composer/ir"
)

// RowJam runs N of a step's rows in each call of a kernel tiling a weight
// over the step's rows (Workers): the leading axis counts units of N rows,
// and each row of a unit is a copy of the values its row reaches -- its
// activation's loads, its sums, its stores -- beside one reading of the
// weight's values, so a call decodes a tile of the weight once for N rows.
// A call of rows rows runs the units they reach (Code.LiveUnitsOf); a
// unit's rows past them read and write rows of the form's capacity no live
// row reads. A part whose jammed form the registers refused runs half the
// rows a call for each refusal (Kernel.Unjam), and at most the rows its
// decomposition allows (Kernel.JamMost).
type RowJam struct {
	N int
}

func (RowJam) Name() string { return "rowjam" }

func (p RowJam) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p RowJam) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	n := p.N >> k.Unjam
	if k.JamMost > 0 {
		n = min(n, k.JamMost)
	}
	if n < 2 || !k.TileMajor || k.Calls != 2 || len(k.Space) < 3 || k.Capacity != k.Space[0] || k.Space[0]%n != 0 || k.writesWhatItReads() || !k.sharesAWeightRead(n) {
		return nil, false, nil
	}
	m := k.clone()
	coord := -1
	for i, nd := range m.Nodes {
		if nd.Op != OpCoord || nd.A != 0 {
			continue
		}
		if coord < 0 {
			coord = i
			continue
		}
		m.redirect(i, coord, -1)
	}
	if coord < 0 {
		return nil, false, nil
	}
	U := ir.U32
	base := m.bin(OpMul, U, coord, m.u32(n))
	m.redirect(coord, base, base)
	m.Space[0] /= n
	m.Jam = n
	stores := append([]Store(nil), m.Stores...)
	unit := m.unitOf(base, n)
	for j := 1; j < n; j++ {
		r := replica{k: m, sub: map[int]int{base: m.bin(OpAdd, U, base, m.u32(j))}, memo: maps.Clone(unit)}
		for _, s := range stores {
			if s.Barrier || s.Run || !m.storeReaches(&r, s) {
				continue
			}
			n := s
			n.Val = r.copy(s.Val)
			n.Ix = r.copy(s.Ix)
			if s.Ax != nil {
				n.Ax = make([]int, len(s.Ax))
				for x, a := range s.Ax {
					n.Ax[x] = r.copy(a)
				}
			}
			m.Stores = append(m.Stores, n)
		}
	}
	for {
		step := m.cse(false)
		step = m.foldDecided() || step
		if !step {
			break
		}
		m.compact()
	}
	return []*Kernel{m}, true, nil
}

// writesWhatItReads reports whether k stores to an operand it loads: a
// copy's row past a call's rows would read what another wrote.
func (k *Kernel) writesWhatItReads() bool {
	read := map[Operand]bool{}
	for _, nd := range k.Nodes {
		if nd.Op == OpLoad {
			read[k.Bufs[nd.Buf].Operand] = true
		}
	}
	for _, s := range k.Stores {
		if !s.Barrier && !s.Run && read[k.Bufs[s.Buf].Operand] {
			return true
		}
	}
	return false
}

// sharesAWeightRead reports whether some load of a weight does not follow
// the step's row: the read a unit's rows share. Where every one does -- a
// mixture's rows each reading the sheet their own selection names -- a copy
// a row is that row's own decode beside the others', and jamming them buys
// nothing but the registers they hold.
func (k *Kernel) sharesAWeightRead(n int) bool {
	unit := k.unitOf(-1, n)
	row := k.dependsOnCut(func(nd Node) bool { return nd.Op == OpCoord && nd.A == 0 }, func(i int) bool { _, ok := unit[i]; return ok })
	for i, nd := range k.Nodes {
		if nd.Op == OpLoad && k.Bufs[nd.Buf].Operand.Kind == OperandWeight && !row[i] {
			return true
		}
	}
	return false
}

// unitOf is the nodes the rows of a unit of n share: the step's row (node
// row, or where row < 0 its coordinate) divided by a multiple of n, or
// shifted right as far -- one quotient for every row of a unit, which
// starts at a multiple of n. Each maps to itself.
func (k *Kernel) unitOf(row, n int) map[int]int {
	of := map[int]int{}
	for i, nd := range k.Nodes {
		if nd.Op != OpShr && nd.Op != OpDiv || nd.A < 0 || nd.B < 0 {
			continue
		}
		a := k.Nodes[nd.A]
		if nd.Type != ir.U32 || nd.Op != OpShr && nd.Op != OpDiv || row >= 0 && nd.A != row || row < 0 && (a.Op != OpCoord || a.A != 0) {
			continue
		}
		b := k.Nodes[nd.B]
		if b.Op != OpConst || b.Imm < 0 || b.Imm > 30 {
			continue
		}
		d := b.Imm
		if nd.Op == OpShr {
			d = 1 << b.Imm
		}
		if d >= int64(n) && d%int64(n) == 0 {
			of[i] = i
		}
	}
	return of
}
