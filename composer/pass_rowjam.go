package composer

import "github.com/jitllm/jitllm/composer/ir"

// RowJam runs N of a step's rows in each call of a kernel tiling a weight
// over the step's rows (Workers): the leading axis counts units of N rows,
// and each row of a unit is a copy of the values its row reaches -- its
// activation's loads, its sums, its stores -- beside one reading of the
// weight's values, so a call decodes a tile of the weight once for N rows.
// A call of rows rows runs the units they reach (Code.LiveUnitsOf); a
// unit's rows past them read and write rows of the form's capacity no live
// row reads. A kernel whose jammed form the registers refused runs half
// the rows a call for each refusal (Kernel.Unjam). A kernel whose rows each
// read a weight of their own is not jammed: there is no reading to share.
type RowJam struct {
	N int
}

func (RowJam) Name() string { return "rowjam" }

func (p RowJam) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p RowJam) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	n := p.N >> k.Unjam
	if n < 2 || !k.TileMajor || k.Calls != 2 || len(k.Space) < 3 || k.Capacity != k.Space[0] || k.Space[0]%n != 0 || k.writesWhatItReads() {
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
	for j := 1; j < n; j++ {
		r := replica{k: m, sub: map[int]int{base: m.bin(OpAdd, U, base, m.u32(j))}, memo: map[int]int{}}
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
	if m.weightLoads() > k.weightLoads() {
		// A row's weight is its own (a mixture's rows each read the sheet
		// their selection names): the unit's rows read it apart, and
		// nothing is decoded once for them.
		return nil, false, nil
	}
	return []*Kernel{m}, true, nil
}

// weightLoads is how many of k's nodes load a weight.
func (k *Kernel) weightLoads() int {
	n := 0
	for _, nd := range k.Nodes {
		if nd.Op == OpLoad && k.Bufs[nd.Buf].Operand.Kind == OperandWeight {
			n++
		}
	}
	return n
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
