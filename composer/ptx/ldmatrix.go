package ptx

import "github.com/jitllm/jitllm/composer/ir"

// ldmatrixLoad reports whether the tile load o reads its fragments with
// ldmatrix: a binary16 operand of a shared array whose view the kernel states
// may be read so (ir.TileLoadCollective), every row an atom reads starting on
// 16 bytes.
func (tl *tileLower) ldmatrixLoad(k *ir.Kernel, o ir.Op) bool {
	t := o.Tile
	return tl.ldm && o.Kind == ir.OpTileLoad && ir.Collective(o) && t.Elem == ir.TileF16 && t.Use != ir.TileAcc &&
		t.Rows%16 == 0 && k.Ops[o.Args[0]-1].Kind == ir.OpShared
}

// atomAt is the atom (as its index in the tile's registers, row-major over
// atoms) at position p of the order ldmatrix loads them in: the atoms of a
// column of atoms in pairs of rows, so that a pair's registers, which
// m16n8k16 takes together as A's (i, k) and (i+1, k) and as B's (k, j) and
// (k+1, j), are what ldmatrix returns beside each other.
func atomAt(p, nj int) int {
	q := p >> 1
	return (2*(q/nj)+p&1)*nj + q%nj
}

// ldmRuns is how an n-atom tile divides into ldmatrix's x4, x2 and x1 loads.
func ldmRuns(n int) []int {
	var runs []int
	for n > 0 {
		w := 1
		for w*2 <= min(n, 4) {
			w *= 2
		}
		runs = append(runs, w)
		n -= w
	}
	return runs
}

// ldmPrologue finds the loads of k that ldmatrix serves and makes, once and
// where every lane reaches it, the part of each one's address that depends on
// the lane alone: lane l names row l%8 of atom n + l/8 (the run's last atom
// for the lanes ldmatrix ignores), at 8 times the atom's major coordinate
// plus the row, and 8 times its minor.
func (tl *tileLower) ldmPrologue(k *ir.Kernel) {
	if !tl.ldm {
		return
	}
	b := tl.b
	tl.ldmLoad = map[ir.Value]bool{}
	tl.ldmAt = map[ldmKey][2]Reg{}
	for i, o := range k.Ops {
		if !tl.ldmatrixLoad(k, o) {
			continue
		}
		if len(tl.ldmLoad) == 0 {
			tl.lane8, tl.lane3 = b.Reg(B32), b.Reg(B32)
			b.Op("and.b32 %v,%v,7;", tl.lane8, tl.lane)
			b.Op("shr.u32 %v,%v,3;", tl.lane3, tl.lane)
		}
		tl.ldmLoad[ir.Value(i+1)] = true
		t := *o.Tile
		col := ir.ColMajor(o)
		nj := t.Cols / 8
		n := 0
		for _, w := range ldmRuns((t.Rows / 8) * nj) {
			key := ldmKey{nj, n, w, col}
			n += w
			if _, ok := tl.ldmAt[key]; ok {
				continue
			}
			m := tl.lane3
			if w < 4 {
				m = b.Reg(B32)
				b.Op("min.u32 %v,%v,%d;", m, tl.lane3, w-1)
			}
			// Position p = n + m, atom row 2(p>>1)/nj + p&1, column (p>>1)%nj.
			p, q := b.Reg(B32), b.Reg(B32)
			b.Op("add.u32 %v,%v,%d;", p, m, key.n)
			b.Op("shr.u32 %v,%v,1;", q, p)
			x, y, odd := b.Reg(B32), b.Reg(B32), b.Reg(B32)
			b.Op("div.u32 %v,%v,%d;", x, q, nj)
			b.Op("rem.u32 %v,%v,%d;", y, q, nj)
			b.Op("and.b32 %v,%v,1;", odd, p)
			b.Op("mad.lo.u32 %v,%v,2,%v;", x, x, odd)
			maj, mn := x, y
			if col {
				maj, mn = y, x
			}
			row, c := b.Reg(B32), b.Reg(B32)
			b.Op("mad.lo.u32 %v,%v,8,%v;", row, maj, tl.lane8)
			b.Op("shl.b32 %v,%v,3;", c, mn)
			tl.ldmAt[key] = [2]Reg{row, c}
		}
	}
}

// ldmatrix loads a binary16 operand from a shared view: its atoms in runs of
// up to four, one instruction each. A lane gets, of each atom, the pair of
// consecutive elements at its column 2t of the row g that ldmatrix reads
// along the view's minor axis, which is the A fragment of a row-major view and
// the B fragment of a column-major one; the other two views are read .trans,
// where a lane gets the pair at rows 2t and 2t+1 of column g.
func (tl *tileLower) ldmatrix(o ir.Op, base, offset, stride Reg) []Reg {
	b := tl.b
	t := *o.Tile
	col := ir.ColMajor(o)
	suffix := ""
	if col == (t.Use == ir.TileA) {
		suffix = ".trans"
	}
	nj := t.Cols / 8
	out := tl.fresh(t)
	n := 0
	for _, w := range ldmRuns(len(out)) {
		got := make([]Reg, w)
		for m := range got {
			got[m] = out[atomAt(n+m, nj)]
		}
		at := tl.ldmAt[ldmKey{nj, n, w, col}]
		idx := b.Reg(B32)
		b.Op("mad.lo.u32 %v,%v,%v,%v;", idx, at[0], stride, offset)
		b.Op("add.u32 %v,%v,%v;", idx, idx, at[1])
		a := b.Reg(B64)
		b.Op("mad.wide.u32 %v,%v,2,%v;", a, idx, base)
		b.Op("ldmatrix.sync.aligned.m8n8.x%d%s.shared.b16 %s,[%v];", w, suffix, regList(got), a)
		n += w
	}
	return out
}
