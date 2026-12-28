package composer

import "github.com/jitllm/jitllm/composer/ir"

// ByteWords reads a byte picked from a word of bytes as the byte itself:
// byte S/8 of word W, where S is 8 times a two-bit field of a value whose
// upper bits W counts, is the byte at that value's index of the same
// storage read as bytes (Buf.Byte). Rows that share a word their scales
// are packed in -- an E8M0 exponent a row, four a word -- then read their
// bytes side by side, a vector loop's lanes consecutive bytes; a word whose
// bytes the same row holds is left as it is.
type ByteWords struct{}

func (ByteWords) Name() string { return "bytewords" }

func (p ByteWords) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p ByteWords) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	var m *Kernel
	var g *alg
	changed := false
	for i := range k.Nodes {
		word, shift, ok := k.pickedByte(i)
		if !ok {
			continue
		}
		ld := k.Nodes[word]
		if ld.Op != OpLoad || ld.Type != ir.U32 || ld.Ax != nil || ld.At > 0 || ld.Ptr > 0 || k.Bufs[ld.Buf].narrow() || k.Bufs[ld.Buf].Kind != BufIn {
			continue
		}
		if m == nil {
			m = k.clone()
			g = newAlg(m)
		}
		idx := g.times(g.of(ld.A), lin{"": 4})
		at, ok := g.bit8(g.of(shift))
		if !ok {
			continue
		}
		idx.add(at, 1)
		merged := g.merged(idx)
		kept := false
		for f := range at {
			if _, in := merged[f]; in {
				kept = true
			}
		}
		if kept {
			continue
		}
		b := m.byteView(ld.Buf)
		m.Nodes[i] = Node{Op: OpLoad, Type: ir.U32, Buf: b, A: g.buildIterLast(merged)}
		changed = true
	}
	if !changed {
		return nil, false, nil
	}
	m.compact()
	return []*Kernel{m}, true, nil
}

// pickedByte is the word and the shift of node i where it is a byte of a
// word: and(shr(word, shift), 0xff).
func (k *Kernel) pickedByte(i int) (word, shift int, ok bool) {
	nd := k.Nodes[i]
	if nd.Op != OpAnd || nd.Type != ir.U32 || !k.isConst(nd.B, 0xff) {
		return 0, 0, false
	}
	sh := k.Nodes[nd.A]
	if sh.Op != OpShr || sh.Type != ir.U32 {
		return 0, 0, false
	}
	return sh.A, sh.B, true
}

// bit8 is s/8 where s is 8 times a field of at most two bits: a constant
// 0, 8, 16 or 24, or such a field times 8.
func (g *alg) bit8(s lin) (lin, bool) {
	if c, ok := s.constant(); ok {
		return lin{"": c / 8}, c%8 == 0 && c >= 0 && c <= 24
	}
	if len(s) != 1 {
		return nil, false
	}
	for m, v := range s {
		ids := monoIDs(m)
		if v != 8 || len(ids) != 1 {
			return nil, false
		}
		if a := g.atoms[ids[0]]; !a.field || a.mask < 0 || a.mask > 3 {
			return nil, false
		}
		return lin{m: 1}, true
	}
	return nil, false
}

// byteView is a view of buffer b's storage as bytes, one shared by every
// load of it.
func (k *Kernel) byteView(b int) int {
	src := k.Bufs[b]
	n := int(src.bytes())
	for i, x := range k.Bufs {
		if x.Operand == src.Operand && x.Kind == src.Kind && x.Byte {
			k.Bufs[i].Extent = max(x.Extent, n)
			return i
		}
	}
	v := src
	v.Byte, v.Elem, v.Shape, v.Extent = true, ir.U32, nil, n
	return k.buf(v)
}
