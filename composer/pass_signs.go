package composer

import "github.com/jitllm/jitllm/composer/ir"

// Signs moves a byte dot's signs from its weight to its input. A dot of
// codes negated where a byte mask is set, each code below 128, is the dot of
// the codes as unsigned bytes and the input times one or minus one by the
// mask (OpSignBytes): one byte sign instruction where the codes' negation
// took an add of bytes in words, and a dot of unsigned bytes needs no
// magnitudes of its own. A mask made as bits times 0xff is made as a shift
// and a subtract.
type Signs struct{}

func (Signs) Name() string { return "signs" }

func (p Signs) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p Signs) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	var m *Kernel
	for i, n := 0, len(k.Nodes); i < n; i++ {
		if k.Nodes[i].Op != OpDot4 {
			continue
		}
		w, mask, ok := k.negatedBytes(k.Nodes[i].A)
		if !ok || k.wordBits(w, 6)&0x80808080 != 0 {
			continue
		}
		if m == nil {
			m = k.clone()
		}
		x := m.bin(OpSignBytes, ir.U32, m.Nodes[i].B, m.signWord(mask))
		nd := &m.Nodes[i]
		nd.Op, nd.A, nd.B = OpDot4U, w, x
	}
	if m == nil {
		return nil, false, nil
	}
	return []*Kernel{m}, true, nil
}

// signWord is a byte of one or minus one where mask's byte is 0 or 0xff:
// mask with each byte's low bit set. Where mask is a word of bits each its
// byte's lowest, times 0xff, it is those bits shifted a byte up less
// themselves, the same word mod 2^32, a shift and a subtract where the
// mask took a product.
func (k *Kernel) signWord(mask int) int {
	ones := k.u32(0x01010101)
	nd := k.Nodes[mask]
	for _, ab := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
		if v, ok := k.constWord(ab[1]); nd.Op == OpMul && ok && v == 0xff && k.wordBits(ab[0], 6)&^0x01010101 == 0 {
			m := k.bin(OpSub, ir.U32, k.bin(OpShl, ir.U32, ab[0], k.u32(8)), ab[0])
			return k.bin(OpOr, ir.U32, m, ones)
		}
	}
	return k.bin(OpOr, ir.U32, mask, ones)
}

// negatedBytes reports whether node x is the bytes of w negated where those
// of mask are set: w xor mask, plus mask's low bit a byte, added byte by
// byte (each byte's low seven bits summed, its top bit the two's xor) or as
// a word where no byte carries, and each byte of mask 0 or 0xff.
func (k *Kernel) negatedBytes(x int) (w, mask int, ok bool) {
	nd := k.Nodes[x]
	if nd.Op == OpAdd {
		w, mask, ok := k.flippedPlusOne(nd.A, nd.B)
		return w, mask, ok && k.noZeroByte(w)
	}
	if nd.Op != OpXor {
		return 0, 0, false
	}
	for _, sum := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
		a, b, ok := k.lowSums(sum[0])
		if !ok {
			continue
		}
		c, d, ok := k.topXor(sum[1])
		if !ok || !(a == c && b == d || a == d && b == c) {
			continue
		}
		if w, m, ok := k.flippedPlusOne(a, b); ok {
			return w, m, true
		}
	}
	return 0, 0, false
}

// flippedPlusOne reports whether nodes a and b, either way round, are w xor
// mask and mask's low bit a byte, mask's bytes each 0 or 0xff.
func (k *Kernel) flippedPlusOne(a, b int) (w, mask int, ok bool) {
	for _, uv := range [2][2]int{{a, b}, {b, a}} {
		u := k.Nodes[uv[0]]
		if u.Op != OpXor {
			continue
		}
		for _, wm := range [2][2]int{{u.A, u.B}, {u.B, u.A}} {
			if k.onesOf(uv[1], wm[1]) {
				return wm[0], wm[1], true
			}
		}
	}
	return 0, 0, false
}

// onesOf reports whether node one is byte mask m's low bit a byte: m's
// bytes 0 or 0xff and one m masked to 0x01010101, or m one times 0xff.
func (k *Kernel) onesOf(one, m int) bool {
	if !k.byteMask(m) {
		return false
	}
	if x, ok := k.masked(one, 0x01010101); ok && x == m {
		return true
	}
	nd := k.Nodes[m]
	for _, ab := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
		if v, ok := k.constWord(ab[1]); ok && v == 0xff && ab[0] == one {
			return true
		}
	}
	return false
}

// lowSums reports whether node x is a's low seven bits a byte plus b's.
func (k *Kernel) lowSums(x int) (a, b int, ok bool) {
	nd := k.Nodes[x]
	if nd.Op != OpAdd {
		return 0, 0, false
	}
	a, oka := k.masked(nd.A, 0x7f7f7f7f)
	b, okb := k.masked(nd.B, 0x7f7f7f7f)
	return a, b, oka && okb
}

// topXor reports whether node x is the top bit of each byte of a xor b.
func (k *Kernel) topXor(x int) (a, b int, ok bool) {
	y, ok := k.masked(x, 0x80808080)
	if !ok || k.Nodes[y].Op != OpXor {
		return 0, 0, false
	}
	return k.Nodes[y].A, k.Nodes[y].B, true
}

// masked reports whether node x is a value and the constant c, and which.
func (k *Kernel) masked(x int, c uint32) (int, bool) {
	nd := k.Nodes[x]
	if nd.Op != OpAnd {
		return 0, false
	}
	if v, ok := k.constWord(nd.B); ok && v == c {
		return nd.A, true
	}
	if v, ok := k.constWord(nd.A); ok && v == c {
		return nd.B, true
	}
	return 0, false
}

// byteMask reports whether node x's bytes are each 0 or 0xff: a word whose
// bytes are 0 or 1 times 0xff.
func (k *Kernel) byteMask(x int) bool {
	nd := k.Nodes[x]
	if nd.Op != OpMul {
		return false
	}
	for _, ab := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
		if v, ok := k.constWord(ab[1]); ok && v == 0xff && k.wordBits(ab[0], 6)&^0x01010101 == 0 {
			return true
		}
	}
	return false
}

// noZeroByte reports whether node x is a word of a table of constants none
// of whose bytes is zero: negated as its bits flipped and one added, a byte
// carries into the next only where it is zero.
func (k *Kernel) noZeroByte(x int) bool {
	nd := k.Nodes[x]
	if nd.Op != OpLoad && nd.Op != OpGather || k.Bufs[nd.Buf].Words == nil {
		return false
	}
	for _, w := range k.Bufs[nd.Buf].Words {
		if (w-0x01010101)&^w&0x80808080 != 0 {
			return false
		}
	}
	return true
}
