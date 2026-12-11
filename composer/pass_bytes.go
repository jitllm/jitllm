package composer

import "github.com/jitllm/jitllm/composer/ir"

// ByteTables reads, byte by byte from the table's words, each table lookup
// (OpBytes) that runs outside vector lanes: a byte shuffle looks bytes up in
// a vector register, and a value held in a general register is a word the
// lanes did not take. A kernel keeps the lookups of one table, its first,
// which the lowering holds in one slot.
type ByteTables struct{}

func (ByteTables) Name() string { return "bytetables" }

func (ByteTables) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return eachKernel(ByteTables{}.Name(), ks, func(k *Kernel) ([]*Kernel, bool, error) {
		hs := k.Homes()
		var scalar []int
		table := -1
		for i, nd := range k.Nodes {
			if nd.Op != OpBytes {
				continue
			}
			if h := hs[i]; h < 0 || k.Loops[h].Lanes == 0 && k.Loops[h].Wide == 0 || table >= 0 && k.Bufs[nd.Buf].Operand != k.Bufs[table].Operand {
				scalar = append(scalar, i)
				continue
			}
			if table < 0 {
				table = nd.Buf
			}
		}
		if len(scalar) == 0 {
			return nil, false, nil
		}
		m := k.clone()
		for _, i := range scalar {
			m.redirectAll(i, m.bytesByWord(i))
		}
		m.compact()
		return []*Kernel{m}, true, nil
	})
}

// bytesByWord is lookup i made of loads of its table's words: each byte's
// word, shifted to the byte and joined at its place.
func (k *Kernel) bytesByWord(i int) int {
	nd := k.Nodes[i]
	U := ir.U32
	w := -1
	for b := range 4 {
		q := nd.A
		if b > 0 {
			q = k.bin(OpShr, U, q, k.u32(8*b))
		}
		q = k.bin(OpAnd, U, q, k.u32(15))
		word := k.add(Node{Op: OpLoad, Type: U, Buf: nd.Buf, A: k.bin(OpShr, U, q, k.u32(2))})
		e := k.bin(OpAnd, U, k.bin(OpShr, U, word, k.bin(OpMul, U, k.bin(OpAnd, U, q, k.u32(3)), k.u32(8))), k.u32(0xff))
		if b == 0 {
			w = e
			continue
		}
		w = k.bin(OpAdd, U, w, k.bin(OpShl, U, e, k.u32(8*b)))
	}
	return w
}
