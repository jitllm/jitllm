package composer

import (
	"slices"

	"github.com/jitllm/jitllm/composer/ir"
)

// Tables holds each code table a workgroup's threads read in workgroup
// memory: the workgroup copies the table's words in before its body runs,
// a barrier between, and every read of the table is of its copy. A grid
// type's lanes each read the entry their own index names, which in device
// memory is a pass of its cache for each line the lanes touch and in
// workgroup memory one for each bank they share. Words caps a table's
// words; a kernel past the device's workgroup memory with the copies keeps
// its tables where they are.
type Tables struct {
	Words int
}

func (Tables) Name() string { return "tables" }

func (p Tables) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p Tables) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	if k.Group <= 0 {
		return nil, false, nil
	}
	read := map[int]bool{}
	for _, nd := range k.Nodes {
		if nd.Op == OpLoad && k.codeTable(nd.Buf, p.Words) {
			read[nd.Buf] = true
		}
	}
	if len(read) == 0 {
		return nil, false, nil
	}
	var tables []int
	words := 0
	for b := range k.Bufs {
		if read[b] {
			tables = append(tables, b)
			words += len(k.Bufs[b].Words)
		}
	}
	if gs := d.groupShared(); gs > 0 && sharedBytes(k)+4*words > gs {
		return nil, false, nil
	}
	m := k.clone()
	held := map[int]int{}
	for _, b := range tables {
		held[b] = m.buf(Buf{Kind: BufShared, Elem: ir.U32, Size: len(k.Bufs[b].Words)})
	}
	for i, nd := range m.Nodes {
		if at, ok := held[nd.Buf]; ok && nd.Op == OpLoad {
			m.Nodes[i].Buf = at
		}
	}
	var copies []Store
	for _, b := range tables {
		copies = append(copies, m.copyTable(b, held[b], d)...)
	}
	copies = append(copies, Store{Barrier: true, At: -1})
	// After the weight words a thread asks the cache for first, so they
	// come in under the copy.
	lead := 0
	for lead < len(m.Stores) && m.Stores[lead].Touch {
		lead++
	}
	m.Stores = slices.Concat(m.Stores[:lead], copies, m.Stores[lead:])
	return []*Kernel{m}, true, nil
}

// codeTable reports whether buffer b is a code table of at most most
// words, read as it is bound.
func (k *Kernel) codeTable(b, most int) bool {
	bf := k.Bufs[b]
	return bf.Kind == BufIn && bf.Operand.Kind == OperandTable && bf.Operand.Table == TableCodes &&
		len(bf.Words) > 0 && len(bf.Words) <= most
}

// copyTable is the stores copying table b into workgroup array to, a loop
// its threads deal the words over: a word a thread, in a guard where the
// words come in whole warps, so a warp past the last takes no trip; else a
// surplus thread copies the last word again (RULE 13: the word it stores is
// the one the table holds).
func (k *Kernel) copyTable(b, to int, d Device) []Store {
	n := len(k.Bufs[b].Words)
	wrap := k.loop(n, -1)
	k.Loops[wrap].Spread = true
	raw := k.add(Node{Op: OpIter, At: wrap, Type: ir.U32})
	at, ix := wrap, -1
	if w := d.warp(); w > 0 && n%w == 0 && k.Group%w == 0 {
		guard := k.loop(1, wrap)
		in := k.add(Node{Op: OpLess, Type: ir.Pred, A: raw, B: k.u32(n)})
		count := k.add(Node{Op: OpSelect, Type: ir.U32, A: in, B: k.u32(1), C: k.u32(0)})
		k.Loops[guard].Count, k.Loops[guard].Kept = count+1, true
		at, ix = guard, k.bin(OpAdd, ir.U32, raw, k.add(Node{Op: OpIter, At: guard, Type: ir.U32}))
	}
	if ix < 0 {
		ix = k.bin(OpMin, ir.U32, raw, k.u32(n-1))
	}
	v := k.add(Node{Op: OpLoad, Type: ir.U32, Buf: b, A: ix})
	return []Store{{Buf: to, Ix: ix, Val: v, At: at}}
}
