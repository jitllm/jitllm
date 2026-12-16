package composer

import (
	"fmt"
	"time"

	"github.com/jitllm/jitllm/composer/ir"
)

// PageGate is the check a block whose experts page through the card's page
// space makes after its router, before its experts run: its selection of k
// of experts experts against its page table, a word an expert, the high bit
// set where the space does not hold the expert's page. It writes the
// selection to the bell -- host memory the device maps, words [0, k) -- and
// raises the bell's flag at word k where an expert missed, then waits, at
// most bound, for the host to fill the pages, write the table and move the
// gate's word (ir.OpGate); word k+1 is the fault a wait past its bound
// raises. Buffers: the selection, the table, the gate, the bell.
//
// It is one workgroup: launched as one, it waits on the host alone.
func PageGate(d Device, k, experts int, bound time.Duration) (*ir.Kernel, error) {
	if k <= 0 || experts <= 0 || bound <= 0 {
		return nil, fmt.Errorf("composer: a page gate over %d of %d experts, bound %v", k, experts, bound)
	}
	n := &Kernel{Name: fmt.Sprintf("page_gate_%d_%d", k, experts), Space: []int{1}, Group: ir.SubgroupLanes}
	sel := n.buf(Buf{Kind: BufIn, Elem: ir.U32, Extent: k})
	tab := n.buf(Buf{Kind: BufIn, Elem: ir.U32, Extent: experts})
	gate := n.buf(Buf{Kind: BufIn, Elem: ir.U32, Extent: 1})
	bell := n.buf(Buf{Kind: BufOut, Elem: ir.U32, Extent: PageGateWords(k)})
	miss := n.u32(0)
	for j := range k {
		e := n.add(Node{Op: OpLoad, Type: ir.U32, Buf: sel, A: n.u32(j)})
		t := n.add(Node{Op: OpLoad, Type: ir.U32, Buf: tab, A: n.bin(OpMin, ir.U32, e, n.u32(experts-1))})
		miss = n.bin(OpOr, ir.U32, miss, n.bin(OpShr, ir.U32, t, n.u32(31)))
		n.Stores = append(n.Stores, Store{Buf: bell, Ix: n.u32(j), Val: e, At: -1})
	}
	n.Stores = append(n.Stores, Store{Gate: true, Buf: gate, Bell: bell, Flag: k, Val: miss, Bound: bound, At: -1})
	l, err := gpuLowering{}.Lower(n, d)
	return l.GPU, err
}

// PageGateWords is the bell words a page gate over k experts uses: the
// selection, the flag and the fault.
func PageGateWords(k int) int { return k + ir.GateWords }

// PageMiss is the page table's word for an expert the space does not hold.
const PageMiss = ^uint32(0)
