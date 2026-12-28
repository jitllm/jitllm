package composer

import (
	"fmt"

	"github.com/jitllm/jitllm/composer/ir"
)

// ResidentWalk is a kernel of elements threads in workgroups of threads,
// each workgroup holding words words of workgroup memory: it copies them
// from its input, and its first thread then walks trips steps through them,
// each step's index the word the last read; every thread writes where it
// ended. One thread walks because a unit reads only so many lanes a clock:
// with every thread walking, the RTX 4070 read one walk's time up to 16
// resident warps a unit and longer past it, and a V100 up to 40, so a unit
// holding more was counted short. A step waits on the one before it and on
// nothing its unit's other workgroups do, so a launch of no more workgroups than the device holds at once takes
// one walk's time and one of more takes two: what a device's residency is
// measured by (probe.Resident). words is a whole number of threads.
func ResidentWalk(d Device, threads, words, trips, elements int) (*ir.Kernel, error) {
	if threads <= 0 || words <= 0 || words%threads != 0 || trips <= 0 || elements <= 0 {
		return nil, fmt.Errorf("composer: a resident walk of %d threads over %d words, %d trips and %d elements", threads, words, trips, elements)
	}
	k := &Kernel{Name: fmt.Sprintf("resident_walk_%d_%d", threads, words), Space: []int{elements}, Group: threads}
	in := k.buf(Buf{Kind: BufIn, Elem: ir.U32, Extent: words})
	held := k.buf(Buf{Kind: BufShared, Elem: ir.U32, Size: words})
	out := k.buf(Buf{Kind: BufOut, Elem: ir.U32, Extent: elements})
	fill := k.loop(words, -1)
	k.Loops[fill].Spread = true
	at := k.add(Node{Op: OpIter, Type: ir.U32, At: fill})
	word := k.add(Node{Op: OpLoad, Type: ir.U32, Buf: in, A: at})
	first := k.bin(OpLess, ir.Pred, k.bin(OpRem, ir.U32, k.add(Node{Op: OpCoord, Type: ir.U32}), k.u32(threads)), k.u32(1))
	walk := k.loop(trips, -1)
	k.Loops[walk].Serial = true
	k.Loops[walk].Count = 1 + k.add(Node{Op: OpSelect, Type: ir.U32, A: first, B: k.u32(trips), C: k.u32(0)})
	step := k.add(Node{Op: OpFold, Type: ir.U32, At: walk, B: k.u32(0)})
	k.Nodes[step].A = k.add(Node{Op: OpLoad, Type: ir.U32, Buf: held, A: step})
	k.Stores = []Store{
		{Buf: held, Ix: at, Val: word, At: fill},
		{Barrier: true, At: -1},
		{Buf: out, Ix: k.add(Node{Op: OpCoord, Type: ir.U32}), Val: step, At: -1},
	}
	l, err := gpuLowering{}.Lower(k, d)
	return l.GPU, err
}
