package composer

import (
	"fmt"

	"github.com/jitllm/jitllm/composer/ir"
)

// ResidentWalk is a kernel of elements threads in workgroups of threads,
// each workgroup holding words words of workgroup memory: it copies them
// from its input, each thread then walks trips steps through chain, a
// buffer of chain words, each step's index the word the last read, and
// writes where it ended beside a word of its workgroup memory. A step waits
// on the one before it and on nothing its unit's other workgroups do, so a
// launch of no more workgroups than the device holds at once takes one
// walk's time and one of more takes two: what a device's residency is
// measured by (probe.Resident). The steps read device memory: a unit issues
// reads of workgroup memory not much faster than one returns, and an RTX
// 4070's units, walking more than twelve subgroups through it, ran longer
// with every workgroup resident. words is a whole number of threads.
func ResidentWalk(d Device, threads, words, chain, trips, elements int) (*ir.Kernel, error) {
	if threads <= 0 || words <= 0 || words%threads != 0 || chain <= 0 || trips <= 0 || elements <= 0 {
		return nil, fmt.Errorf("composer: a resident walk of %d threads over %d words, a chain of %d, %d trips and %d elements", threads, words, chain, trips, elements)
	}
	k := &Kernel{Name: fmt.Sprintf("resident_walk_%d_%d", threads, words), Space: []int{elements}, Group: threads}
	in := k.buf(Buf{Kind: BufIn, Elem: ir.U32, Extent: words})
	links := k.buf(Buf{Kind: BufIn, Elem: ir.U32, Extent: chain})
	held := k.buf(Buf{Kind: BufShared, Elem: ir.U32, Size: words})
	out := k.buf(Buf{Kind: BufOut, Elem: ir.U32, Extent: elements})
	fill := k.loop(words, -1)
	k.Loops[fill].Spread = true
	at := k.add(Node{Op: OpIter, Type: ir.U32, At: fill})
	word := k.add(Node{Op: OpLoad, Type: ir.U32, Buf: in, A: at})
	walk := k.loop(trips, -1)
	k.Loops[walk].Serial = true
	step := k.add(Node{Op: OpFold, Type: ir.U32, At: walk, B: k.u32(0)})
	k.Nodes[step].A = k.add(Node{Op: OpLoad, Type: ir.U32, Buf: links, A: step})
	kept := k.add(Node{Op: OpLoad, Type: ir.U32, Buf: held, A: k.add(Node{Op: OpRem, Type: ir.U32, A: step, B: k.u32(words)})})
	k.Stores = []Store{
		{Buf: held, Ix: at, Val: word, At: fill},
		{Barrier: true, At: -1},
		{Buf: out, Ix: k.add(Node{Op: OpCoord, Type: ir.U32}), Val: k.add(Node{Op: OpAdd, Type: ir.U32, A: step, B: kept}), At: -1},
	}
	l, err := gpuLowering{}.Lower(k, d)
	return l.GPU, err
}
