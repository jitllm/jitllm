package gpu

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer/ir"
)

type irKern struct{ k *ir.Kernel }

func (k irKern) Close()                                              {}
func (k irKern) Launch(groups, width int, bufs ...backend.Buf) error { return nil }
func (k irKern) IR() *ir.Kernel                                      { return k.k }

// TestAFormBindsAPhasesBuffersApart holds the form's binding to RULE 13: a
// code reading one own buffer and writing another passes, and the two laid
// on one device buffer (partForm.share's slot) are refused, naming the
// parameters.
//
// VIOLATION SIGNATURE. Lay the code's input and output on one slot:
// bindsApart refuses the form. Drop the check from compilePart and the
// combine of a split's planes, split again, reads and writes one buffer:
// a V100's prompt over mamba-130m's head read 5e-3 to 2.7e-2 from its
// forward in about one run in five.
func TestAFormBindsAPhasesBuffersApart(t *testing.T) {
	b := ir.New("combine", [3]int{64, 1, 1})
	in := b.Param("in", ir.F32)
	out := b.Param("out", ir.F32)
	i := b.Add(ir.U32, b.Mul(ir.U32, b.CTAID(), b.NTID()), b.TID())
	b.Store(out, i, b.Load(ir.F32, in, i, 64), 0)
	k, err := b.Done()
	if err != nil {
		t.Fatal(err)
	}
	f := &partForm{codes: []partCode{{k: irKern{k}}},
		args: [][]partArg{{{kind: partOwn, i: 0, read: true}, {kind: partOwn, i: 1, writes: true}}}}
	f.slot = []int{0, 1}
	if err := f.bindsApart(); err != nil {
		t.Fatalf("input and output on two buffers: %v", err)
	}
	f.slot = []int{0, 0}
	if err := f.bindsApart(); err == nil || !strings.Contains(err.Error(), "bound to one buffer") {
		t.Fatalf("input and output on one buffer: %v", err)
	}
	// One workgroup, the write and the read a workgroup barrier apart (the
	// phases pass's kernels): ordered, and bound to one buffer it passes.
	pb := ir.New("phases", [3]int{64, 1, 1})
	y, yr := pb.Param("y", ir.F32), pb.Param("yr", ir.F32)
	z := pb.Param("z", ir.F32)
	pb.Store(y, pb.TID(), pb.ConstF32(1), 0)
	pb.Barrier()
	pb.Store(z, pb.TID(), pb.Load(ir.F32, yr, pb.TID(), 0), 0)
	pk, err := pb.Done()
	if err != nil {
		t.Fatal(err)
	}
	ph := &partForm{codes: []partCode{{k: irKern{pk}, groups: 1}}, slot: []int{0, 1},
		args: [][]partArg{{{kind: partOwn, i: 0, writes: true}, {kind: partOwn, i: 0, read: true}, {kind: partOwn, i: 1, writes: true}}}}
	if err := ph.bindsApart(); err != nil {
		t.Fatalf("one workgroup, a workgroup barrier between the write and the read: %v", err)
	}
	ph.codes[0].groups = 2
	if err := ph.bindsApart(); err == nil || !strings.Contains(err.Error(), "own buffer 0") {
		t.Fatalf("two workgroups, a workgroup barrier between the write and the read: %v", err)
	}
	f.args[0][0] = partArg{kind: partTable, read: true}
	f.args[0][1] = partArg{kind: partTable, writes: true}
	if err := f.bindsApart(); err == nil {
		t.Fatal("input and output on one table")
	}
}
