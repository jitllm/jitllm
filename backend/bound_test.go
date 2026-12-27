package backend_test

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer/ir"
)

// boundSpills is a compiler whose build under a launch bound spills: 40
// registers and 64 bytes of stack a thread where the source asks
// .minnctapersm, 64 registers and none where it does not. Kernel "wide"
// spills 8 bytes at 64 registers under its bound and takes 72 without it,
// more than a workgroup of 1024 can have.
func boundSpills(src, entry string) (backend.Usage, error) {
	bound := strings.Contains(src, ".minnctapersm")
	switch {
	case entry == "wide" && bound:
		return backend.Usage{Regs: 64, Local: 8}, nil
	case entry == "wide":
		return backend.Usage{Regs: 72}, nil
	case bound:
		return backend.Usage{Regs: 40, Local: 64}, nil
	}
	return backend.Usage{Regs: 64}, nil
}

// TestASpillingBoundKeepsAGridResident compiles, on a stated V100 whose
// compiler spills under a launch bound, a kernel with no grid barrier and
// one with a grid barrier, each bound to six workgroups a multiprocessor.
// The first runs without its bound, spilling nothing; the second keeps the
// bound its residency rests on (RULE 13), its limit the occupancy of the
// registers the bound gave it, and a launch past that limit is refused. A
// kernel whose build without its bound could not launch its workgroup
// keeps the bound.
func TestASpillingBoundKeepsAGridResident(t *testing.T) {
	const units = 80
	d, err := backend.OpenOffline(backend.Target{API: "ptx", Arch: "sm_70", Units: units, Usage: boundSpills}, backend.Opts{})
	if err != nil {
		t.Fatal(err)
	}
	b := ir.New("plain", [3]int{256, 1, 1})
	out := b.Param("out", ir.U32)
	i := b.Add(ir.U32, b.Mul(ir.U32, b.CTAID(), b.Const(ir.U32, 256)), b.TID())
	b.Store(out, i, i, 0)
	plain, err := b.Done()
	if err != nil {
		t.Fatal(err)
	}
	plain.Resident = 6
	if _, err := d.Compile(plain); err != nil {
		t.Fatal(err)
	}
	c := d.Codes()[0]
	if strings.Contains(c.Source, ".minnctapersm") || c.IR.Resident != 0 || c.Regs != 64 {
		t.Errorf("a kernel with no grid barrier whose bound spills ran %d registers, resident %d, its bound in its source %v",
			c.Regs, c.IR.Resident, strings.Contains(c.Source, ".minnctapersm"))
	}

	grid, err := GridProbe(2, 256)
	if err != nil {
		t.Fatal(err)
	}
	grid.Resident = 6
	gk, err := d.Compile(grid)
	if err != nil {
		t.Fatal(err)
	}
	gc := d.Codes()[1]
	if !strings.Contains(gc.Source, ".minnctapersm") || gc.Regs != 40 {
		t.Fatalf("a grid barrier's kernel whose bound spills ran %d registers, its bound in its source %v: its residency rests on the bound",
			gc.Regs, strings.Contains(gc.Source, ".minnctapersm"))
	}
	limit, err := backend.GridLimit(d, gk)
	if err != nil {
		t.Fatal(err)
	}
	if want := gc.Resident; limit != want || limit < 6*units {
		t.Errorf("the grid's limit is %d, want the %d its bound's registers hold resident (at least %d)", limit, want, 6*units)
	}
	if err := gk.Launch(limit+1, 256); err == nil {
		t.Errorf("a grid barrier's launch of %d workgroups past its limit of %d ran", limit+1, limit)
	}
	if err := gk.Launch(limit, 256); err != nil {
		t.Errorf("a grid barrier's launch at its limit of %d: %v", limit, err)
	}

	w := ir.New("wide", [3]int{1024, 1, 1})
	wout := w.Param("out", ir.U32)
	wi := w.Add(ir.U32, w.Mul(ir.U32, w.CTAID(), w.Const(ir.U32, 1024)), w.TID())
	w.Store(wout, wi, wi, 0)
	wide, err := w.Done()
	if err != nil {
		t.Fatal(err)
	}
	wide.Resident = 1
	if _, err := d.Compile(wide); err != nil {
		t.Fatalf("a kernel whose build without its bound cannot launch its workgroup was refused: %v", err)
	}
	if wc := d.Codes()[2]; wc.Regs != 64 || !strings.Contains(wc.Source, ".minnctapersm") {
		t.Errorf("a workgroup of 1024 ran the build of %d registers, its bound in its source %v: without the bound it cannot launch",
			wc.Regs, strings.Contains(wc.Source, ".minnctapersm"))
	}
}
