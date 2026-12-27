package ir

import (
	"strings"
	"testing"
)

// TestValidateBindingRefusesOneBufferInAPhase holds RULE 13 to the buffers a
// launch binds: a kernel reading one parameter and writing another passes
// Validate, and bound to one buffer it races between its workgroups.
//
// VIOLATION SIGNATURE. Bind scale's in and out to one buffer: ValidateBinding
// names the two parameters. Drop the binding check from phaseHazard and it
// passes.
func TestValidateBindingRefusesOneBufferInAPhase(t *testing.T) {
	k := scaleKernel(t, 128)
	apart := func(a, b int) bool { return a == b }
	one := func(a, b int) bool { return true }
	if err := k.ValidateBinding(apart, false); err != nil {
		t.Fatalf("in and out bound apart: %v", err)
	}
	if err := k.ValidateBinding(one, false); err == nil || !strings.Contains(err.Error(), "bound to one buffer") {
		t.Fatalf("in and out bound to one buffer: %v", err)
	}
	// A grid barrier orders the phases: the second launch reads what the
	// first wrote, and binding the first's input with the second's output
	// writes it in a phase that does not read it.
	p, err := Persist("t", []Part{{K: scaleKernel(t, 128), Groups: 2, Bind: []int{0, 1}},
		{K: scaleKernel(t, 128), Groups: 2, Bind: []int{1, 2}}}, 128, 2)
	if err != nil {
		t.Fatal(err)
	}
	pair := func(x, y int) func(a, b int) bool {
		return func(a, b int) bool { return a == b || a == x && b == y || a == y && b == x }
	}
	if err := p.K.ValidateBinding(pair(0, 2), false); err != nil {
		t.Fatalf("one buffer read before a grid barrier and written after it: %v", err)
	}
	if err := p.K.ValidateBinding(pair(1, 2), false); err == nil || !strings.Contains(err.Error(), "bound to one buffer") {
		t.Fatalf("one buffer read and written after the grid barrier: %v", err)
	}
	// One workgroup: a workgroup barrier orders the whole launch, as the
	// phases pass's kernels are ordered, the producer's output and the
	// consumer's input two parameters on one buffer.
	b := New("phases", [3]int{64, 1, 1})
	x, y, yr, z := b.Param("x", F32), b.Param("y", F32), b.Param("yr", F32), b.Param("z", F32)
	b.Store(y, b.TID(), b.Load(F32, x, b.TID(), 0), 0)
	b.Barrier()
	b.Store(z, b.TID(), b.Load(F32, yr, b.TID(), 0), 0)
	ph := built(t, b)
	if err := ph.ValidateBinding(pair(1, 2), true); err != nil {
		t.Fatalf("one workgroup, its phases a workgroup barrier apart: %v", err)
	}
	if err := ph.ValidateBinding(pair(1, 2), false); err == nil || !strings.Contains(err.Error(), "bound to one buffer") {
		t.Fatalf("many workgroups, a workgroup barrier between the write and the read: %v", err)
	}
}

// TestValidateBindingRefusesOnlyAReadOfAWrittenBuffer holds ValidateBinding
// to Validate's rule exactly: a phase is refused a buffer it reads through
// one parameter and writes through another, and nothing else. A buffer only
// written in a phase, through two parameters, is accepted, as one parameter
// only written is: a rotary map writes one buffer through two or four.
//
// VIOLATION SIGNATURE. Count a stored parameter as a reader (the check's
// `!loaded[r] && !stored[r]`): the write through two parameters is refused.
// Check loaded parameters as writers: the read through two is refused. Let a
// grid barrier not end the phase: the read after it is refused.
func TestValidateBindingRefusesOnlyAReadOfAWrittenBuffer(t *testing.T) {
	one := func(a, b int) bool { return a == b || a <= 2 && b <= 2 }
	thread := func(name string, f func(b *Builder, p, q, r Value)) *Kernel {
		b := New(name, [3]int{64, 1, 1})
		p, q, r := b.Param("p", F32), b.Param("q", F32), b.Param("r", F32)
		f(b, p, q, r)
		return built(t, b)
	}
	stores := thread("stores", func(b *Builder, p, q, _ Value) {
		b.Store(p, b.TID(), b.ConstF32(1), 0)
		b.Store(q, b.TID(), b.ConstF32(1), 64)
	})
	if err := stores.ValidateBinding(one, false); err != nil {
		t.Errorf("one buffer written through two parameters and read through none: %v", err)
	}
	readWrite := thread("readwrite", func(b *Builder, p, q, _ Value) {
		b.Store(q, b.TID(), b.Load(F32, p, b.TID(), 0), 0)
	})
	if err := readWrite.ValidateBinding(one, false); err == nil || !strings.Contains(err.Error(), "bound to one buffer") {
		t.Errorf("one buffer read through one parameter and written through another: %v", err)
	}
	reads := thread("reads", func(b *Builder, p, q, r Value) {
		b.Store(r, b.TID(), b.Load(F32, p, b.TID(), 0), 0)
		b.Store(r, b.TID(), b.Load(F32, q, b.TID(), 64), 64)
	})
	apartR := func(a, c int) bool { return a == c || a <= 1 && c <= 1 }
	if err := reads.ValidateBinding(apartR, false); err != nil {
		t.Errorf("one buffer read through two parameters and written through none: %v", err)
	}
	b := New("gridphases", [3]int{64, 1, 1})
	x, y, yr, z, sync := b.Param("x", F32), b.Param("y", F32), b.Param("yr", F32), b.Param("z", F32), b.Param("sync", U32)
	b.Store(y, b.TID(), b.Load(F32, x, b.TID(), 0), 0)
	b.GridBarrier(sync)
	b.Store(z, b.TID(), b.Load(F32, yr, b.TID(), 0), 0)
	gp := built(t, b)
	yy := func(a, c int) bool { return a == c || a >= 1 && a <= 2 && c >= 1 && c <= 2 }
	if err := gp.ValidateBinding(yy, false); err != nil {
		t.Errorf("one buffer written before a grid barrier and read after it: %v", err)
	}
}
