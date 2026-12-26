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
	if err := k.ValidateBinding(apart); err != nil {
		t.Fatalf("in and out bound apart: %v", err)
	}
	if err := k.ValidateBinding(one); err == nil || !strings.Contains(err.Error(), "bound to one buffer") {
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
	if err := p.K.ValidateBinding(pair(0, 2)); err != nil {
		t.Fatalf("one buffer read before a grid barrier and written after it: %v", err)
	}
	if err := p.K.ValidateBinding(pair(1, 2)); err == nil || !strings.Contains(err.Error(), "bound to one buffer") {
		t.Fatalf("one buffer read and written after the grid barrier: %v", err)
	}
}
