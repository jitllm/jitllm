package ir

import (
	"strings"
	"testing"
	"time"
)

// TestGateOwnsNoWordOfItsGate: the host alone moves a gate's word, so a
// kernel that stores to it is refused, as is a gate whose buffers are not
// u32 parameters; the bound and the flag word survive the op's encoding.
func TestGateOwnsNoWordOfItsGate(t *testing.T) {
	build := func(store bool, elem Type) error {
		b := New("g", [3]int{32, 1, 1})
		gate, bell := b.Param("gate", elem), b.Param("bell", U32)
		armed := b.Const(U32, 1)
		if store {
			b.Store(gate, b.Const(U32, 0), armed, 0)
		}
		b.Gate(gate, bell, armed, 5, 3*time.Second)
		k, err := b.Done()
		if err != nil {
			return err
		}
		return k.Validate()
	}
	if err := build(false, U32); err != nil {
		t.Fatalf("a well-formed gate: %v", err)
	}
	if err := build(true, U32); err == nil || !strings.Contains(err.Error(), "only the host moves") {
		t.Fatalf("a kernel storing to its gate's word passed: %v", err)
	}
	if err := build(false, F32); err == nil || !strings.Contains(err.Error(), "not u32") {
		t.Fatalf("an f32 gate passed: %v", err)
	}
	b := New("g", [3]int{32, 1, 1})
	b.Gate(b.Param("gate", U32), b.Param("bell", U32), b.Const(U32, 1), 9, 1500*time.Millisecond)
	k, err := b.Done()
	if err == nil {
		err = k.Validate()
	}
	if err != nil {
		t.Fatal(err)
	}
	for _, o := range k.Ops {
		if o.Kind == OpGate {
			if bound, flag := GateBound(o); bound != 1500*time.Millisecond || flag != 9 {
				t.Fatalf("the gate's bound and flag read back as %v and %d", bound, flag)
			}
			return
		}
	}
	t.Fatal("no gate op")
}
