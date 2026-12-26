package cpudev

import (
	"errors"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
)

func TestACallOnClosedCodeIsAFaultNotAPanic(t *testing.T) {
	d := &Device{}
	if d.Fault() != nil {
		t.Fatal("a fresh device holds a fault")
	}
	for _, long := range []bool{false, true} {
		d.fault.Store(nil)
		d.call(&Code{code: new(cpu.Code), long: long}, &cpu.Args{})
		if err := d.Fault(); !errors.Is(err, cpu.ErrClosedCode) {
			t.Errorf("long=%v: Fault = %v, want ErrClosedCode", long, err)
		}
	}
}
