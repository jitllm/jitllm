package composer

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUZerosHoldNoRegisterAcrossTheLoops holds a decode matvec whose
// streamed form starts a sum at zero in each of many rows loops to that
// form: a float zero is made where it is read, so it does not take one of
// the registers the constants hold across every loop, and the form that
// would run out of them with a zero held there binds.
func TestCPUZerosHoldNoRegisterAcrossTheLoops(t *testing.T) {
	arms := []struct {
		name string
		arm  cpuArm
	}{
		{"host", cpuArm{tg: cpu.New()}},
		{"avx2", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierAVX2), cpu.WithoutVNNI())}},
		{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}},
	}
	for _, a := range arms {
		for _, typ := range []quant.Type{quant.IQ4_XS, quant.Q4_K, quant.Q6_K} {
			jt, ok := jlm.TypeOf(typ)
			if !ok {
				t.Fatalf("%v has no container type", typ)
			}
			req := Request{Graph: graph.MatVec(jlm.RoleOutput, 1024, 2048), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt}, Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(a.arm)}
			ks, err := Default().formKernels(req)
			if err != nil {
				t.Fatalf("%s %v: %v", a.name, typ, err)
			}
			streamed := false
			for _, k := range ks {
				streamed = streamed || slices.Contains(k.Passes, "streams")
			}
			if !streamed {
				t.Errorf("%s %v: the decode matvec is not streamed", a.name, typ)
			}
		}
	}
}
