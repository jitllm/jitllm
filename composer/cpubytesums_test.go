package composer

import (
	"runtime"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUByteSumsAddBytesInLanes holds IQ1's decode and prompt matvec, on
// every host tier, to adding its codes' delta byte by byte in the lanes
// (ByteSums): each form has an OpAddBytes, and no byte dot reads a sum the
// carry-free idiom still makes. TestComposedCPUMatVec holds the values.
func TestCPUByteSumsAddBytesInLanes(t *testing.T) {
	arms := []namedArm{{"host", hostArm()}}
	if runtime.GOARCH == "amd64" {
		arms = append(arms, namedArm{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}})
	}
	for _, arm := range arms {
		for _, typ := range []quant.Type{quant.IQ1_S, quant.IQ1_M} {
			jt, _ := jlm.TypeOf(typ)
			for _, rows := range []int{1, 512} {
				req := Request{Graph: graph.MatVec(jlm.RoleOutput, 1024, 2048), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt}, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(arm.on)}
				ks, _, err := Default().FormKernels(req)
				if err != nil {
					t.Fatal(err)
				}
				adds, idioms := 0, 0
				for _, k := range ks {
					for _, nd := range k.Nodes {
						if nd.Op == OpAddBytes {
							adds++
						}
						if nd.Op != OpDot4 && nd.Op != OpDot4U {
							continue
						}
						for _, x := range []int{nd.A, nd.B} {
							if _, _, ok := k.byteSum(x); ok {
								idioms++
							}
						}
					}
				}
				if adds == 0 || idioms > 0 {
					t.Errorf("%s %v at %d rows: %d byte adds, %d dots reading the carry-free idiom", arm.name, typ, rows, adds, idioms)
				}
			}
		}
	}
}
