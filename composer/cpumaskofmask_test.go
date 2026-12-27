package composer

import (
	"runtime"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUMasksOneWordOnce holds the decode and prompt matvec of the types
// whose sign and index fields are masked twice as decoded (IQ2_XXS's and
// IQ3_XXS's signs, IQ4_XS's scales), on every host tier, to one mask where
// a constant mask reads another's only result. TestComposedCPUMatVec holds
// the values.
func TestCPUMasksOneWordOnce(t *testing.T) {
	arms := []namedArm{{"host", hostArm()}}
	if runtime.GOARCH == "amd64" {
		arms = append(arms, namedArm{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}})
	}
	for _, arm := range arms {
		for _, typ := range []quant.Type{quant.IQ2_XXS, quant.IQ3_XXS, quant.IQ4_XS} {
			jt, _ := jlm.TypeOf(typ)
			for _, rows := range []int{1, 512} {
				req := Request{Graph: graph.MatVec(jlm.RoleOutput, 1024, 2048), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt}, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(arm.on)}
				ks, _, err := Default().FormKernels(req)
				if err != nil {
					t.Fatal(err)
				}
				twice := 0
				for _, k := range ks {
					for i, nd := range k.Nodes {
						if nd.Op != OpAnd || k.uses(i) == 0 {
							continue
						}
						for _, p := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
							in := k.Nodes[p[0]]
							if _, ok := k.constWord(p[1]); !ok || in.Op != OpAnd || k.uses(p[0]) != 1 {
								continue
							}
							_, ca := k.constWord(in.A)
							_, cb := k.constWord(in.B)
							if ca || cb {
								twice++
							}
						}
					}
				}
				if twice > 0 {
					t.Errorf("%s %v at %d rows: %d constant masks of a constant mask", arm.name, typ, rows, twice)
				}
			}
		}
	}
}
