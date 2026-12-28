package composer

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUWalksMostOfAWeightPastItsTail holds a weight plane that a tail
// reads at strides no loop can walk to its main loop's walk: the main loop's
// loads take a cursor, and a plane none of whose strides a loop walks for
// most of its reads takes no copy for the few it could.
func TestCPUWalksMostOfAWeightPastItsTail(t *testing.T) {
	arm := cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierAVX2), cpu.WithoutVNNI())}
	for _, c := range []struct {
		typ    quant.Type
		walked bool
	}{
		{quant.IQ1_M, true}, {quant.IQ2_XS, true}, {quant.IQ2_S, true}, {quant.IQ2_XXS, false}, {quant.IQ4_XS, false},
	} {
		jt, ok := jlm.TypeOf(c.typ)
		if !ok {
			t.Fatalf("%v has no container type", c.typ)
		}
		for _, rows := range []int{1, 4, 512} {
			req := Request{Graph: graph.MatVec(jlm.RoleOutput, 1024, 2048), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt}, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(arm)}
			ks, err := Default().formKernels(req)
			if err != nil {
				t.Fatalf("%v at %d rows: %v", c.typ, rows, err)
			}
			most := 0
			for _, k := range ks {
				live := k.Live()
				all, walked := map[int]int{}, map[int]int{}
				for i, nd := range k.Nodes {
					if nd.Op != OpLoad || !live[i] || k.Bufs[nd.Buf].Operand.Kind != OperandWeight {
						continue
					}
					b := k.Bufs[nd.Buf].Base
					all[b]++
					if nd.Ptr > 0 {
						walked[b]++
					}
				}
				for b, n := range all {
					switch w := walked[b]; {
					case w > 0 && 2*w <= n:
						t.Errorf("%v at %d rows, %s: %d of a plane's %d loads walk a copy of its address", c.typ, rows, k.Name, w, n)
					case 2*w > n:
						most++
					}
				}
			}
			if c.walked && most == 0 {
				t.Errorf("%v at %d rows: no weight plane is walked", c.typ, rows)
			}
		}
	}
}
