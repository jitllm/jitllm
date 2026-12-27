package composer

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUSplitRunsFitTheRegisters forms the prompt matvecs of formats whose
// rows' byte dots pass the int16 bound on an AVX2 tier with no VNNI: a
// grid format's split runs hold more than the sixteen vector registers and
// are formed whole without being refused first, and the K-quants' fit and
// stay split.
func TestCPUSplitRunsFitTheRegisters(t *testing.T) {
	arm := cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierAVX2), cpu.WithoutVNNI())}
	for _, c := range []struct {
		typ   quant.Type
		split bool
	}{
		{quant.IQ2_XXS, false}, {quant.IQ2_XS, false}, {quant.IQ2_S, false}, {quant.IQ3_XXS, false},
		{quant.Q5_0, true}, {quant.Q5_1, true}, {quant.Q5_K, true}, {quant.Q6_K, true},
	} {
		jt, ok := jlm.TypeOf(c.typ)
		if !ok {
			t.Fatalf("%v has no container type", c.typ)
		}
		for _, rows := range []int{4, 512} {
			req := Request{Graph: graph.MatVec(jlm.RoleOutput, 1024, 2048), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt}, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(arm)}
			ks, err := Default().formKernels(req)
			if err != nil {
				t.Fatalf("%v at %d rows: %v", c.typ, rows, err)
			}
			jammed := 0
			for _, k := range ks {
				if k.Jam < 2 {
					continue
				}
				jammed++
				if k.Split != c.split || k.Unsplit {
					t.Errorf("%v at %d rows: a kernel jamming %d rows split %v, refused split %v; want split %v and no refusal", c.typ, rows, k.Jam, k.Split, k.Unsplit, c.split)
				}
			}
			if jammed == 0 {
				t.Errorf("%v at %d rows: no kernel jams rows", c.typ, rows)
			}
		}
	}
}
