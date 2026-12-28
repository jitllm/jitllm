package composer

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// A matvec over grid weights keeps its activation f32: no kernel of it sums
// int8 products, where a K-quant's matvec does.
func TestGridMatVecKeepsFloatActivations(t *testing.T) {
	dev := Device{Kind: DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Regs: 32, ThreadRegs: 255, Shared: 98304,
		ExactDiv: true, ScaleAdd: true, VectorLoads: true, Launch: 1267256, Group: 512}
	byteDots := func(typ jlm.Type) int {
		b := graph.New()
		b.Out(b.MatVec(b.In("x", 1024), jlm.RoleAttnQ, 1024))
		ks, err := Default().formKernels(Request{Graph: b.G, Part: PartBlock, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: typ},
			Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 256}, Device: dev})
		if err != nil {
			t.Fatalf("%s: %v", typ, err)
		}
		n := 0
		for _, k := range ks {
			for _, nd := range k.Nodes {
				if nd.Op.byteDot() {
					n++
				}
			}
		}
		return n
	}
	if byteDots(jlm.TypeQ4S) == 0 {
		t.Fatal("a Q4 matvec formed no int8 product: this gate reads nothing")
	}
	for _, typ := range []jlm.Type{jlm.TypeIQ1S, jlm.TypeIQ1M, jlm.TypeIQ2XXS, jlm.TypeIQ2XS, jlm.TypeIQ2S, jlm.TypeIQ3XXS, jlm.TypeIQ3S} {
		if n := byteDots(typ); n != 0 {
			t.Errorf("%s: %d int8 products, want f32 activations", typ, n)
		}
	}
}
