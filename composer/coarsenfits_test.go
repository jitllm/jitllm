package composer

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// A row's quantize is a phase of the norm that wrote the row, at the narrow
// window as at the wide: its units take more elements where one unit a four
// elements would not fit the norm's workgroup.
func TestRowQuantizeJoinsItsNorm(t *testing.T) {
	dev := Device{Kind: DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Regs: 32, ThreadRegs: 255, Shared: 98304,
		ExactDiv: true, Matrix: [3]int{16, 16, 16}, ScaleAdd: true, HalfPairs: true, BytePerm: true, VectorLoads: true,
		RangeRegs: 83, Launch: 1267256, Group: 512}
	for _, width := range []int{4096, 5120} {
		for _, window := range []int{256, 32} {
			b := graph.New()
			n := b.Norm(b.In("x", width), jlm.RoleAttnNorm, 1e-5)
			f := map[jlm.Role]jlm.Type{jlm.RoleAttnNorm: jlm.TypeF32}
			for _, role := range []jlm.Role{jlm.RoleAttnQ, jlm.RoleAttnK, jlm.RoleAttnV} {
				b.Out(b.MatVec(n, role, 1024))
				f[role] = jlm.TypeQ4S
			}
			ks, err := Default().formKernels(Request{Graph: b.G, Part: PartBlock, Formats: f,
				Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: window}, Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			if len(ks) != 2 {
				for _, k := range ks {
					t.Logf("%s over %v", k.Name, k.Space)
				}
				t.Errorf("width %d, window %d: %d kernels, want the norm with its quantize, and the products", width, window, len(ks))
			}
		}
	}
}
