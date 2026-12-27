package composer_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestFloatSegmentsFollowTheMatrix forms a router's matvec of 256 rows over
// 2048 with an f32 bias on a V100's statement, its matrix f32 and Q4_K:
// over the float matrix the workgroup split takes more segments than Max
// (Split.Floats), over the quantized one exactly what it takes with Floats
// off, the float bias beside it raising nothing.
func TestFloatSegmentsFollowTheMatrix(t *testing.T) {
	v100 := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32, Shared: 96 << 10, GroupShared: 96 << 10}
	launches := func(r *composer.Registry, matrix jlm.Type, norm bool) string {
		t.Helper()
		b := graph.New()
		x := b.In("x", 2048)
		if norm {
			x = b.Norm(x, jlm.RoleAttnNorm, 1e-5)
		}
		b.Out(b.MatVec(x, jlm.RoleAttnQ, 256, jlm.RoleAttnQBias))
		formats := map[jlm.Role]jlm.Type{jlm.RoleAttnQ: matrix, jlm.RoleAttnQBias: jlm.TypeF32, jlm.RoleAttnNorm: jlm.TypeF32}
		var out []string
		for _, c := range formWith(t, r, b.G, formats, v100) {
			if slices.ContainsFunc(c.Binds, func(bd composer.Binding) bool { return bd.Operand.Kind == composer.OperandWeight }) {
				out = append(out, fmt.Sprintf("%dx%d", c.Groups, c.GPU.Group[0]))
			}
		}
		return fmt.Sprint(out)
	}
	for _, norm := range []bool{false, true} {
		for _, m := range []jlm.Type{jlm.TypeF32, jlm.TypeQ4S} {
			on, off := launches(composer.Default(), m, norm), launches(withoutFloatSegments(composer.Default()), m, norm)
			t.Logf("%v, norm %v: %s, Floats off %s", m, norm, on, off)
			if float := m == jlm.TypeF32; float == (on == off) {
				t.Fatalf("%v matrix, norm %v: launches %s with Floats, %s without", m, norm, on, off)
			}
		}
	}
}

func withoutFloatSegments(r *composer.Registry) *composer.Registry {
	p := r.Profile(composer.DeviceGPU)
	p.Passes = slices.Clone(p.Passes)
	for i, x := range p.Passes {
		if s, ok := x.(composer.Split); ok {
			s.Floats = 0
			p.Passes[i] = s
		}
	}
	r.SetProfile(composer.DeviceGPU, p)
	return r
}
