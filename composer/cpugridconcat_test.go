package composer

import (
	"math"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// TestComposedCPUGridConcat runs a concatenation over a grid of rows of its
// own -- a stride-2 depthwise convolution's 9 rows of a 36-row step -- on the
// CPU: the convolution's rows beside a matrix of them, doubled, sliced and
// summed in pairs, held to the oracle. The concatenation, the slice or the
// sum forced to the step's rows, or to fewer than the grid's (Misrowed), is
// the violation.
func TestComposedCPUGridConcat(t *testing.T) {
	const H, W, C, K, S, E = 6, 6, 4, 3, 2, 6
	rng := rand.New(rand.NewSource(43))
	dev := cpuDevice(hostArm())
	Ho, Wo := (H+S-1)/S, (W+S-1)/S
	b := graph.New()
	x := b.In("x", C)
	conv := b.Emit(graph.OpConv, []graph.ValueID{x}, []graph.Result{{Name: "conv", Width: C, Rows: Ho * Wo}},
		[]graph.Binding{{Role: jlm.RoleVInvDwMid, K: C, Rows: K * K}}, graph.Attrs{Taps: K, GridW: W, Stride: S}, nil, nil)[0]
	up := b.MatVec(conv, jlm.RoleVInvPwExp, E)
	cat := b.Emit(graph.OpConcat, []graph.ValueID{conv, up}, []graph.Result{{Name: "cat", Width: C + E}}, nil, graph.Attrs{}, nil, nil)[0]
	sl := b.Emit(graph.OpSlice, []graph.ValueID{b.Add(cat, cat)}, []graph.Result{{Name: "sl", Width: C + E - 2}}, nil, graph.Attrs{Offset: 1, Width: C + E - 2}, nil, nil)[0]
	b.Out(b.Emit(graph.OpReduce, []graph.ValueID{sl}, []graph.Result{{Name: "sum", Width: (C + E - 2) / 2}}, nil, graph.Attrs{Fn: graph.MapAdd, Span: 2}, nil, nil)[0])
	gr := b.G
	in := RandRow(rng, H*W*C, 1)
	filt := RandRow(rng, K*K*C, 0.5)
	w := RandRow(rng, E*C, 1/math.Sqrt(C))
	cv := make([]float32, Ho*Wo*C)
	oracle.DWConv32(cv, in, H, W, C, K, S, filt)
	want := make([]float32, 0, Ho*Wo*(C+E-2)/2)
	for r := range Ho * Wo {
		row := append([]float32(nil), cv[r*C:(r+1)*C]...)
		for e := range E {
			s := 0.0
			for c := range C {
				s += float64(w[e*C+c]) * float64(cv[r*C+c])
			}
			row = append(row, float32(s))
		}
		for i := 1; i < C+E-1; i += 2 {
			want = append(want, 2*row[i]+2*row[i+1])
		}
	}
	roles := map[jlm.Role][]float32{jlm.RoleVInvDwMid: filt, jlm.RoleVInvPwExp: w}
	formats := map[jlm.Role]jlm.Type{jlm.RoleVInvDwMid: jlm.TypeF32, jlm.RoleVInvPwExp: jlm.TypeF32}
	step := Step{Rows: H * W, Page: 64, Keys: 1, ActWindow: 32}
	run := func(r *Registry) ([]float32, error) {
		_, codes, err := r.Form(Request{Graph: gr, Formats: formats, Step: step, Device: dev})
		if err != nil {
			return nil, err
		}
		return gridRowsRun(hostArm(), codes, gr, step.Rows, in, roles, [3][]uint32{})
	}
	got, err := run(Default().WithoutInt8(DeviceCPU))
	if err != nil {
		t.Fatal(err)
	}
	e := rowsNMSE(got, want)
	t.Logf("a %dx%d grid's %d rows of a %d-row step, concatenated: NMSE %.3e against the oracle", Ho, Wo, Ho*Wo, step.Rows, e)
	if math.IsNaN(e) || !(e < 1e-10) {
		t.Fatalf("NMSE %.3e against the oracle", e)
	}
	for _, k := range []graph.OpKind{graph.OpConcat, graph.OpSlice, graph.OpReduce} {
		fired := 0
		for _, rows := range []int{step.Rows, Ho * Wo / 2} {
			bad, err := run(Misrowed(Default().WithoutInt8(DeviceCPU), k, rows))
			if err != nil {
				t.Logf("violation (%s at %d rows): refused to form: %v", k, rows, err)
				fired++
				continue
			}
			be := rowsNMSE(bad, want)
			t.Logf("violation (%s at %d rows in place of the grid's %d): NMSE %.3e", k, rows, Ho*Wo, be)
			if be > 1e-6 || math.IsNaN(be) {
				fired++
			}
		}
		if fired == 0 {
			t.Fatalf("VIOLATION: %s at rows not the grid's reads the same", k)
		}
	}
}
