package composer

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// gridProjGraph is a projection over a fold's grid of rows, as a picture's
// merger runs one: R rows of c folded four to a row, then a matrix product
// of e outputs, with a bias where biased.
func gridProjGraph(R, c, e int, biased bool) *graph.Graph {
	const k = 4
	b := graph.New()
	x := b.In("x", c)
	f := b.Emit(graph.OpFold, []graph.ValueID{x}, []graph.Result{{Name: "folded", Width: k * c, Rows: R / k}},
		nil, graph.Attrs{Span: k}, nil, nil)[0]
	var y graph.ValueID
	if biased {
		y = b.MatVec(f, jlm.RoleVProj, e, jlm.RoleVProjBias)
	} else {
		y = b.MatVec(f, jlm.RoleVProj, e)
	}
	b.Out(y)
	return b.G
}

// unheldProjection is why a code of a form over R rows that reads the
// projection's weight runs past a call's rows: not held to them, or (on
// the CPU) held by an axis its calls are not, or reaching as many units at
// a call of a fold's one row as at the whole form's; "" where every such
// code is held. It counts the codes reading the weight in n.
func unheldProjection(codes []Code, R int, cpu bool, n *int) string {
	for _, c := range codes {
		reads := false
		for _, b := range c.Binds {
			if b.Operand.Kind == OperandWeight && b.Operand.Role == jlm.RoleVProj {
				reads = true
			}
		}
		if !reads {
			continue
		}
		*n++
		switch {
		case c.Live == 0:
			return fmt.Sprintf("%s %v is not held to the call's rows", c.Name, c.Passes)
		case cpu && (len(c.Calls) == 0 || c.Calls[0] != c.LiveUnits):
			return fmt.Sprintf("%s %v: its calls %v hold no rows of a call (%d units)", c.Name, c.Passes, c.Calls, c.LiveUnits)
		case c.LiveUnitsOf(4) >= c.LiveUnitsOf(R):
			return fmt.Sprintf("%s %v reaches %d units at a call of 4 rows and %d at %d", c.Name, c.Passes, c.LiveUnitsOf(4), c.LiveUnitsOf(R), R)
		}
	}
	return ""
}

// TestComposedCPUProjectionOverAGridFollowsTheCall forms a projection over a
// fold's rows (gridProjGraph) at a picture class's capacity and calls it for
// fewer rows, as a picture of its own size runs its class's form: Q8_0 and
// Q4_K weights, with and without a bias, int8 and float activations, on the
// CPU device and on a CUDA-like and a Vulkan-like card's statement. Every
// code reading the weight is held to the call's rows -- a biased product
// over int8 rows was not, its sums written to scratch where its output stood,
// and ran the class's every row: 16384 of a 640x480 picture's 300 in
// Qwen3-VL's merger -- and on the CPU the live rows' outputs are the
// oracle's and none past them is written.
func TestComposedCPUProjectionOverAGridFollowsTheCall(t *testing.T) {
	rng := rand.New(rand.NewSource(47))
	const R, c, e = 256, 64, 96
	K := 4 * c
	cuda := Device{Kind: DeviceGPU, GroupShared: 48 << 10, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32}
	vulkan := Device{Kind: DeviceGPU, GroupShared: 48 << 10, Lanes: 32}
	cpuDev := cpuDevice(hostArm())
	checked, ran := 0, 0
	for _, typ := range []quant.Type{quant.Q8_0, quant.Q4_K} {
		q, _ := layout.QuantOf(typ)
		jt, _ := jlm.TypeOf(typ)
		wb := cpuTestWeights(typ, q, e, K, rng)
		qs, d, sc, err := layout.PackWeights(q, wb, e, K)
		if err != nil {
			t.Fatalf("%v: %v", typ, err)
		}
		planes := [3][]uint32{qs, d, sc}
		bias := RandRow(rng, e, 0.5)
		for _, biased := range []bool{false, true} {
			g := gridProjGraph(R, c, e, biased)
			formats := map[jlm.Role]jlm.Type{jlm.RoleVProj: jt, jlm.RoleVProjBias: jlm.TypeF32}
			step := Step{Rows: R, Page: 1, Keys: 1, ActWindow: 32}
			for _, arm := range []struct {
				name string
				r    *Registry
				int8 bool
			}{{"float", Default().WithoutInt8(DeviceCPU).WithoutInt8(DeviceGPU), false}, {"int8", withCPUInt8(), true}, {"default", Default(), false}} {
				name := fmt.Sprintf("%v/bias %v/%s", typ, biased, arm.name)
				for _, dev := range []struct {
					name string
					d    Device
				}{{"cpu", cpuDev}, {"cuda", cuda}, {"vulkan", vulkan}} {
					_, codes, err := arm.r.Form(Request{Graph: g, Formats: formats, Step: step, Device: dev.d, Apart: true})
					if err != nil {
						t.Fatalf("%s on %s: %v", name, dev.name, err)
					}
					n := 0
					if why := unheldProjection(codes, R, dev.d.Kind == DeviceCPU, &n); why != "" {
						t.Fatalf("%s on %s: %s", name, dev.name, why)
					}
					if n == 0 {
						t.Fatalf("%s on %s: no code reads the projection's weight: the gate selected nothing", name, dev.name)
					}
					checked++
				}
				if arm.name == "default" {
					continue
				}
				_, codes, err := arm.r.Form(Request{Graph: g, Formats: formats, Step: step, Device: cpuDev, Apart: true})
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				x := RandRow(rng, R*c, 1)
				for _, live := range []int{R, 36, 8} {
					got, err := gridProjRun(codes, g, R, live, x, bias, planes, biased)
					if err != nil {
						t.Fatalf("%s at %d live rows: %v", name, live, err)
					}
					want := make([]float32, live/4*e)
					for r := range live / 4 {
						row := x[r*K : (r+1)*K]
						if arm.int8 {
							row = int8Row(row, 32)
						}
						if err := oracle.MatVec(want[r*e:(r+1)*e], typ, wb, row, e, K); err != nil {
							t.Fatal(err)
						}
						if biased {
							for i := range e {
								want[r*e+i] += bias[i]
							}
						}
					}
					if nm := rowsNMSE(got[:len(want)], want); math.IsNaN(nm) || !(nm < 1e-9) {
						t.Fatalf("%s at %d live rows: NMSE %.3e against the oracle", name, live, nm)
					}
					for i, v := range got[len(want):] {
						if !math.IsNaN(float64(v)) {
							t.Fatalf("%s at %d live rows: output %d past the call's %d folded rows written (%v)", name, live, len(want)+i, live/4, v)
						}
					}
					ran++
				}
			}
		}
	}
	t.Logf("%d forms held to the call's rows, %d calls held to the oracle", checked, ran)
}

// gridProjRun runs codes formed from gridProjGraph at R rows for a call of
// live rows: each held code's calls those the live rows reach, the input
// x, the bias, the weight's planes; the output's every row, poisoned where
// nothing wrote it.
func gridProjRun(codes []Code, g *graph.Graph, R, live int, x, bias []float32, planes [3][]uint32, biased bool) ([]float32, error) {
	cut := make([]Code, len(codes))
	for i, c := range codes {
		cut[i] = c
		if c.Live > 0 && len(c.Calls) > 0 {
			cut[i].Calls = append([]int{c.LiveUnitsOf(live)}, c.Calls[1:]...)
		}
	}
	vals := map[graph.ValueID][]uint32{g.In[0]: f32Words(x)}
	byRole := map[jlm.Role][]uint32{}
	if biased {
		byRole[jlm.RoleVProjBias] = f32Words(bias)
	}
	rows := func(v graph.ValueID) int {
		if r := g.Values[v].Rows; r > 0 {
			return r
		}
		return R
	}
	if err := runCPUGridValues(hostArm(), cut, g, vals, planes, map[string][]uint32{"rows.n": {uint32(live)}}, rows, byRole); err != nil {
		return nil, err
	}
	return wordsF32(vals[g.Out[0]]), nil
}
