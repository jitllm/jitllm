package composer_test

import (
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUNormsConcatMatVec forms two rows normed apart, side by
// side through a projection -- a prediction block's entry -- on every card
// at few rows, and holds the form to the one formed without the coarsen
// pass, run on the same card. The second norm stores its half of the
// concatenation at an offset: the violation is a chain joined to it as its
// host, which reads every column of the row from the host's value, the
// first norm's half among them, and leaves that norm's kernel no reader.
func TestComposedGPUNormsConcatMatVec(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			rng := rand.New(rand.NewSource(9))
			for _, D := range []int{256, 1024} {
				N := 96
				weights := map[jlm.Role][3][]uint32{jlm.RolePredictProj: packed(t, quant.Q8_0, layout.Q8_0, N, 2*D, rng)}
				vecs := map[jlm.Role][]float32{}
				for _, r := range []jlm.Role{jlm.RolePredictTokenNorm, jlm.RolePredictHiddenNorm} {
					w := make([]float32, D)
					for i := range w {
						w[i] = float32(1 + 0.3*rng.NormFloat64())
					}
					vecs[r] = w
				}
				formats := map[jlm.Role]jlm.Type{jlm.RolePredictProj: jlm.TypeQ8, jlm.RolePredictTokenNorm: jlm.TypeF32,
					jlm.RolePredictHiddenNorm: jlm.TypeF32}
				for _, rows := range []int{1, 3, 8, 64} {
					name := fmt.Sprintf("%d wide/%d rows", D, rows)
					b := graph.New()
					e, x := b.In("e", D), b.In("x", D)
					ne, nx := b.Norm(e, jlm.RolePredictTokenNorm, 1e-6), b.Norm(x, jlm.RolePredictHiddenNorm, 1e-6)
					eh := b.Emit(graph.OpConcat, []graph.ValueID{ne, nx}, []graph.Result{{Name: "eh", Width: 2 * D}}, nil, graph.Attrs{}, nil, nil)[0]
					o := b.MatVec(eh, jlm.RolePredictProj, N)
					b.Out(o)
					dev := gpuDevice(d)
					form := func(r *composer.Registry) []composer.Code {
						_, codes, err := r.Form(composer.Request{Graph: b.G, Formats: formats,
							Step: composer.Step{Rows: rows, Page: 64, Keys: 1}, Device: dev, Apart: true})
						if err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						return codes
					}
					ins := map[graph.ValueID][]float32{}
					for _, v := range []graph.ValueID{e, x} {
						in := make([]float32, rows*D)
						for i := range in {
							in[i] = float32(rng.NormFloat64())
						}
						ins[v] = in
					}
					run := func(codes []composer.Code) []float64 {
						res, err := runRoles(d, codes, ins, weights, vecs, o, rows*N)
						if err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						return res
					}
					chained, apart := form(composer.Default()), form(without("coarsen"))
					got, want := run(chained), run(apart)
					diff := nmseOf(got, want)
					t.Logf("%s: %d launches against %d apart, NMSE %.3e", name, len(chained), len(apart), diff)
					if !(diff < 1e-6) {
						t.Errorf("%s: the coarsened form parts from its members run apart: NMSE %.3e", name, diff)
					}
				}
			}
		})
	}
}
