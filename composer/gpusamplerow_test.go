package composer_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUSampleRow is TestComposedCPUSampleRow on every GPU device
// present: graph.SampleRow, its selection a bisection of the row's order,
// held to the host sampler's draw over random logits (ties among them on
// some, -inf on others), temperatures, repeat penalties and uniforms (0
// among them), every draw whose point clears each edge of the cumulative
// mass by a margin float32 cannot cross, guard words past every output.
func TestComposedGPUSampleRow(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const n, H = 300, 16
	g := (&graph.SampleRow{NVocab: n}).Build()
	in := map[string]graph.ValueID{}
	for _, v := range g.In {
		in[g.Values[v].Name] = v
	}
	ids := make([]uint32, n)
	for i := range ids {
		ids[i] = uint32(i)
	}
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			_, codes, err := composer.Default().Form(composer.Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: composer.Step{Rows: 1, Page: 64, Keys: 1}, Device: gpuDevice(d)})
			if err != nil {
				t.Fatal(err)
			}
			op, err := compileLone(d, codes)
			if err != nil {
				t.Fatal(err)
			}
			defer op.close()
			rng := rand.New(rand.NewSource(31))
			decisive, cases := 0, 0
			for c := range 200 {
				l := make([]float32, n)
				for i := range l {
					l[i] = float32(rng.NormFloat64() * 3)
				}
				if c%4 == 0 {
					for i := 0; i < n; i += 3 {
						l[i] = l[(i*7)%n]
					}
				}
				masked := c%5 == 1
				if masked {
					for i := range l {
						if rng.Intn(20) == 0 {
							l[i] = float32(math.Inf(-1))
						}
					}
				}
				var hist []int
				pen := float32(1)
				if c%2 == 0 {
					pen = 1.1 + 0.5*rng.Float32()
					for range rng.Intn(H + 1) {
						hist = append(hist, rng.Intn(n/10))
					}
				}
				invT := float32(1 / (0.4 + 1.4*rng.Float64()))
				u := float64(float32(rng.Float64()))
				if c%50 == 0 {
					u = 0
				}
				lw := make([]uint32, n)
				for i, v := range l {
					lw[i] = math.Float32bits(v)
				}
				vals := map[graph.ValueID][]uint32{
					in["logits"]: lw, in["sample.window"]: composer.WindowWords(hist, n), in["sample.penalty"]: {math.Float32bits(pen), 0, 0},
					in["sample.ids"]: append([]uint32(nil), ids...), in["sample.row"]: {math.Float32bits(invT), math.Float32bits(float32(u))},
				}
				if err := runGraphValues(d, codes, op.kerns, g, vals); err != nil {
					t.Fatal(err)
				}
				got := vals[g.Out[0]][0]
				want, margin := oracle.SampleRow(l, hist, pen, invT, u)
				if got >= n {
					t.Fatalf("case %d: drew %d, past the row", c, got)
				}
				if masked && math.IsInf(float64(l[got]), -1) {
					t.Fatalf("case %d: drew token %d, whose logit is -inf", c, got)
				}
				cases++
				if margin < 1e-4 && c%50 != 0 {
					continue
				}
				decisive++
				if got != want {
					t.Fatalf("case %d (history %v at %.3f, 1/T %.3f, u %.6f): drew %d, want %d (margin %.3g)", c, hist, pen, invT, u, got, want, margin)
				}
			}
			if decisive < cases*9/10 {
				t.Fatalf("%d of %d draws decisive: the comparison sees too little", decisive, cases)
			}
			t.Logf("%d of %d row draws decisive and right", decisive, cases)
		})
	}
}
