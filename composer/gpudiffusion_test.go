package composer_test

import (
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUDiffusion runs composer.DiffusionCases' pieces on every
// device backend, each against the publisher's arithmetic within 1e-10
// NMSE with no guard word written, and each held to its violation, which
// must fail.
func TestComposedGPUDiffusion(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate proved nothing")
	}
	cases := composer.DiffusionCases()
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			ran := 0
			for _, c := range cases {
				g := composer.DiffusionGraph(c)
				_, codes, err := composer.Default().Form(composer.Request{Graph: g, Formats: map[jlm.Role]jlm.Type{},
					Step: composer.Step{Rows: c.Frames, Page: 64, Keys: 1}, Device: dev})
				if err != nil {
					t.Errorf("%v: %v", c, err)
					continue
				}
				got, err := runGPUGraph(d, codes, g, func(graph.ValueID) int { return c.Frames }, c.X, nil, c.Tables())
				if err != nil {
					t.Errorf("%v: %v", c, err)
					continue
				}
				got = got[:c.Frames*c.Width()]
				if e := gpuNMSE(got, composer.DiffusionWant(c, false)); math.IsNaN(e) || !(e < 1e-10) {
					t.Errorf("%v: NMSE %.3e against the publisher's arithmetic", c, e)
					continue
				}
				if e := gpuNMSE(got, composer.DiffusionWant(c, true)); !(e > 1e-6) {
					t.Errorf("%v: VIOLATION: the wrong piece is within %.3e", c, e)
					continue
				}
				ran++
			}
			if ran != len(cases) {
				t.Fatalf("%d of %d cases held", ran, len(cases))
			}
			t.Logf("%d pieces of a diffusion step and its motion composed", ran)
		})
	}
}
