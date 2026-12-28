package composer_test

import (
	"github.com/jitllm/jitllm/internal/testdevices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUTrig runs sin, cos and atan2 on every device backend over
// composer.TrigCases, each element within composer.TrigOff's band of math's
// and no guard word written. The violation is each case held to the wrong
// function (composer.TrigViolation): none may pass.
func TestComposedGPUTrig(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate proved nothing")
	}
	cases := composer.TrigCases()
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			ran := 0
			for _, c := range cases {
				g := composer.TrigGraph(c)
				_, codes, err := composer.Default().Form(composer.Request{Graph: g, Formats: map[jlm.Role]jlm.Type{},
					Step: composer.Step{Rows: 1, Page: 64, Keys: 1}, Device: dev})
				if err != nil {
					t.Errorf("%v: %v", c, err)
					continue
				}
				got, err := runGPUGraph(d, codes, g, func(graph.ValueID) int { return 1 }, c.X, nil, nil)
				if err != nil {
					t.Errorf("%v: %v", c, err)
					continue
				}
				if n, first := composer.TrigOff(c.Fn, got, composer.TrigWant(c, c.Fn)); n > 0 {
					t.Errorf("%v: %d elements off the band, %s", c, n, first)
					continue
				}
				if n, _ := composer.TrigOff(c.Fn, got, composer.TrigViolation(c)); n == 0 && c.Width() > 2 {
					t.Errorf("%v: VIOLATION: the wrong function passes the band", c)
					continue
				}
				ran++
			}
			if ran != len(cases) {
				t.Fatalf("%d of %d cases held", ran, len(cases))
			}
			t.Logf("%d cases of sin, cos and atan2 within the band", ran)
		})
	}
}
