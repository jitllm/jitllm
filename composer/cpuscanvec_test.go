package composer

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestComposedCPUScanVectorizes forms the delta rule's prompt scan at a
// width a model runs and holds its component loops vectorized: the state's
// reads take consecutive components whichever slot a row reads.
func TestComposedCPUScanVectorizes(t *testing.T) {
	for _, s := range []deltaShape{{h: 32, kh: 16, dk: 128, dv: 128}, {h: 4, kh: 2, dk: 64, dv: 8, chans: true}} {
		_, codes, err := Default().Form(Request{Graph: deltaGraph(s), Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: 64, Page: 64, Keys: 1}, Device: cpuDevice(hostArm())})
		if err != nil {
			t.Fatalf("%+v: %v", s, err)
		}
		scans := 0
		for _, c := range codes {
			if c.Name != "scan" {
				continue
			}
			scans++
			if !slices.Contains(c.Passes, "vectorize") {
				t.Errorf("%+v: the scan took %v, no vectorize", s, c.Passes)
			}
		}
		if scans == 0 {
			t.Fatalf("%+v: no scan formed", s)
		}
	}
}

// TestComposedCPUStateStepVectorizes forms the delta rule's one-row step,
// its state read and written at a row's base plus a head's and a
// component's offsets, and holds every kernel of it but its sums
// vectorized: a float sum keeps the order a step of several rows sums in
// (TestSchedulerMixesPromptsIntoDecodeSteps holds a row's values whatever
// step it ran in).
func TestComposedCPUStateStepVectorizes(t *testing.T) {
	_, codes, err := Default().Form(Request{Graph: deltaGraph(deltaShape{h: 32, kh: 16, dk: 128, dv: 128}), Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: 1, Page: 64, Keys: 1}, Device: cpuDevice(hostArm())})
	if err != nil {
		t.Fatal(err)
	}
	if len(codes) == 0 {
		t.Fatal("no kernel formed")
	}
	vec := 0
	for _, c := range codes {
		switch v := slices.Contains(c.Passes, "vectorize"); {
		case c.Name != "reduce" && !v:
			t.Errorf("%s took %v, no vectorize", c.Name, c.Passes)
		case v:
			vec++
		}
	}
	if vec == 0 {
		t.Fatalf("%d kernels, none vectorized", len(codes))
	}
}
