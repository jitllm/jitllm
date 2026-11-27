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
