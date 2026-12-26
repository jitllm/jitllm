package composer

import (
	"fmt"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestASplitCombineSplitsIntoPlanesOfItsOwn forms a vocabulary's projection
// on a card of 80 units, the sum a split cuts into planes and a later split
// cuts the planes' combine again. No code binds one operand to two of its
// parameters where a phase writes one and reads or writes the other
// (ir.Kernel.ValidateBinding): the combine's own split writes planes of its
// own, not the ones it reads.
//
// VIOLATION SIGNATURE. Name Split's planes for the output alone: the
// combine's split reads and writes out.planes through two parameters, its
// workgroups race, and a V100's prompt over mamba-130m's head read 5e-3 to
// 2.7e-2 from its forward in about one run in five.
func TestASplitCombineSplitsIntoPlanesOfItsOwn(t *testing.T) {
	resplit := 0
	for _, dev := range []Device{{Kind: DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80}, {Kind: DeviceGPU, Slots: 80 * 2048, Lanes: 1, Units: 80}} {
		for _, ty := range []jlm.Type{jlm.TypeF32, jlm.TypeQ8} {
			for _, rows := range []int{1, 4} {
				name := fmt.Sprintf("lanes %d %v rows %d", dev.Lanes, ty, rows)
				b := graph.New()
				b.Out(b.MatVec(b.In("x", 768), jlm.RoleOutput, 50280))
				_, codes, err := Default().Form(Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: ty},
					Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				for _, c := range codes {
					if strings.HasSuffix(c.Name, ".combine.part") {
						resplit++
					}
					if c.GPU == nil {
						t.Fatalf("%s: %s has no GPU kernel", name, c.Name)
					}
					same := func(a, b int) bool { return c.Binds[a].Operand == c.Binds[b].Operand }
					if err := c.GPU.ValidateBinding(same, c.Groups == 1 && len(c.Parts.Count) == 0); err != nil {
						t.Errorf("%s: %s: %v", name, c.Name, err)
					}
				}
			}
		}
	}
	if resplit == 0 {
		t.Fatal("no form split a combine again: the gate never reaches the planes it holds")
	}
	t.Logf("%d combines split again", resplit)
}
