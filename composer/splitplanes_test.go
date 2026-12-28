package composer_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestNoCodeReadsWhatItWritesThroughAnotherBinding forms a decode head on a
// V100's statement and on a card of a fifth its threads, at vocabularies a
// split cuts into planes and then cuts the planes' combine again: each
// split's planes are a buffer of their own. A tier lays one operand on one
// buffer, so a kernel binding one operand as an input and as an output reads
// what its other workgroups are writing -- the race ir.Validate refuses
// within a buffer, out of its sight across two.
func TestNoCodeReadsWhatItWritesThroughAnotherBinding(t *testing.T) {
	v100 := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32, Shared: 96 << 10, GroupShared: 96 << 10}
	small := v100
	small.Slots, small.Units = 20*1536, 20
	combines := 0
	for _, d := range []composer.Device{v100, small} {
		for _, sh := range []struct{ k, v int }{{768, 50280}, {768, 32000}, {2048, 151936}, {512, 1000}} {
			for _, ty := range []jlm.Type{jlm.TypeQ8, jlm.TypeF32} {
				what := fmt.Sprintf("%d slots/%d embd/%d vocab/type %d", d.Slots, sh.k, sh.v, ty)
				h := graph.Head{NEmbd: sh.k, NVocab: sh.v, Eps: 1e-5, Output: jlm.RoleOutput, Hidden: true}
				_, codes, err := composer.Default().Form(composer.Request{Graph: h.Build(),
					Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: ty},
					Step:    composer.Step{Rows: 1, Page: 64, Keys: 1}, Device: d})
				if err != nil {
					t.Fatalf("%s: forming: %v", what, err)
				}
				again := false
				for _, c := range codes {
					if c.GPU != nil && strings.Contains(c.GPU.Name, "combine_part") {
						again = true
					}
					if err := readsItsOwnWrites(c); err != nil {
						t.Errorf("%s: %v", what, err)
					}
				}
				if again {
					combines++
				}
			}
		}
	}
	if combines == 0 {
		t.Fatal("no head formed a combine cut again: the gate reads no split of a split")
	}
	t.Logf("%d heads cut a combine again", combines)
}

// readsItsOwnWrites says where code c binds one operand twice, written
// through one binding and read through another.
func readsItsOwnWrites(c composer.Code) error {
	if c.GPU != nil && c.GPU.GridSync() {
		return nil
	}
	for i, a := range c.Binds {
		for j, b := range c.Binds {
			if i != j && a.Operand == b.Operand && a.Writes && b.Read {
				return fmt.Errorf("kernel %s writes %s through binding %d and reads it through binding %d", c.GPU.Name, a.Operand.Name, i, j)
			}
		}
	}
	return nil
}
