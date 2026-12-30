package composer_test

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestNoCodeReadsWhatItWritesThroughAnotherBinding forms a decode head on a
// V100's statement and on a card of a fifth its threads, at vocabularies a
// split cuts into planes and then cuts the planes' combine again. Each
// split's planes are a buffer of their own: planes named after the output
// alone made the second split's the planes it reads, a race forming refuses
// by the kernel's name (Code.inPlace), and the heads form.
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
					t.Errorf("%s: forming: %v", what, err)
					continue
				}
				if slices.ContainsFunc(codes, func(c composer.Code) bool { return strings.Contains(c.Name, "combine.part") }) {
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
