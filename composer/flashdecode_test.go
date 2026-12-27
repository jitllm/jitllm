package composer_test

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// TestFlashFormsNoDecodeStep holds the flash form off a decode step on a
// V100-like device: a one-row step of one sequence (the card's PartBlock)
// and a step whose rows are each their own sequence (a batch of decoding
// sessions) form none, where a prompt chunk of 512 rows of one sequence
// forms it, at 64-, 128- and 256-wide heads.
func TestFlashFormsNoDecodeStep(t *testing.T) {
	const page, keys = 64, 4096
	dev := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: ir.SubgroupLanes, Units: 80, Regs: 32, ThreadRegs: 255,
		Shared: 96 << 10, GroupShared: 96 << 10, Matrix: [3]int{16, 16, 16}, ScaleAdd: true}
	hist := composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}}
	for _, c := range []struct{ heads, kvh, dim int }{{32, 8, 64}, {32, 8, 128}, {16, 8, 256}} {
		b := graph.New()
		n := b.KVAppend(b.In("k", c.kvh*c.dim), b.In("v", c.kvh*c.dim), 0)
		b.Out(b.Attend(b.In("q", c.heads*c.dim), n, graph.Attrs{NHead: c.heads, NKVHead: c.kvh, HeadDim: c.dim, Scale: 0.125}))
		for _, s := range []struct {
			rows, seqs int
			flash      bool
		}{{512, 1, true}, {1, 1, false}, {64, 0, false}} {
			_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Step: composer.Step{Rows: s.rows, Page: page, Keys: keys, Seqs: s.seqs},
				Device: dev, History: hist})
			if err != nil {
				t.Fatalf("%d-wide at %d rows of %d sequences: %v", c.dim, s.rows, s.seqs, err)
			}
			got := slices.ContainsFunc(codes, func(cd composer.Code) bool { return slices.Contains(cd.Passes, "flash") })
			if got != s.flash {
				t.Errorf("%d-wide at %d rows of %d sequences: flash formed %v, want %v", c.dim, s.rows, s.seqs, got, s.flash)
			}
		}
	}
}
