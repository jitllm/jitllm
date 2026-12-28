package composer_test

import (
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ptx"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// statedV100 is a V100 as the engine states one, with groupShared bytes of
// workgroup memory a workgroup.
func statedV100(groupShared int) composer.Device {
	return composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, Regs: 32, ThreadRegs: 255,
		Shared: 96 << 10, GroupShared: groupShared, ExactDiv: true, Matrix: [3]int{16, 16, 16}, HalfPairs: true,
		BytePerm: true, VectorLoads: true, RangeRegs: 83, Launch: 1690000}
}

// TestGridTablesAreHeldInWorkgroupMemory forms decode's projection of 14336
// rows of 4096 on a stated V100 for each grid type and asks that its table
// was taken into workgroup memory (the tables pass, a shared load in its
// code), that a format with no code table is left alone, and that a
// workgroup whose memory cannot take the copy keeps its table in device
// memory. Whether the copy is read right is the row-tile gate's
// (TestComposedGPURowTiles, every grid type on a card).
func TestGridTablesAreHeldInWorkgroupMemory(t *testing.T) {
	form := func(typ jlm.Type, dev composer.Device) (taken bool, shared bool) {
		t.Helper()
		b := graph.New()
		b.Out(b.MatVec(b.In("x", 4096), jlm.RoleFFNUp, 14336))
		_, codes, err := composer.Default().Form(composer.Request{Graph: b.G,
			Formats: map[jlm.Role]jlm.Type{jlm.RoleFFNUp: typ},
			Step:    composer.Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
		if err != nil {
			t.Fatalf("%v: %v", typ, err)
		}
		ran := 0
		for _, c := range codes {
			if c.GPU == nil {
				continue
			}
			ran++
			src, err := ptx.Lower(c.GPU, "sm_70")
			if err != nil {
				t.Fatalf("%v %s: %v", typ, c.Name, err)
			}
			taken = taken || slices.Contains(c.Passes, "tables")
			shared = shared || strings.Contains(src, "ld.shared.u32")
		}
		if ran == 0 {
			t.Fatalf("%v formed no device code", typ)
		}
		return taken, shared
	}
	for _, typ := range []jlm.Type{jlm.TypeIQ2XXS, jlm.TypeIQ2XS, jlm.TypeIQ2S, jlm.TypeIQ3XXS, jlm.TypeIQ3S, jlm.TypeIQ1S, jlm.TypeIQ1M} {
		if taken, shared := form(typ, statedV100(96<<10)); !taken || !shared {
			t.Errorf("%v: the tables pass taken %v, a shared load %v: its grid stays in device memory", typ, taken, shared)
		}
		if taken, _ := form(typ, statedV100(1<<10)); taken {
			t.Errorf("%v: its table was copied into a workgroup of 1 KiB, smaller than the table", typ)
		}
	}
	if taken, _ := form(jlm.TypeQ2S, statedV100(96<<10)); taken {
		t.Errorf("Q2_K has no code table, and the tables pass was taken")
	}
}
