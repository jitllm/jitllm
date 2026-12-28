package composer_test

import (
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
)

// TestByteTableFollowsTheDevice forms an IQ4_XS MLP, its codes read
// through IQ4_NL's table, at a decoded token and a call of 16 rows, on a
// V100's statement with and without a byte selection (Device.BytePerm):
// with it, the kernels dotting the weight's codes a word at a time look
// them up by two byte selections (ir.OpPerm) and none of them reads the
// table; without it, none selects. A matrix unit's tile decodes a code at
// a time and reads the table either way.
func TestByteTableFollowsTheDevice(t *testing.T) {
	formats := map[jlm.Role]jlm.Type{jlm.RoleFFNGate: jlm.TypeIQ4S, jlm.RoleFFNUp: jlm.TypeIQ4S, jlm.RoleFFNDown: jlm.TypeIQ4S, jlm.RoleFFNNorm: jlm.TypeF32}
	for _, perm := range []bool{true, false} {
		for _, R := range []int{1, 16} {
			d := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, Regs: 32, Shared: 96 << 10, GroupShared: 96 << 10,
				ExactDiv: true, Matrix: [3]int{16, 16, 16}, HalfPairs: true, VectorLoads: true, BytePerm: perm}
			_, codes, err := composer.Default().Form(composer.Request{Graph: ffnBlock(1024, 3072), Formats: formats,
				Step: composer.Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: d})
			if err != nil {
				t.Fatalf("%d rows: %v", R, err)
			}
			selecting, tables := 0, 0
			for _, c := range codes {
				if c.GPU == nil {
					continue
				}
				perms := 0
				for _, op := range c.GPU.Ops {
					if op.Kind == ir.OpPerm {
						perms++
					}
				}
				read := false
				for _, b := range c.Binds {
					read = read || b.Operand.Kind == composer.OperandTable && b.Operand.Table == composer.TableCodes && b.Read
				}
				switch {
				case perms > 0 && read:
					t.Errorf("%d rows: %s selects bytes and reads the table", R, c.Name)
				case perms > 0:
					selecting++
				case read:
					tables++
				}
			}
			switch {
			case perm && selecting == 0:
				t.Errorf("%d rows, byte selection: %d kernels select bytes and %d read the table", R, selecting, tables)
			case !perm && (selecting > 0 || tables == 0):
				t.Errorf("%d rows, no byte selection: %d kernels select bytes and %d read the table", R, selecting, tables)
			}
			t.Logf("%d rows, byte selection %v: %d kernels select bytes, %d read the table", R, perm, selecting, tables)
		}
	}
}
