package composer

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/composer/x86"
)

// TestCPUStackSlotsDoNotOverlap holds the x86 lowering's places below the
// stack pointer apart: the spill slots, the vector shift's count, the words
// RAX and RDX are kept in across a division, the byte dots' ones, the
// halves' shuffle, the byte table and the lanes a division writes out. Two
// that overlap are two values in one place: with the division's words
// inside the ones, a division in a kernel of byte dots wrote its upper
// lanes.
func TestCPUStackSlotsDoNotOverlap(t *testing.T) {
	type slot struct {
		name  string
		m     x86.Mem
		bytes int32
	}
	var slots []slot
	for s := 1; s <= spillSlots; s++ {
		slots = append(slots, slot{fmt.Sprintf("spill slot %d", s), spillSlot(s), 8})
	}
	slots = append(slots,
		slot{"the shift count", shiftCount(), 8},
		slot{"the division's RAX", divSave(0), 8},
		slot{"the division's RDX", divSave(1), 8},
		slot{"the ones", onesSlot(), 32},
		slot{"the halves' shuffle", halvesSlot(0), 32},
		slot{"the byte table", tableSlot(0), 32},
		slot{"a division's dividends", divLanesSlot(0), 32},
		slot{"a division's divisors", divLanesSlot(1), 32},
	)
	for i, a := range slots {
		if a.m.Base != x86.RSP || a.m.Disp >= 0 {
			t.Errorf("%s is not below the stack pointer: %+v", a.name, a.m)
		}
		for _, b := range slots[i+1:] {
			if a.m.Disp < b.m.Disp+b.bytes && b.m.Disp < a.m.Disp+a.bytes {
				t.Errorf("%s (%d, %d bytes) overlaps %s (%d, %d bytes)", a.name, a.m.Disp, a.bytes, b.name, b.m.Disp, b.bytes)
			}
		}
	}
	t.Logf("%d places apart", len(slots))
}
