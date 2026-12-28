package composer

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/composer/x86"
)

// stackPlace is one of the x86 lowering's places below the stack pointer.
type stackPlace struct {
	name  string
	m     x86.Mem
	bytes int32
}

// stackPlaces is the places the lowering uses on the AVX2 tier or, with sse,
// on the SSE tier: the spill slots, the vector shift's count, the words RAX
// and RDX are kept in across a division, the byte table and the lanes a
// division writes out; on AVX2 the byte dots' ones and the halves' shuffle
// too, and on SSE the operand a two-operand result is made over and the
// borrowed registers. The SSE tier's vectors are 16 bytes, and it keeps no
// ones and no shuffle: a byte dot makes its ones in a scratch register, and
// halves widen by shifts.
func stackPlaces(sse bool) []stackPlace {
	vec := int32(32)
	if sse {
		vec = 16
	}
	var places []stackPlace
	for s := 1; s <= spillSlots; s++ {
		places = append(places, stackPlace{fmt.Sprintf("spill slot %d", s), spillSlot(s), 8})
	}
	places = append(places,
		stackPlace{"the shift count", shiftCount(), 8},
		stackPlace{"the division's RAX", divSave(0), 8},
		stackPlace{"the division's RDX", divSave(1), 8},
		stackPlace{"the byte table", tableSlot(0), vec},
		stackPlace{"a division's dividends", divLanesSlot(0), vec},
		stackPlace{"a division's divisors", divLanesSlot(1), vec},
	)
	if !sse {
		return append(places,
			stackPlace{"the ones", onesSlot(), 32},
			stackPlace{"the halves' shuffle", halvesSlot(0), 32},
		)
	}
	places = append(places, stackPlace{"the operand kept over a result", sseSave(), 16})
	for j := range sseSlots {
		places = append(places, stackPlace{fmt.Sprintf("borrowed register %d", j), sseSlot(j), 16})
	}
	return places
}

// requireStackPlacesApart fails on a place not below the stack pointer and
// on two places that overlap: two values in one place. With the division's
// words inside the ones, a division in a kernel of byte dots wrote its upper
// lanes.
func requireStackPlacesApart(t *testing.T, places []stackPlace) {
	t.Helper()
	for i, a := range places {
		if a.m.Base != x86.RSP || a.m.Disp >= 0 {
			t.Errorf("%s is not below the stack pointer: %+v", a.name, a.m)
		}
		for _, b := range places[i+1:] {
			if a.m.Disp < b.m.Disp+b.bytes && b.m.Disp < a.m.Disp+a.bytes {
				t.Errorf("%s (%d, %d bytes) overlaps %s (%d, %d bytes)", a.name, a.m.Disp, a.bytes, b.name, b.m.Disp, b.bytes)
			}
		}
	}
	t.Logf("%d places apart", len(places))
}

// stackTier is an x86 tier by the ISA a device states.
type stackTier struct {
	name string
	isa  x86.ISA
}

// TestCPUStackSlotsDoNotOverlap holds the lowering's places below the stack
// pointer apart on each x86 tier, the tier chosen as the lowering chooses it
// (the SSE tier's device is TestComposedCPUGatesOnSSE's StackSlots).
func TestCPUStackSlotsDoNotOverlap(t *testing.T) {
	for _, tier := range []stackTier{{"avx2", x86.ISATierSSE | x86.ISATierAVX2}, {"sse", x86.ISATierSSE}} {
		t.Run(tier.name, func(t *testing.T) {
			requireStackPlacesApart(t, stackPlaces(sseNarrow(tier.isa)))
		})
	}
}
