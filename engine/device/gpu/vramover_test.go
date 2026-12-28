package gpu

import (
	"strings"
	"testing"
)

// TestOverNamesACardPastItsHeadroom holds VRAM.Over to the comparison it
// makes: a card that has taken more beyond the tier's ledger than its budget
// left the driver is named, and one inside its headroom is not.
//
// It exists because the end-to-end arm cannot carry this check on every box.
// TestHeadroomCoversTheCardsGrowth runs a model at a one-byte headroom as its
// violation, which only fires on a card that grows beyond the ledger at all --
// and a Vulkan card grows a few MiB or nothing, while CUDA on an RTX 4070 grew
// nothing under a dense 3B. There the violation passes whatever Over does, so
// the arithmetic is held here, where a growth and a headroom are stated and
// the arm always can fail.
func TestOverNamesACardPastItsHeadroom(t *testing.T) {
	for _, c := range []struct {
		name            string
		grown, headroom uint64
		over            bool
	}{
		{"grown past the headroom", 300 << 20, 256 << 20, true},
		{"grown by one byte past it", 256<<20 + 1, 256 << 20, true},
		{"grown to exactly the headroom", 256 << 20, 256 << 20, false},
		{"grown inside it", 34 << 20, 256 << 20, false},
		{"grown nothing", 0, 256 << 20, false},
		// A one-byte headroom is the end-to-end gate's violation: it must
		// refuse any growth at all, and refuse nothing when there was none.
		{"a one-byte headroom and a growth", 1 << 20, 1, true},
		{"a one-byte headroom and no growth", 0, 1, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			v := VRAM{Device: "cuda:0", Grown: c.grown, Headroom: c.headroom}
			err := v.Over()
			if (err != nil) != c.over {
				t.Fatalf("grown %d, headroom %d: Over returned %v, want an error: %v",
					c.grown, c.headroom, err, c.over)
			}
			if err == nil {
				return
			}
			// The message carries the two figures a reader needs to act, and
			// the device, so a card named in a multi-card run is the right one.
			for _, want := range []string{"cuda:0", "beyond what the tier charged", "headroom"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("Over said %q, want it to name %q", err, want)
				}
			}
		})
	}
}
