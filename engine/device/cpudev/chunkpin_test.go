package cpudev

import (
	"testing"

	"github.com/jitllm/jitllm/nn"
)

// TestAPinnedChunkIsTheWidthTheFormsAreComposedFor holds the two halves of
// a pinned prompt chunk to each other: the width the execution carries
// (ChunkRows) and the width a block's form of several rows is composed for
// (rowsOf). A pin reaches the device and nothing holds it to the default,
// above it or below.
//
// Both halves are needed and neither is enough. ChunkRows was
// min(pin, nn.MaxHostPrefillChunk), so a pin could only ever narrow and no
// width above 512 had been measured at all. Had only that clamp gone,
// Blocks.calls runs a step in calls of the form's rows, so a 1024-row chunk
// against a form composed for 512 is two 512-row calls and the pin buys
// nothing. Had only rowsOf followed the chunk, the clamp would hold every
// chunk at 512 and rowsOf would never see a wider one.
//
// The default is the floor of neither: a NARROWER pin holds less scratch
// only because its forms are composed narrower, and an attention's scores
// are rows by heads by the context's keys (ownOffHeap), so the width
// multiplies a buffer that already grows with the context.
func TestAPinnedChunkIsTheWidthTheFormsAreComposedFor(t *testing.T) {
	if BlockRows != nn.MaxHostPrefillChunk {
		t.Fatalf("the CPU device's default chunk is %d and nn.MaxHostPrefillChunk is %d: this gate "+
			"compares a pin against the default and would be comparing two defaults", BlockRows, nn.MaxHostPrefillChunk)
	}
	wide, narrow := 2*nn.MaxHostPrefillChunk, nn.MaxHostPrefillChunk/4
	for _, tc := range []struct {
		name string
		pin  int
		want int
	}{
		{"no pin takes the default", 0, BlockRows},
		{"a pin above the default is honoured", wide, wide},
		{"a pin below the default is honoured", narrow, narrow},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := NewExec(nil, nil)
			e.chunk = tc.pin
			if got := e.ChunkRows(); got != tc.want {
				t.Errorf("a chunk pinned at %d carries %d rows, not %d: a pin names the width the "+
					"execution carries and is not held to the default (%d)", tc.pin, got, tc.want, BlockRows)
			}
			if got := e.rowsOf(nn.BlockSpec{}); got != tc.want {
				t.Errorf("a chunk pinned at %d composes a block's form of several rows for %d rows, not %d: "+
					"a step of %d rows then runs in calls of %d and the pin buys nothing",
					tc.pin, got, tc.want, tc.want, got)
			}
		})
	}

	// A recurrent block attending both ways reads its neighbours across the
	// run's rows, so its rows run in one call however the chunk is pinned:
	// the run is a floor under the chunk, never a ceiling over it.
	t.Run("a centred recurrent run is a floor, not a ceiling", func(t *testing.T) {
		e := NewExec(nil, nil)
		e.chunk = narrow
		centred := nn.BlockSpec{Rec: true, Bidir: true, BidirRows: wide}
		if got := e.rowsOf(centred); got != wide {
			t.Errorf("a %d-row centred recurrent run under a chunk pinned at %d is composed for %d rows, "+
				"not the %d its run holds: a call of fewer rows than the run cuts its neighbours",
				wide, narrow, got, wide)
		}
		e.chunk = wide
		if got := e.rowsOf(nn.BlockSpec{Rec: true, Bidir: true, BidirRows: narrow}); got != wide {
			t.Errorf("a %d-row centred recurrent run under a chunk pinned at %d is composed for %d rows, "+
				"not the chunk's %d: the run floors the width and does not cap it", narrow, wide, got, wide)
		}
	})

	// The widest tile the GEMM forms offer is the only width a form requires
	// (RULE 11e), so the pins this gate takes are multiples of it and the
	// reason a pin is honoured is stated rather than assumed.
	t.Run("the pins are widths a form can take", func(t *testing.T) {
		for _, n := range []int{BlockRows, wide, narrow} {
			if n%32 != 0 {
				t.Errorf("this gate pins %d rows, which is not a multiple of 32: a form offers no such tile "+
					"and the pin would be refused for a reason this gate does not state", n)
			}
		}
	})
}
