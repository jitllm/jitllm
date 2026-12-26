package jlm

import (
	"github.com/jitllm/jitllm/format/quant"
)

// Weight is one matvec's operand: the raw GGUF bytes plus the shape that reads
// them. A device keys a block's on its block and slot, one held at no block's
// slot on its Entry.
type Weight struct {
	T    quant.Type
	Data []byte
	Rows int // output features
	K    int // input features

	// Entry is the container entry the weight is, when it is one: the
	// tensor whichever device's memory its bytes were handed in, which a
	// device keys a copy held at no block's slot on.
	Entry *Entry

	// Packed is this weight already in the device layout, or nil. When set the
	// device writes the spans straight to a buffer and skips the repack, which
	// dominates upload cost on a model that streams blocks every token. The
	// spans are read-only and not owned here.
	Packed *PackedSpans
}

// Packed is a weight already in the device layout: three spans of a jlm
// container, read by every tier. SC is empty for formats with no per-sub-block
// scale table (Q4_0, Q8_0).
//
// The layout is [sub-block][word][row], so rows are interleaved and a row range
// is not a byte range: slicing a packed bank by rows hands the kernel another
// expert's weights. Stride is the row count of the whole buffer and Row is
// where this weight starts in it; both zero means the whole buffer.
type PackedSpans struct {
	QS, D, SC []byte
	// Sheet, when set, stands in for QS/D/SC: the weight is a mixture's bank
	// whose Sheets experts live in separate container pages, so there is no
	// one span of it anywhere. Sheet(x) is expert x's three planes, readable
	// until the returned release is called; a device assembles the bank from
	// them at x times one sheet's bytes, which is the layout its kernels index.
	Sheet  func(x int) (PackedSpans, func(), error)
	Sheets int
}

// RoleVector is one of a block's vectors and the role the file stores it
// under.
type RoleVector struct {
	Role Role
	V    []float32
}

// VectorOf is the vector vs holds under r, nil for none.
func VectorOf(vs []RoleVector, r Role) []float32 {
	for _, v := range vs {
		if v.Role == r {
			return v.V
		}
	}
	return nil
}

// RoleWeight is a matrix the file stores for a block, and its role.
type RoleWeight struct {
	Role Role
	W    Weight
}
