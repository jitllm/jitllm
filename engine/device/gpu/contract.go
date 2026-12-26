package gpu

import (
	"strings"
)

// Homer takes what a device gives up of the prefix cache, read back as it
// frees it: HomeKV block li's page by its key, keys and values [P][kvDim]
// floats each; HomeRec linear block li's restore point by its key and the
// store index SnapRec named it with, its convolution rows and its summary.
type Homer interface {
	HomeKV(li, page int, key string, k, v []float32)
	HomeRec(li, n int, key string, conv, state []float32)
}

// ErrNotDirect is a BlockMover's answer for a move it cannot make itself --
// a device that keeps the contiguous cache, a batch's rows -- with nothing
// changed.
const ErrNotDirect = tierError("the block's history cannot move between the devices directly")

// ErrNotStaged is a BlockMover's answer to a MoveBlock handed no weights for
// a block StageBlock did not prepare: the caller reads the block and asks
// again.
const ErrNotStaged = tierError("the block was not staged on the target, and no weights came with the move")

// BlockMoved is what a BlockMover did with one block.
type BlockMoved struct {
	Moved bool
	// Path is how the history went: "peer" card to card, "staged" through a
	// host buffer, "host" through the device-independent row layout; "" when
	// the block had no history.
	Path string
	// Bytes is the history copied.
	Bytes uint64
}

// DeviceName is a device name as a placement compares it: lower case, and the
// API spellings (ptx, amdgcn, spirv, msl) under the backend ones -devices prints, so
// "PTX:0" and "cuda:0" are one device.
func DeviceName(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	for _, r := range [][2]string{{"ptx", "cuda"}, {"amdgcn", "hip"}, {"spirv", "vulkan"}, {"msl", "metal"}} {
		if s == r[0] || strings.HasPrefix(s, r[0]+":") {
			s = r[1] + s[len(r[0]):]
		}
	}
	if s == "metal:0" {
		s = "metal"
	}
	return s
}
