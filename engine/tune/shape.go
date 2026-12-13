package tune

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
)

// ModelShape is a key of container f's geometry -- its pages, blocks,
// tensors and the extents of what it states -- for an answer that depends
// on the model's shape and not its weights: two conversions of one
// geometry share it.
func ModelShape(f *jlm.File) string {
	if f == nil {
		return ""
	}
	h := sha256.Sum256(fmt.Appendf(nil, "%+v", f.H))
	return "jlm:" + hex.EncodeToString(h[:12])
}
