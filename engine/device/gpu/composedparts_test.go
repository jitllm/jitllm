package gpu

import (
	"github.com/jitllm/jitllm/engine/device"
)

// ConvertedHalves selects in Stats.ServedPart a binary16 history page's
// conversions a migration ran (the card's kvhalves.go).
const ConvertedHalves device.Parts = 1 << device.PartHalves
