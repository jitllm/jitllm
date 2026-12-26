package engine

import (
	"github.com/jitllm/jitllm/engine/device"
)

// CauseReporter says what kind of refusal the device's last call was.
type CauseReporter interface{ ErrCause() device.FailCause }
