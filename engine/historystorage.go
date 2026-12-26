package engine

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/cpudev"
)

// SessionBinder is a device that binds a session's view of it to the
// instance it runs for: prev is the session's view from an earlier lease
// (nil the first time), bound again in place, h its history and p its
// prompt. It says false where the device runs no blocks for the instance.
type SessionBinder interface {
	BindSession(prev device.LayerRunner, h cpudev.HistoryOf, p cpudev.Prompt) (device.LayerRunner, bool)
}
