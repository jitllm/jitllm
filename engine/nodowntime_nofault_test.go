//go:build !jitllmfault

package engine

import "github.com/jitllm/jitllm/engine/device/gpu"

// growBesideRuns is false: without fault injection nothing holds a growth
// until a step is in flight, and an arm whose growths rarely meet one
// proves nothing about what guards them.
const growBesideRuns = false

type growHold struct{}

func (*growHold) opts() []gpu.Option { return nil }

func (*growHold) set(bool) {}

func (*growHold) alone() int64 { return 0 }
