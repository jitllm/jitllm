//go:build jitllmfault

package engine

import "github.com/jitllm/jitllm/engine/device/gpu"

// growBesideRuns says TestRelocationHasNoDowntime's grow arm runs: its
// growths are held until a step is in flight beside them, which only a
// build injecting faults can do.
const growBesideRuns = true

// growHold is the grow arm's hold on the tier's growths ahead
// (gpu.Faults.SetGrowBeside).
type growHold struct{ f gpu.Faults }

func (h *growHold) opts() []gpu.Option { return []gpu.Option{gpu.WithFaults(&h.f)} }

func (h *growHold) set(on bool) { h.f.SetGrowBeside(on) }

// alone is how many growths the hold met no step for.
func (h *growHold) alone() int64 { return h.f.GrowsAlone() }
