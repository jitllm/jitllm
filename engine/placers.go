package engine

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// ChainedParts is a chained tower's blocks on a device: block i over the rows
// in -- the rows the block before it left, then the earlier blocks' and the
// grouping bounds it reads beside them -- into out, its weights block li's
// tensors w as the instance's pager holds them; and the head over the last
// block's rows and the earlier blocks' it reads beside them, into out, its
// picture's words pic.
type ChainedParts interface {
	ChainBlock(i, li int, w cpudev.Tensors, req, pos []uint32, in [][]float32, out []float32) error
	ChainHead(req, pos, pic []uint32, in [][]float32, out []float32) error
}

// BlockSetPlacer is a device that prepares several blocks in one call,
// composing them side by side: PrepLayer of each lis[i] with plan ps[i].
type BlockSetPlacer interface {
	PrepLayers(lis []int, ps []*device.LayerPlan)
}

// LanePlacer readies a device for a placement of n blocks read through l,
// none composed yet: the experts and weights it pages in, the rotaries'
// planes, the experts' count and whether its calls are profiled.
type LanePlacer interface {
	PlaceLanes(n int, l cpudev.Lease, planes [graph.MaxRopeTables][]float32, nExpert int, prof bool)
}

// PartsPlacer composes every part of a plan on a device and makes them the
// parts the instance runs there.
type PartsPlacer interface {
	PlaceParts(*cpudev.PartsPlan) cpudev.PlacedParts
}

// PartsAheadFormer composes a parts plan's forms beside the rest of a
// placement's composition, before PlaceParts makes them the parts: the
// returned func waits for them.
type PartsAheadFormer interface {
	FormPartsAhead(*cpudev.PartsPlan) (wait func())
}

// PartPlacer composes a tower's parts on a device, their weights read in
// dense and each tap's in taps.
type PartPlacer interface {
	PlaceStated(p cpudev.PartPlans, dense cpudev.Tensors, taps []cpudev.Tensors) (cpudev.StatedParts, error)
}

// BlockRows says whether block li's rows run on the device as one call, and
// why not.
type BlockRows interface {
	RowsServed(li int) device.Decline
}

// BankViewer says whether block li's routed banks, at entries e, read as one
// view of its experts' pages on the device, of n blocks.
type BankViewer interface {
	BankViews(li, n int, e [3]*jlm.Entry) bool
}
