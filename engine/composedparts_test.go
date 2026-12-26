package engine

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
)

// ComposedMTP serves a prediction block's entry, ComposedPool an
// embedding model's readout.
const ComposedMTP device.Parts = 1 << device.PartMTP

const ComposedPool device.Parts = 1 << device.PartPool

// ComposedStep is every part of a step: its input rows, tables, blocks
// (a prompt chunk's and a picture's among them), head and token.
const ComposedStep = gpu.ComposedEmbed | gpu.ComposedTable | gpu.ComposedBlock | gpu.ComposedPrompt | gpu.ComposedTower | gpu.ComposedRows | gpu.ComposedHead | gpu.ComposedSample

// ConvertedHalves selects in Stats.ServedPart a binary16 history page's
// conversions a migration ran (the card's kvhalves.go).
const ConvertedHalves device.Parts = 1 << device.PartHalves

// CopiedOut selects in Stats.ServedPart the copies of block outputs
// written apart from x (servedCopy): a block the composer serves asks
// for one where it needs it.
const CopiedOut device.Parts = 1 << device.PartCopy

// SeqKVDevice is a device.Layer that keeps attention history per sequence --
// the device pages it (.notes/design/device-kv-paging.md) -- rather than one
// cache laid out in RowsDevice's slots. A batch's rows then migrate one at a
// time, each by the base of its slots (row r's is r*maxSeq), and a batch needs
// no whole-context reservation: each row takes pages as it writes.
// PerSequenceKV is false on a device still running the contiguous cache.
type SeqKVDevice interface {
	PerSequenceKV() bool
	// MigrateKVSeq is MigrateKV for the sequence whose slots start at base:
	// k and v are that row's pos positions, [pos*kvDim + i] float32.
	MigrateKVSeq(li, base int, k, v []float32, pos int, toDevice bool) bool
	// ReserveKVSeqs gives each sequence whose slots start at bases[i] the
	// pages positions up to ends[i] need, on every device holding a block:
	// what a step is about to write, and nothing more. False is no room, and
	// the caller may move blocks and ask again.
	ReserveKVSeqs(bases, ends []int) bool
}
