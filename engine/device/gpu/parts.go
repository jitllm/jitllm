package gpu

import (
	"github.com/jitllm/jitllm/engine/device"
)

const (
	ComposedHead device.Parts = 1 << device.PartHead
	// ComposedBlock serves a block whole from its graph (LayerPlan.Graph).
	ComposedBlock device.Parts = 1 << device.PartBlock
	// ComposedPrompt serves a prompt chunk's blocks whole at the chunk's
	// rows: a form a width, as the tier keeps a scratch a width.
	ComposedPrompt device.Parts = 1 << device.PartPrompt
	// ComposedTable serves a call's rotary tables from their graphs
	// (LayerPlan.Tables) at its rows' rotary positions, a step's, a
	// ragged step's or a prompt chunk's.
	ComposedTable device.Parts = 1 << device.PartTable
	// ComposedSample serves a one-row step's greedy token from its graph
	// (Head.Sample).
	ComposedSample device.Parts = 1 << device.PartSample
	// ComposedEmbed serves the input rows from their graph (Head.Embed),
	// a decode step's and a prompt chunk's, gathered on the device the
	// caller promises them to (EmbedDevice).
	ComposedEmbed device.Parts = 1 << device.PartEmbed
	// PromptEmbed counts what ComposedEmbed serves of a prompt chunk's input
	// rows (Stats.ServedPart), apart from a decode step's.
	PromptEmbed device.Parts = 1 << device.PartEmbedRows

	// ComposedTower serves a non-causal call's blocks whole from their
	// graphs: a vision tower's, over a picture's rows (the card's runserve.go).
	ComposedTower device.Parts = 1 << device.PartTower
	// ComposedRows serves a picture's rows apart from its blocks from their
	// graphs: a tower's entry and projector (RowsPart, picrows.go).
	ComposedRows device.Parts = 1 << device.PartRows
	// ComposedConv serves a convolutional tower's blocks whole from their
	// graphs.
	ComposedConv device.Parts = 1 << device.PartConv

	// EveryPart is every part the composer serves, for a count over all of
	// them.
	EveryPart device.Parts = 1<<device.NumParts - 2
)
