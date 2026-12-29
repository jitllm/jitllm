package nn

import (
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// What an instance hands a device to place its blocks and parts on.

// Tensors is where a form's weights are read: a block's copy, a tower's
// tensors or the model's own.
type Tensors interface {
	// Bytes is the matrix of role r: its bytes, its planes where it is
	// packed, and its rows; nil for one it does not hold.
	Bytes(r jlm.Role) ([]byte, *Packed, int)
	// Floats is the vector of role r, nil for one it does not hold.
	Floats(r jlm.Role) []float32
}

// Source is where an instance's blocks' weights are read in: Held says block
// li's page is in, so reading it reads nothing; Ensure reads it in where it
// is not and is the block's copy, bound at it, that its forms read.
type Source interface {
	Held(li int) bool
	Ensure(li int) (Tensors, error)
}

// ExpertPager is where the experts a block's selection picks are made resident
// and handed back: the instance's lease of its pages.
type ExpertPager interface {
	Experts(li int, sel []int32, count bool) error
	ReleaseExperts()
}

// Lease is what an execution's placement reads its blocks through: the
// experts a selection picks, paged in and handed back, and each block's
// weights, paged in.
type Lease interface {
	ExpertPager
	Source
}

// PartPlan is a part -- a graph apart from any block's residual: the head,
// a sampler, the input rows, a rotary table, the streams' mix, a readout --
// as the CPU device composes it: its weights' formats, the step's rows, the
// sequences and rotary marks a table reads and the activation window. None
// is why not, where the front end states no graph.
type PartPlan struct {
	Graph                        *graph.Graph
	Formats                      map[jlm.Role]jlm.Type
	Rows, Seqs, Marks, ActWindow int
	// Skip is a part the model has none of: not composed, not asked. A plan
	// with no graph is one.
	Skip bool
}

// PartsPlan is what the CPU device places an instance's parts from: each
// part's graphs as its plans, the weights each binds and the widths it runs
// at. Head is the head's and the samplers' plans in HeadParts' order;
// Pool and Entry say the instance has a readout and a prediction block's
// entry; Tables is each rotary's table, a
// row's and a call's; KV is the history's conversions, nil for a history of
// floats.
type PartsPlan struct {
	Head     [27]PartPlan
	HeadNorm bool
	HeadW    PartWeights
	// Infill is the vocabulary's tables an infill draw reads (InfillTables).
	Infill InfillTables
	// D is a row's width, NVocab the vocabulary, TopLog the most log
	// probabilities a draw returns.
	D, NVocab, TopLog int
	// Planes is the planes of D a row's residual holds, each the rows of a
	// call apart (one for most models; a model of several residual
	// streams holds a plane a stream): the inputs the head's graphs read.
	// InPlanes is the planes the input rows' graphs write.
	Planes, InPlanes int

	Pool                bool
	PoolPart            PartPlan
	PoolW               PartWeights
	PoolRows, PoolWidth int
	// PoolRaw says the readout writes the row before the dense heads too,
	// PoolNorm that it reads the normalisation it is asked
	// (embed.norm).
	PoolRaw, PoolNorm bool
	Entry             bool
	EntryParts        [2]PartPlan
	EntryW            PartWeights
	EntryWidth        int
	Inputs            [4]PartPlan
	Given, WritesX    bool
	InputsW           PartWeights
	PleW              int
	Tables            []TablePlan
	TablePlanes       [][]float32
	TableWidths       []int
	TablesW           PartWeights
	// KV is each history format's conversions, by KVFmt (KVF32's are
	// none): the instance's own, KVFmt, and every one a session may bring.
	KV    [KVFormats][]KVConvPlan
	KVFmt KVFmt
	// Spans is the parts of each of the model's runs that read an input
	// of the prompt and write a span's rows (SpanPlan), in the model's
	// order; none for a model whose prompt carries only tokens.
	Spans []SpanPlan
}

// TablePlan is a rotary's table: a row's and a call's rows'.
type TablePlan struct{ One, Many PartPlan }

// KVConvPlan is a history's conversions at one row width: the floats FW
// wide into HW words and back.
type KVConvPlan struct {
	FW, HW        int
	Narrow, Widen PartPlan
}

// SpanPlan is what the parts that make a span's rows are composed from:
// each class's entry by sample format, the head and each tap, their weights
// read in Dense and each tap's in Taps.
type SpanPlan struct {
	Entry []map[uint8]PartPlan
	// Band is each class's band forms, nil where its resize runs whole
	// (graph.Attrs.PicPass), and Scratch each class's words they need.
	Band    []map[uint8]PartPlan
	Scratch []BandScratch
	Head    PartPlan
	Taps    []PartPlan
	// Chain is a chained run's blocks' plans in order (jlm.Statement.Chain),
	// each over its block's own grid, its weights the block's tensors.
	Chain []PartPlan
	Dense Tensors
	TapsW []Tensors
	// Call is the run's call's own input rows and rotary tables (its Inputs
	// and Tables; nothing else of it is read), nil for a run whose blocks
	// run as no call of the instance's (a chain's).
	Call *PartsPlan
}

// BandScratch is the words a class's bands run in: each of the bands'
// accumulators, each horizontal accumulator a picture's column bands add
// into (graph.PicCols), and a band form's own value. A device holds them
// from the first run of a class that needs them, not from placement: a
// video's frames are a class far past any picture's.
type BandScratch struct{ Acc, HAcc, BandOut int }

// PartWeights is where a part's form reads its weights: block Block's
// tensors Of (-1 and the model's own for a part of no block), bound by the
// device where the form reads them.
type PartWeights struct {
	Block int
	Of    Tensors
}

// PlacedParts is an instance's parts on a device; a part the plan states
// none of is nil. Spans is each SpanPlan's parts, nil with SpanErr why where
// they did not compose.
type PlacedParts struct {
	Head    HeadDevice
	Pool    PoolDevice
	Entry   EntryDevice
	Inputs  InputsDevice
	Tables  TablesDevice
	KVConv  [KVFormats]KVConvDevice
	Spans   []SpanParts
	SpanErr []error
	// SpanInputs and SpanTables are each SpanPlan's call's input rows and
	// rotary tables, nil where it states no call.
	SpanInputs []InputsDevice
	SpanTables []TablesDevice
}

// BlockSetPlacer is a device that prepares several blocks in one call,
// composing them side by side: PrepLayer of each lis[i] with plan ps[i].
type BlockSetPlacer interface {
	PrepLayers(lis []int, ps []*LayerPlan)
}

// LanePlacer readies a device for a placement of n blocks read through l,
// none composed yet: the experts and weights it pages in, the rotaries'
// planes, the experts' count and whether its calls are profiled.
type LanePlacer interface {
	PlaceLanes(n int, l Lease, planes [MaxRopeTables][]float32, nExpert int, prof bool)
}

// PartsPlacer composes every part of a plan on a device and makes them the
// parts the instance runs there.
type PartsPlacer interface {
	PlaceParts(*PartsPlan) PlacedParts
}

// PartsAheadFormer composes a parts plan's forms beside the rest of a
// placement's composition, before PlaceParts makes them the parts: the
// returned func waits for them.
type PartsAheadFormer interface {
	FormPartsAhead(*PartsPlan) (wait func())
}

// BlockRows says whether block li's rows run on the device as one call, and
// why not.
type BlockRows interface {
	RowsServed(li int) Decline
}

// BankViewer says whether block li's routed banks, at entries e, read as one
// view of its experts' pages on the device, of n blocks.
type BankViewer interface {
	BankViews(li, n int, e [3]*jlm.Entry) bool
}
