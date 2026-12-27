package graph

// SampleMaxK bounds a device sampler's k (Head.SampleK): its candidates'
// form is made for it once, and a larger k reads the logits back.
const SampleMaxK = 256

// InfillMaxK is the most candidates an infill draw reads (graph.SampleWalk's
// Infill), whose sampler runs a step a candidate: a draw with no top-k, or
// one past this, draws as though its top-k were this.
const InfillMaxK = 64

// InfillTables are what an infill draw reads of the vocabulary (tok.Infill),
// over the logits' row: each token's class and each class's parent, the
// depth of their chains, the end-of-generation ids and the end-of-turn
// token.
type InfillTables struct {
	Class, Parent []uint32
	Depth         int
	EOG           []float32
	EOT           uint32
}

// DecisionOptions is the most options a label readout weighs, and
// DecisionGroup the most token ids one option is read at (a label, its spaced
// form and a case's forms): the readout's form (graph.DecisionScores) is made
// for them once, a question's own count masked within it.
const (
	DecisionOptions = 256
	DecisionGroup   = 3
)

// PickMax is the most ids a device's label pick (Head.Pick) reads: a label
// readout's every option at its whole group. Its forms and buffers are made
// for it once; a longer pick reads the row back and the caller gathers there.
const PickMax = DecisionOptions * DecisionGroup
